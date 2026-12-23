//! Downstream physical shard: chunked prefill + cooperative decode.

use anyhow::{Context, Result};
use aqd_proto::{ActivationFrame, SamplingParams, WireDtype};
use llama_cpp_2::token::LlamaToken;
use tracing::debug;

use crate::engine::LlamaEngine;
use crate::handoff::{HandoffWireDtype, PrefillHandoff, FLAG_DECODE_CHANNEL};
use crate::session_cache::CachedSession;
use crate::stage_graph::DownstreamGraph;
use crate::upstream_job::UpstreamJobHandle;
use crate::GenerationOutput;

/// This job's sequence in the shared, batched downstream stage (crate::stage_batch): every step returns the
/// sampled token, which `sample_one` then hands out.
struct SharedDown<'a> {
    seq: crate::stage_batch::SeqHandle,
    model: &'a llama_cpp_2::model::LlamaModel,
    seq_len: usize,
    pending: Option<crate::stage_batch::DownOut>,
}

enum DownBackend<'a> {
    Own(DownstreamGraph<'a>),
    Shared(SharedDown<'a>),
}

impl DownBackend<'_> {
    fn export_session_state(&self, prompt_tokens: &[LlamaToken]) -> Result<Vec<u8>> {
        match self {
            Self::Own(g) => g.export_session_state(prompt_tokens),
            Self::Shared(_) => anyhow::bail!("batched downstream stage has no per-job session state"),
        }
    }

    fn apply_prefill_chunk_skip(&mut self, handoff: &PrefillHandoff, skip: usize) -> Result<()> {
        match self {
            Self::Own(g) => g.apply_prefill_chunk_skip(handoff, skip),
            Self::Shared(d) => {
                anyhow::ensure!(skip == 0, "batched downstream stage has no session cache");
                if handoff.chunk_len == 0 {
                    d.seq_len = handoff.seq_len as usize;
                    return Ok(());
                }
                if let Some(first) = d.seq.down_prefill(handoff.clone())? {
                    d.pending = Some(first);
                }
                d.seq_len = handoff.seq_len as usize;
                Ok(())
            }
        }
    }

    fn restore_cached_session(&mut self, hit: &CachedSession) -> Result<usize> {
        match self {
            Self::Own(g) => g.restore_cached_session(hit),
            Self::Shared(_) => anyhow::bail!("batched downstream stage has no session cache"),
        }
    }

    fn sample_one(&mut self, idx: i32) -> Result<Option<LlamaToken>> {
        match self {
            Self::Own(g) => g.sample_one(idx),
            Self::Shared(_) => anyhow::bail!("batched downstream stage samples inside its steps"),
        }
    }

    fn apply_decode_boundary(&mut self, handoff: &PrefillHandoff) -> Result<()> {
        match self {
            Self::Own(g) => g.apply_decode_boundary(handoff),
            Self::Shared(_) => anyhow::bail!("batched downstream stage verifies inside its steps"),
        }
    }

    fn token_to_piece(&self, token: LlamaToken) -> Result<String> {
        match self {
            Self::Own(g) => g.token_to_piece(token),
            Self::Shared(d) => {
                let mut decoder = encoding_rs::UTF_8.new_decoder();
                d.model
                    .token_to_piece(token, &mut decoder, true, None)
                    .map_err(|e| anyhow::anyhow!("token to piece: {e}"))
            }
        }
    }

    fn seq_len(&self) -> usize {
        match self {
            Self::Own(g) => g.seq_len(),
            Self::Shared(d) => d.seq_len,
        }
    }
}

pub struct PhysicalDownstreamJob<'a> {
    graph: DownBackend<'a>,
    max_tokens: u32,
    cached_prefix: usize,
}

impl<'a> PhysicalDownstreamJob<'a> {
    pub fn open(
        engine: &'a LlamaEngine,
        max_tokens: u32,
        sampling: &SamplingParams,
    ) -> Result<Self> {
        Ok(Self {
            graph: DownBackend::Own(engine.open_downstream_graph(sampling)?),
            max_tokens,
            cached_prefix: 0,
        })
    }

    /// A job on the shared, batched downstream stage (sampler lives in the stage scheduler; no session cache).
    pub fn open_shared(engine: &'a LlamaEngine, max_tokens: u32, seq: crate::stage_batch::SeqHandle) -> Self {
        Self {
            graph: DownBackend::Shared(SharedDown { seq, model: engine.model(), seq_len: 0, pending: None }),
            max_tokens,
            cached_prefix: 0,
        }
    }

    pub fn open_with_cache(
        engine: &'a LlamaEngine,
        max_tokens: u32,
        cached: Option<&CachedSession>,
        sampling: &SamplingParams,
    ) -> Result<Self> {
        let mut job = Self::open(engine, max_tokens, sampling)?;
        if let Some(hit) = cached {
            job.cached_prefix = job.graph.restore_cached_session(hit)?;
        }
        Ok(job)
    }

    pub fn export_session_state(&self, prompt_tokens: &[LlamaToken]) -> Result<Vec<u8>> {
        self.graph.export_session_state(prompt_tokens)
    }

    pub fn ingest_prefill_frame(&mut self, frame: &ActivationFrame) -> Result<()> {
        let handoff = PrefillHandoff::decode(&frame.payload)?;
        self.graph
            .apply_prefill_chunk_skip(&handoff, self.cached_prefix)
    }

    pub fn run_with_upstream_and_callback<F, G>(
        &mut self,
        mut request_upstream: F,
        mut on_piece: Option<G>,
    ) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32], u32) -> Result<PrefillHandoff>,
        G: FnMut(&str) -> Result<()>,
    {
        if matches!(self.graph, DownBackend::Shared(_)) {
            return self.run_shared(request_upstream, on_piece);
        }
        let mut emitted_chunks = 0u32;
        let mut tokens_sampled = 0u32;
        // first sample: the last output row of the final prefill decode (row 0 when rows were injected one by one,
        // the last row of a batched chunk otherwise); -1 = last output in llama.cpp
        let mut sample_idx = -1i32;
        let steps = self.max_tokens.max(1);
        debug!(
            max_tokens = self.max_tokens,
            steps, "physical split decode starting"
        );
        for step in 0..steps {
            let Some(token) = self.graph.sample_one(sample_idx)? else {
                debug!(step, "physical split decode stopped at EOG");
                break;
            };
            tokens_sampled = tokens_sampled.saturating_add(1);
            let piece = self.graph.token_to_piece(token)?;
            if !piece.is_empty() {
                if let Some(callback) = on_piece.as_mut() {
                    callback(&piece)?;
                    emitted_chunks += 1;
                }
            }

            if step + 1 >= self.max_tokens {
                break;
            }

            let pos = self.graph.seq_len() as u32;
            let boundary = request_upstream(&[token.0 as u32], pos)?;
            self.graph.apply_decode_boundary(&boundary)?;
            sample_idx = 0;
        }
        Ok(GenerationOutput {
            emitted_chunks,
            tokens_sampled,
            prompt_tokens: 0,
            first_token_ms: None,
            parsed: None,
        })
    }
}

impl PhysicalDownstreamJob<'_> {
    /// Batched stage loop: emit the step's tokens, send the last one plus the step's MTP drafts upstream, verify the
    /// rows that come back (stage_batch::SeqHandle::down_verify), repeat.
    fn run_shared<F, G>(&mut self, mut request_upstream: F, mut on_piece: Option<G>) -> Result<GenerationOutput>
    where
        F: FnMut(&[u32], u32) -> Result<PrefillHandoff>,
        G: FnMut(&str) -> Result<()>,
    {
        let DownBackend::Shared(d) = &mut self.graph else { unreachable!() };
        let max = self.max_tokens.max(1);
        let (mut emitted_chunks, mut sampled) = (0u32, 0u32);
        let mut out = d.pending.take().context("no first token (prefill not final?)")?;
        let (mut rounds, mut proposed, mut accepted) = (0u64, 0u64, 0u64);
        loop {
            for t in &out.tokens {
                if sampled >= max {
                    break;
                }
                sampled += 1;
                let mut decoder = encoding_rs::UTF_8.new_decoder();
                let piece = d
                    .model
                    .token_to_piece(*t, &mut decoder, true, None)
                    .map_err(|e| anyhow::anyhow!("token to piece: {e}"))?;
                if !piece.is_empty() {
                    if let Some(cb) = on_piece.as_mut() {
                        cb(&piece)?;
                        emitted_chunks += 1;
                    }
                }
            }
            if out.eog || sampled >= max {
                break;
            }
            let Some(last) = out.tokens.last().copied() else { break };
            let mut ids = vec![last];
            ids.extend(out.drafts.iter().copied());
            let pos = out.next_pos;
            let wire: Vec<u32> = ids.iter().map(|t| t.0 as u32).collect();
            let boundary = request_upstream(&wire, pos as u32)?;
            anyhow::ensure!(boundary.chunk_len as usize == ids.len(), "upstream returned {} rows for {} ids", boundary.chunk_len, ids.len());
            let k = ids.len() - 1;
            out = d.seq.down_verify(boundary.hiddens, ids, pos)?;
            rounds += 1;
            proposed += k as u64;
            accepted += (out.tokens.len().saturating_sub(1)).min(k) as u64;
            d.seq_len = out.next_pos as usize;
        }
        if proposed > 0 {
            tracing::info!(rounds, proposed, accepted, emitted = sampled, "split MTP generation done");
        }
        Ok(GenerationOutput { emitted_chunks, tokens_sampled: sampled, prompt_tokens: 0, first_token_ms: None, parsed: None })
    }
}

pub fn handoff_to_frame(
    handoff: &PrefillHandoff,
    job_id: uuid::Uuid,
    from_stage: u32,
    to_stage: u32,
    done: bool,
    wire_auth: &str,
    reply_addr: Option<String>,
    sender_listen_addr: Option<String>,
) -> ActivationFrame {
    ActivationFrame {
        job_id,
        from_stage,
        to_stage,
        seq_pos: handoff.chunk_start + handoff.chunk_len.saturating_sub(1),
        dtype: WireDtype::F32,
        payload: handoff.encode(),
        done,
        wire_auth: wire_auth.to_string(),
        reply_addr,
        sender_listen_addr,
    }
}

pub fn chunk_prompt_tokens(
    tokens: &[LlamaToken],
    chunk_size: u32,
) -> Vec<(u32, Vec<LlamaToken>, bool)> {
    let chunk_size = chunk_size.max(1);
    let mut out = Vec::new();
    let total = tokens.len() as u32;
    let mut offset = 0u32;
    while offset < total {
        let end = (offset + chunk_size).min(total) as usize;
        let start = offset as usize;
        let final_chunk = end as u32 >= total;
        out.push((offset, tokens[start..end].to_vec(), final_chunk));
        offset = end as u32;
    }
    out
}

pub fn export_upstream_prefill(
    upstream: &UpstreamJobHandle,
    prompt_tokens: &[LlamaToken],
    chunk_size: u32,
    cached: Option<CachedSession>,
    downstream_cached_prefix: usize,
    progress_tx: Option<std::sync::mpsc::SyncSender<(u32, u32)>>,
) -> Result<Vec<PrefillHandoff>> {
    upstream.export_prefill(
        prompt_tokens,
        chunk_size,
        cached,
        downstream_cached_prefix,
        progress_tx,
    )
}

/// Stream each prefill handoff as soon as the chunk is computed.
pub fn export_upstream_prefill_streaming(
    upstream: &UpstreamJobHandle,
    prompt_tokens: &[LlamaToken],
    chunk_size: u32,
    cached: Option<CachedSession>,
    downstream_cached_prefix: usize,
    handoff_tx: std::sync::mpsc::SyncSender<PrefillHandoff>,
    progress_tx: Option<std::sync::mpsc::SyncSender<(u32, u32)>>,
) -> Result<()> {
    upstream.export_prefill_streaming(
        prompt_tokens,
        chunk_size,
        cached,
        downstream_cached_prefix,
        handoff_tx,
        progress_tx,
    )
}

pub fn export_upstream_session_state(
    upstream: &UpstreamJobHandle,
    prompt_tokens: &[LlamaToken],
) -> Result<Vec<u8>> {
    upstream.export_session_state(prompt_tokens)
}

pub fn build_decode_channel_frame(
    job_id: uuid::Uuid,
    from_stage: u32,
    to_stage: u32,
    wire_auth: &str,
) -> ActivationFrame {
    let handoff = PrefillHandoff {
        seq_len: 0,
        hidden_dim: 0,
        hiddens: Vec::new(),
        kv_state: Vec::new(),
        prompt_tokens: Vec::new(),
        flags: FLAG_DECODE_CHANNEL,
        chunk_start: 0,
        chunk_len: 0,
        wire_dtype: HandoffWireDtype::F32,
    };
    ActivationFrame {
        job_id,
        from_stage,
        to_stage,
        seq_pos: 0,
        dtype: WireDtype::F32,
        payload: handoff.encode(),
        done: false,
        wire_auth: wire_auth.to_string(),
        reply_addr: None,
        sender_listen_addr: None,
    }
}

/// Lightweight pulse while upstream is still computing prefill activations.
pub fn build_prefill_keepalive_frame(
    job_id: uuid::Uuid,
    from_stage: u32,
    to_stage: u32,
    wire_auth: &str,
    tokens_prefilled: u32,
    prompt_tokens_total: u32,
) -> ActivationFrame {
    let handoff = PrefillHandoff::prefill_keepalive(tokens_prefilled, prompt_tokens_total);
    ActivationFrame {
        job_id,
        from_stage,
        to_stage,
        seq_pos: tokens_prefilled,
        dtype: WireDtype::F32,
        payload: handoff.encode(),
        done: false,
        wire_auth: wire_auth.to_string(),
        reply_addr: None,
        sender_listen_addr: None,
    }
}

pub fn build_decode_request_frame(
    job_id: uuid::Uuid,
    from_stage: u32,
    to_stage: u32,
    token: u32,
    pos: u32,
    wire_auth: &str,
    reply_addr: String,
) -> ActivationFrame {
    build_decode_rows_frame(job_id, from_stage, to_stage, &[token], pos, wire_auth, reply_addr)
}

/// Decode request carrying several ids (MTP across the pipe).
pub fn build_decode_rows_frame(
    job_id: uuid::Uuid,
    from_stage: u32,
    to_stage: u32,
    tokens: &[u32],
    pos: u32,
    wire_auth: &str,
    reply_addr: String,
) -> ActivationFrame {
    let handoff = crate::upstream_job::decode_rows_request_handoff(tokens, pos);
    ActivationFrame {
        job_id,
        from_stage,
        to_stage,
        seq_pos: pos,
        dtype: WireDtype::F32,
        payload: handoff.encode(),
        done: false,
        wire_auth: wire_auth.to_string(),
        reply_addr: Some(reply_addr),
        sender_listen_addr: None,
    }
}
