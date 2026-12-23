//! Physical layer-split inference: upstream/downstream graphs with cooperative decode.

use std::num::NonZeroU32;

use anyhow::{Context, Result};
use aqd_proto::{ChatMessage, ReasoningOptions, SamplingParams};
use encoding_rs::UTF_8;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use tracing::debug;

use crate::backend::shared_backend;
use crate::embd_batch::{into_llama_batch, EmbdBatch};
use crate::engine::{
    export_session_state, logical_shard_on_full_weights, trim_kv_from, write_session_file,
};
use crate::gguf_tensor::gguf_has_output_norm;
use crate::handoff::{
    HandoffWireDtype, PrefillHandoff, FLAG_DECODE_BOUNDARY, FLAG_PREFILL_CHUNK, FLAG_PREFILL_FINAL,
};
use crate::reasoning::render_chat_prompt;
use crate::sampling::build_sampler;
use crate::session_cache::CachedSession;

pub struct UpstreamGraph<'a> {
    model_path: &'a std::path::Path,
    ctx: LlamaContext<'a>,
    n_embd: usize,
    norm_n_embd: usize,
    legacy_norm_invert: bool,
    /// prompt tokens seen so far (keys the test-only replay stub, crate::stage_stub)
    prompt: Vec<u32>,
}

pub struct DownstreamGraph<'a> {
    model: &'a LlamaModel,
    ctx: LlamaContext<'a>,
    n_embd: usize,
    seq_len: usize,
    sampler: LlamaSampler,
}

impl<'a> UpstreamGraph<'a> {
    pub fn open(
        model: &'a LlamaModel,
        base_ctx_params: LlamaContextParams,
        model_path: &'a std::path::Path,
        layer_start: u32,
        layer_end: u32,
    ) -> Result<Self> {
        let n_embd = usize::try_from(model.n_embd_out()).unwrap_or(896);
        let norm_n_embd = usize::try_from(model.n_embd()).unwrap_or(896);
        let has_norm = gguf_has_output_norm(model_path)?;
        let legacy_norm_invert = has_norm
            && !logical_shard_on_full_weights(
                model.n_layer_phys(),
                layer_start,
                layer_end,
            );
        let ctx_params = base_ctx_params.clone().with_embeddings(true);
        let ctx = model
            .new_context(shared_backend()?, ctx_params.clone())
            .context("create upstream graph context")?;
        Ok(Self {
            model_path,
            ctx,
            n_embd,
            norm_n_embd,
            legacy_norm_invert,
            prompt: Vec::new(),
        })
    }

    pub fn export_session_state(&self, prompt_tokens: &[LlamaToken]) -> Result<Vec<u8>> {
        export_session_state(&self.ctx, prompt_tokens)
    }

    pub fn restore_cached_session(&mut self, cached: &CachedSession) -> Result<usize> {
        let path = write_session_file(&cached.kv_state)?;
        self.ctx
            .state_load_file(&path, cached.prompt_tokens.len() + 4096)
            .map_err(|e| anyhow::anyhow!("restore upstream session: {e}"))?;
        let _ = std::fs::remove_file(&path);
        let prefix = cached.prompt_tokens.len();
        trim_kv_from(&mut self.ctx, prefix)?;
        Ok(prefix)
    }

    pub fn prefill_chunk(
        &mut self,
        tokens: &[LlamaToken],
        chunk_start: u32,
        total_seq_len: u32,
        final_chunk: bool,
    ) -> Result<PrefillHandoff> {
        let t_call = std::time::Instant::now();
        self.prompt.truncate(chunk_start as usize);
        self.prompt.extend(tokens.iter().map(|t| t.0 as u32));
        let upto = crate::stage_stub::prompt_hash(&self.prompt);
        let stub = crate::stage_stub::stub_mode();
        if let Some(m @ crate::stage_stub::StubMode::Replay(_)) = stub.as_ref() {
            let _gpu = crate::stage_stub::machine_lock().lock().unwrap_or_else(|e| e.into_inner());
            return crate::stage_stub::replay_prefill(m, &upto, chunk_start, t_call);
        }
        let out = self.prefill_chunk_real(tokens, chunk_start, total_seq_len, final_chunk)?;
        if let Some(m @ crate::stage_stub::StubMode::Record(_)) = stub.as_ref() {
            crate::stage_stub::record_prefill(m, &upto, &out, t_call.elapsed().as_secs_f64())?;
        }
        Ok(out)
    }

    fn prefill_chunk_real(
        &mut self,
        tokens: &[LlamaToken],
        chunk_start: u32,
        total_seq_len: u32,
        final_chunk: bool,
    ) -> Result<PrefillHandoff> {
        let chunk_len = tokens.len() as u32;
        let (norm_weight, norm_eps) = if self.legacy_norm_invert {
            crate::gguf_tensor::read_output_norm_weights(self.model_path, self.norm_n_embd)?
        } else {
            (Vec::new(), 0.0)
        };

        let mut hiddens = Vec::with_capacity(tokens.len() * self.n_embd);
        // Whole chunk in one decode (AQD_SPLIT_PREFILL_BATCH=0: one token per decode, the old path, which made split
        // prefill run at decode speed). AQD_SPLIT_PREFILL_CHECK=1 re-decodes the first chunk token by token, logs
        // the largest difference and keeps the batched rows.
        if split_prefill_batched() && tokens.len() > 1 {
            let mut batch = LlamaBatch::new(tokens.len(), 1);
            for (i, token) in tokens.iter().enumerate() {
                batch
                    .add(*token, (chunk_start as i32) + i as i32, &[0], true)
                    .map_err(|e| anyhow::anyhow!("upstream batch add: {e}"))?;
            }
            self.ctx
                .decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("upstream chunk decode at {chunk_start}: {e}"))?;
            for i in 0..tokens.len() {
                let mut row = self.read_batch_embedding(i as i32)?;
                if self.legacy_norm_invert {
                    crate::engine::inverse_rms_norm_row(&mut row, &norm_weight, norm_eps);
                }
                hiddens.extend_from_slice(&row);
            }
            // recurrent (hybrid) state cannot rewind a whole chunk: only the first chunk (rewind = clear) is checked
            if split_prefill_check() && chunk_start == 0 {
                trim_kv_from(&mut self.ctx, 0)?;
                let (mut max_abs, mut max_ref) = (0f32, 0f32);
                for (i, token) in tokens.iter().enumerate() {
                    let mut b1 = LlamaBatch::new(1, 1);
                    b1.add(*token, (chunk_start as i32) + i as i32, &[0], true)
                        .map_err(|e| anyhow::anyhow!("upstream check add: {e}"))?;
                    self.ctx
                        .decode(&mut b1)
                        .map_err(|e| anyhow::anyhow!("upstream check decode: {e}"))?;
                    let mut row = self.read_batch_embedding(0)?;
                    if self.legacy_norm_invert {
                        crate::engine::inverse_rms_norm_row(&mut row, &norm_weight, norm_eps);
                    }
                    for (k, v) in row.iter().enumerate() {
                        max_abs = max_abs.max((v - hiddens[i * self.n_embd + k]).abs());
                        max_ref = max_ref.max(v.abs());
                    }
                }
                tracing::info!(chunk_start, rows = tokens.len(), max_abs, max_ref,
                               "split prefill check: batched vs per-token upstream rows");
            }
        } else {
        for (i, token) in tokens.iter().enumerate() {
            let pos = (chunk_start as i32) + i as i32;
            let mut batch = LlamaBatch::new(1, 1);
            batch
                .add(*token, pos, &[0], true)
                .map_err(|e| anyhow::anyhow!("upstream batch add: {e}"))?;
            self.ctx
                .decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("upstream chunk decode at {pos}: {e}"))?;

            let mut row = self.read_batch_embedding(0)?;
            if self.legacy_norm_invert {
                crate::engine::inverse_rms_norm_row(&mut row, &norm_weight, norm_eps);
            }
            hiddens.extend_from_slice(&row);
        }
        }

        let mut flags = FLAG_PREFILL_CHUNK;
        if final_chunk {
            flags |= FLAG_PREFILL_FINAL;
        }
        Ok(PrefillHandoff {
            seq_len: total_seq_len,
            hidden_dim: self.n_embd as u32,
            hiddens,
            kv_state: Vec::new(),
            prompt_tokens: tokens.iter().map(|t| t.0 as u32).collect(),
            flags,
            chunk_start,
            chunk_len,
            wire_dtype: HandoffWireDtype::F32,
        })
    }

    pub fn decode_boundary(&mut self, token: LlamaToken, pos: i32) -> Result<PrefillHandoff> {
        let stub = crate::stage_stub::stub_mode();
        let key = crate::stage_stub::prompt_hash(&self.prompt);
        if let Some(m @ crate::stage_stub::StubMode::Replay(_)) = stub.as_ref() {
            let _gpu = crate::stage_stub::machine_lock().lock().unwrap_or_else(|e| e.into_inner());
            let t0 = std::time::Instant::now();
            let row = crate::stage_stub::replay_row(m, &key, pos as u32)?;
            crate::stage_stub::wait_until(t0, crate::stage_stub::timing(m).secs(1, 1));
            return Ok(PrefillHandoff {
                seq_len: pos as u32 + 1,
                hidden_dim: self.n_embd as u32,
                hiddens: row,
                kv_state: Vec::new(),
                prompt_tokens: vec![token.0 as u32],
                flags: FLAG_DECODE_BOUNDARY,
                chunk_start: pos as u32,
                chunk_len: 1,
                wire_dtype: HandoffWireDtype::F32,
            });
        }
        let out = self.decode_boundary_real(token, pos)?;
        if let Some(m @ crate::stage_stub::StubMode::Record(_)) = stub.as_ref() {
            crate::stage_stub::record_row(m, &key, pos as u32, &out.hiddens)?;
        }
        Ok(out)
    }

    fn decode_boundary_real(&mut self, token: LlamaToken, pos: i32) -> Result<PrefillHandoff> {
        debug!(token_id = token.0, pos, "upstream decode boundary");
        trim_kv_from(&mut self.ctx, pos.max(0) as usize)?;
        let mut batch = LlamaBatch::new(1, 1);
        batch
            .add(token, pos, &[0], true)
            .map_err(|e| anyhow::anyhow!("upstream decode add: {e}"))?;
        self.ctx
            .decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("upstream decode: {e}"))?;

        let mut row = self.read_batch_embedding(0)?;
        if self.legacy_norm_invert {
            let (norm_weight, norm_eps) =
                crate::gguf_tensor::read_output_norm_weights(self.model_path, self.norm_n_embd)?;
            crate::engine::inverse_rms_norm_row(&mut row, &norm_weight, norm_eps);
        }

        Ok(PrefillHandoff {
            seq_len: pos as u32 + 1,
            hidden_dim: self.n_embd as u32,
            hiddens: row,
            kv_state: Vec::new(),
            prompt_tokens: vec![token.0 as u32],
            flags: FLAG_DECODE_BOUNDARY,
            chunk_start: pos as u32,
            chunk_len: 1,
            wire_dtype: HandoffWireDtype::F32,
        })
    }

    /// Read embedding row `batch_idx` from the **last decode batch** (0..n_tokens-1), not seq pos.
    fn read_batch_embedding(&self, batch_idx: i32) -> Result<Vec<f32>> {
        Ok(self
            .ctx
            .embeddings_ith(batch_idx)
            .map_err(|e| anyhow::anyhow!("embeddings_ith({batch_idx}): {e}"))?
            .to_vec())
    }
}

impl<'a> DownstreamGraph<'a> {
    pub fn open(
        model: &'a LlamaModel,
        base_ctx_params: LlamaContextParams,
        sampling: &SamplingParams,
    ) -> Result<Self> {
        let n_embd = usize::try_from(model.n_embd_inp()).unwrap_or(896);
        let ctx = model
            .new_context(shared_backend()?, base_ctx_params.clone())
            .context("create downstream graph context")?;
        Ok(Self {
            model,
            ctx,
            n_embd,
            seq_len: 0,
            sampler: build_sampler(model, sampling),
        })
    }

    pub fn export_session_state(&self, prompt_tokens: &[LlamaToken]) -> Result<Vec<u8>> {
        export_session_state(&self.ctx, prompt_tokens)
    }

    pub fn restore_cached_session(&mut self, cached: &CachedSession) -> Result<usize> {
        let path = write_session_file(&cached.kv_state)?;
        self.ctx
            .state_load_file(&path, cached.prompt_tokens.len() + 4096)
            .map_err(|e| anyhow::anyhow!("restore downstream session: {e}"))?;
        let _ = std::fs::remove_file(&path);
        self.seq_len = cached.prompt_tokens.len();
        trim_kv_from(&mut self.ctx, self.seq_len)?;
        Ok(self.seq_len)
    }

    pub fn apply_prefill_chunk_skip(
        &mut self,
        handoff: &PrefillHandoff,
        skip_through: usize,
    ) -> Result<()> {
        if handoff.try_skip(skip_through, &mut self.seq_len)? {
            return Ok(());
        }
        self.apply_prefill_chunk_from(handoff, skip_through)
    }

    pub fn apply_prefill_chunk(&mut self, handoff: &PrefillHandoff) -> Result<()> {
        self.apply_prefill_chunk_from(handoff, 0)
    }

    fn apply_prefill_chunk_from(
        &mut self,
        handoff: &PrefillHandoff,
        skip_through: usize,
    ) -> Result<()> {
        let chunk_len = handoff.chunk_len as usize;
        anyhow::ensure!(chunk_len > 0, "empty prefill chunk");
        anyhow::ensure!(
            handoff.hiddens.len() == chunk_len * self.n_embd,
            "chunk hidden size mismatch"
        );
        let start_i = handoff.first_inject_row(skip_through);
        if start_i >= chunk_len {
            self.seq_len = handoff.seq_len as usize;
            return Ok(());
        }
        if split_prefill_batched() && chunk_len - start_i > 1 {
            // all rows of the chunk in one decode (logits on the final prompt row only)
            let first = (handoff.chunk_start as i32) + start_i as i32;
            trim_kv_from(&mut self.ctx, first.max(0) as usize)?;
            let mut embd = EmbdBatch::new(chunk_len - start_i, self.n_embd);
            for i in start_i..chunk_len {
                let pos = (handoff.chunk_start as i32) + i as i32;
                let row = &handoff.hiddens[i * self.n_embd..(i + 1) * self.n_embd];
                let want_logits = handoff.is_prefill_final() && i + 1 == chunk_len;
                embd.add(row, pos, want_logits).context("add prefill embedding")?;
            }
            let mut batch = into_llama_batch(embd)?;
            self.ctx
                .decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("inject prefill chunk at {first}: {e}"))?;
        } else {
            for i in start_i..chunk_len {
                let pos = (handoff.chunk_start as i32) + i as i32;
                let row = &handoff.hiddens[i * self.n_embd..(i + 1) * self.n_embd];
                let want_logits = handoff.is_prefill_final() && i + 1 == chunk_len;
                self.inject_row(row, pos, want_logits)?;
            }
        }
        self.seq_len = handoff.seq_len as usize;
        debug!(
            chunk_start = handoff.chunk_start,
            chunk_len = handoff.chunk_len,
            skip_rows = start_i,
            seq_len = self.seq_len,
            prefill_final = handoff.is_prefill_final(),
            "downstream prefill chunk applied"
        );
        Ok(())
    }

    pub fn apply_decode_boundary(&mut self, handoff: &PrefillHandoff) -> Result<()> {
        anyhow::ensure!(handoff.chunk_len == 1, "decode boundary must be one row");
        let pos = handoff.chunk_start as i32;
        self.inject_row(&handoff.hiddens, pos, true)?;
        self.seq_len = handoff.seq_len as usize;
        debug!(
            pos,
            seq_len = self.seq_len,
            "downstream decode boundary applied"
        );
        Ok(())
    }

    pub fn sample_one(&mut self, sample_idx: i32) -> Result<Option<LlamaToken>> {
        debug!(
            sample_idx,
            seq_len = self.seq_len,
            "downstream sampling token"
        );
        let token = self.sampler.sample(&mut self.ctx, sample_idx);
        if self.model.is_eog_token(token) {
            debug!(token_id = token.0, "downstream sample returned EOG");
            return Ok(None);
        }
        debug!(token_id = token.0, "downstream sample ok");
        self.sampler.accept(token);
        Ok(Some(token))
    }

    pub fn token_to_piece(&self, token: LlamaToken) -> Result<String> {
        let mut decoder = UTF_8.new_decoder();
        self.model
            .token_to_piece(token, &mut decoder, true, None)
            .map_err(|e| anyhow::anyhow!("token to piece: {e}"))
    }

    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    fn inject_row(&mut self, row: &[f32], pos: i32, want_logits: bool) -> Result<()> {
        // Occupied slots (stale decode tokens from a post-decode session snapshot)
        // must be dropped first; llama.cpp otherwise returns `n_tokens == 0`.
        trim_kv_from(&mut self.ctx, pos.max(0) as usize)?;
        let mut embd = EmbdBatch::new(1, self.n_embd);
        embd.add(row, pos, want_logits)
            .context("add boundary embedding")?;
        let mut batch = into_llama_batch(embd)?;
        self.ctx
            .decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("inject boundary at {pos}: {e}"))
    }
}

fn split_prefill_batched() -> bool {
    aqd_profile::dev_var("AQD_SPLIT_PREFILL_BATCH").map(|v| v != "0").unwrap_or(true)
}

fn split_prefill_check() -> bool {
    aqd_profile::dev_var("AQD_SPLIT_PREFILL_CHECK").map(|v| v == "1").unwrap_or(false)
}

/// Run a full physical split in-process (upstream + downstream engines).
pub fn run_physical_split(
    upstream_model: &LlamaModel,
    upstream_path: &std::path::Path,
    upstream_ctx_params: LlamaContextParams,
    upstream_layer_start: u32,
    upstream_layer_end: u32,
    downstream_model: &LlamaModel,
    downstream_ctx_params: LlamaContextParams,
    _downstream_layer_start: u32,
    _downstream_layer_end: u32,
    messages: &[ChatMessage],
    max_tokens: u32,
    chunk_size: u32,
) -> Result<Vec<String>> {
    let prompt_tokens = tokenize_chat(upstream_model, messages, &ReasoningOptions::default())?;
    let total = prompt_tokens.len() as u32;
    let chunk_size = chunk_size.max(1);

    let mut upstream = UpstreamGraph::open(
        upstream_model,
        upstream_ctx_params,
        upstream_path,
        upstream_layer_start,
        upstream_layer_end,
    )?;
    let sampling = SamplingParams {
        seed: Some(42),
        ..SamplingParams::default()
    };
    let mut downstream = DownstreamGraph::open(downstream_model, downstream_ctx_params, &sampling)?;

    let mut offset = 0u32;
    while offset < total {
        let end = (offset + chunk_size).min(total) as usize;
        let start = offset as usize;
        let final_chunk = end as u32 >= total;
        let handoff =
            upstream.prefill_chunk(&prompt_tokens[start..end], offset, total, final_chunk)?;
        downstream.apply_prefill_chunk(&handoff)?;
        offset = end as u32;
    }

    let mut pieces = Vec::new();
    let mut sample_idx = -1i32; // last output row of the final prefill decode
    for step in 0..max_tokens.max(1) {
        let Some(token) = downstream.sample_one(sample_idx)? else {
            break;
        };
        pieces.push(downstream.token_to_piece(token)?);

        if step + 1 >= max_tokens {
            break;
        }

        let pos = downstream.seq_len() as i32;
        let boundary = upstream.decode_boundary(token, pos)?;
        downstream.apply_decode_boundary(&boundary)?;
        sample_idx = 0;
    }
    Ok(pieces)
}

pub fn tokenize_chat(
    model: &LlamaModel,
    messages: &[ChatMessage],
    reasoning: &ReasoningOptions,
) -> Result<Vec<LlamaToken>> {
    Ok(render_chat_prompt(
        model,
        messages,
        reasoning,
        &aqd_proto::ToolCallParams::default(),
    )?
    .0)
}

pub fn default_ctx_params(n_ctx: u32, n_threads: Option<i32>) -> LlamaContextParams {
    default_ctx_params_with_dtype(n_ctx, n_threads, aqd_model_package::DEFAULT_KV_CACHE_DTYPE)
}

pub fn default_ctx_params_with_dtype(
    n_ctx: u32,
    n_threads: Option<i32>,
    kv_cache_dtype: aqd_model_package::KvCacheDtype,
) -> LlamaContextParams {
    let n_ctx = NonZeroU32::new(n_ctx.max(512)).expect("n_ctx");
    let mut ctx_params = crate::kv_cache::apply_kv_cache(
        LlamaContextParams::default().with_n_ctx(Some(n_ctx)),
        kv_cache_dtype,
    );
    if let Some(threads) = n_threads {
        ctx_params = ctx_params
            .with_n_threads(threads)
            .with_n_threads_batch(threads);
    }
    ctx_params
}
