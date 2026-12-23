//! Dedicated thread owning upstream llama state for WAN split jobs.

use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result};
use llama_cpp_2::token::LlamaToken;

use crate::engine::LlamaEngine;
use crate::handoff::{PrefillHandoff, FLAG_UPSTREAM_DECODE_REQUEST};
use crate::physical_job::chunk_prompt_tokens;
use crate::session_cache::CachedSession;

/// How many prompt tokens upstream may skip on the activation wire.
///
/// Only skip when upstream's local hit is fully covered by downstream's reported
/// cache. If upstream has a longer hit than downstream, return 0 and cold-prefill
/// the wire so downstream is never left without activations.
pub fn wire_cache_skip_len(upstream_hit_len: usize, downstream_cached_prefix: usize) -> usize {
    let overlap = upstream_hit_len.min(downstream_cached_prefix);
    if overlap == upstream_hit_len {
        overlap
    } else {
        0
    }
}

enum UpstreamCommand {
    ExportPrefill {
        prompt_tokens: Vec<LlamaToken>,
        chunk_size: u32,
        cached: Option<CachedSession>,
        downstream_cached_prefix: usize,
        /// Receives each handoff as soon as the chunk is computed.
        handoff_tx: SyncSender<PrefillHandoff>,
        progress_tx: Option<SyncSender<(u32, u32)>>,
        respond_to: Sender<Result<()>>,
    },
    ExportSessionState {
        prompt_tokens: Vec<LlamaToken>,
        respond_to: Sender<Result<Vec<u8>>>,
    },
    PrefillChunk {
        tokens: Vec<LlamaToken>,
        chunk_start: u32,
        total_seq_len: u32,
        final_chunk: bool,
        respond_to: Sender<Result<PrefillHandoff>>,
    },
    DecodeBoundary {
        token: LlamaToken,
        pos: i32,
        respond_to: Sender<Result<PrefillHandoff>>,
    },
    Shutdown,
}

pub struct UpstreamJobHandle {
    cmd_tx: Sender<UpstreamCommand>,
    join: Option<JoinHandle<()>>,
    /// Batched stage (crate::stage_batch): this job's sequence in the shared upstream context.
    shared: Option<crate::stage_batch::SeqHandle>,
}

impl UpstreamJobHandle {
    /// A job on the shared, batched upstream stage (no own thread or context; no session cache).
    pub fn shared(seq: crate::stage_batch::SeqHandle) -> Self {
        let (cmd_tx, _rx) = mpsc::channel();
        Self { cmd_tx, join: None, shared: Some(seq) }
    }

    pub fn spawn(engine: std::sync::Arc<LlamaEngine>) -> Result<Self> {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let join = thread::Builder::new()
            .name("aqd-upstream".into())
            .spawn(move || {
                if let Err(err) = upstream_thread_main(engine, cmd_rx) {
                    tracing::error!(%err, "upstream job thread failed");
                }
            })
            .context("spawn upstream thread")?;
        Ok(Self {
            cmd_tx,
            join: Some(join),
            shared: None,
        })
    }

    /// Stream prefill handoffs as each chunk is computed.
    ///
    /// `handoff_tx` receives chunks immediately so the caller can forward them
    /// downstream without waiting for the full prompt. Channel close after this
    /// returns (Ok or Err) signals completion.
    pub fn export_prefill_streaming(
        &self,
        prompt_tokens: &[LlamaToken],
        chunk_size: u32,
        cached: Option<CachedSession>,
        downstream_cached_prefix: usize,
        handoff_tx: SyncSender<PrefillHandoff>,
        progress_tx: Option<SyncSender<(u32, u32)>>,
    ) -> Result<()> {
        if let Some(seq) = self.shared.as_ref() {
            anyhow::ensure!(cached.is_none(), "batched upstream stage has no session cache");
            let _ = downstream_cached_prefix;
            let total = prompt_tokens.len() as u32;
            for (offset, slice, final_chunk) in chunk_prompt_tokens(prompt_tokens, chunk_size) {
                let handoff = seq.up_prefill(&slice, offset, total, final_chunk)?;
                if let Some(tx) = progress_tx.as_ref() {
                    let _ = tx.send((offset + slice.len() as u32, total));
                }
                handoff_tx.send(handoff).context("prefill handoff consumer closed")?;
            }
            return Ok(());
        }
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(UpstreamCommand::ExportPrefill {
                prompt_tokens: prompt_tokens.to_vec(),
                chunk_size,
                cached,
                downstream_cached_prefix,
                handoff_tx,
                progress_tx,
                respond_to: tx,
            })
            .context("upstream export prefill channel closed")?;
        rx.recv().context("upstream export prefill response")?
    }

    /// Collect all prefill handoffs (convenience for tests / local pipelines).
    pub fn export_prefill(
        &self,
        prompt_tokens: &[LlamaToken],
        chunk_size: u32,
        cached: Option<CachedSession>,
        downstream_cached_prefix: usize,
        progress_tx: Option<SyncSender<(u32, u32)>>,
    ) -> Result<Vec<PrefillHandoff>> {
        let (handoff_tx, handoff_rx) = mpsc::sync_channel(8);
        let collect = thread::spawn(move || {
            let mut out = Vec::new();
            while let Ok(handoff) = handoff_rx.recv() {
                out.push(handoff);
            }
            out
        });
        let stream_result = self.export_prefill_streaming(
            prompt_tokens,
            chunk_size,
            cached,
            downstream_cached_prefix,
            handoff_tx,
            progress_tx,
        );
        let handoffs = collect
            .join()
            .map_err(|_| anyhow::anyhow!("prefill handoff collector panicked"))?;
        stream_result?;
        Ok(handoffs)
    }

    /// Snapshot session KV at the current (prefill-complete) boundary.
    /// Must run before any decode boundary mutates the live context.
    pub fn export_session_state(&self, prompt_tokens: &[LlamaToken]) -> Result<Vec<u8>> {
        anyhow::ensure!(self.shared.is_none(), "batched upstream stage has no per-job session state");
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(UpstreamCommand::ExportSessionState {
                prompt_tokens: prompt_tokens.to_vec(),
                respond_to: tx,
            })
            .context("upstream export session channel closed")?;
        rx.recv().context("upstream export session response")?
    }

    pub fn prefill_chunk(
        &self,
        tokens: &[LlamaToken],
        chunk_start: u32,
        total_seq_len: u32,
        final_chunk: bool,
    ) -> Result<PrefillHandoff> {
        if let Some(seq) = self.shared.as_ref() {
            return seq.up_prefill(tokens, chunk_start, total_seq_len, final_chunk);
        }
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(UpstreamCommand::PrefillChunk {
                tokens: tokens.to_vec(),
                chunk_start,
                total_seq_len,
                final_chunk,
                respond_to: tx,
            })
            .context("upstream prefill channel closed")?;
        rx.recv().context("upstream prefill response")?
    }

    pub fn decode_boundary(&self, token: LlamaToken, pos: i32) -> Result<PrefillHandoff> {
        if let Some(seq) = self.shared.as_ref() {
            return seq.up_decode(token, pos);
        }
        let (tx, rx) = mpsc::channel();
        self.cmd_tx
            .send(UpstreamCommand::DecodeBoundary {
                token,
                pos,
                respond_to: tx,
            })
            .context("upstream decode channel closed")?;
        rx.recv().context("upstream decode response")?
    }

    pub fn decode_boundary_token(&self, token: u32, pos: i32) -> Result<PrefillHandoff> {
        self.decode_boundary(LlamaToken(token as i32), pos)
    }

    /// Rows for several ids from `pos` (MTP across the pipe; batched stage only for more than one id).
    pub fn decode_boundary_rows(&self, tokens: &[u32], pos: i32) -> Result<PrefillHandoff> {
        match (tokens, self.shared.as_ref()) {
            ([t], _) => self.decode_boundary_token(*t, pos),
            (_, Some(seq)) => {
                let ids: Vec<LlamaToken> = tokens.iter().map(|t| LlamaToken(*t as i32)).collect();
                seq.up_decode_rows(&ids, pos)
            }
            _ => anyhow::bail!("multi-row decode requests need the batched upstream stage"),
        }
    }
}

impl Drop for UpstreamJobHandle {
    fn drop(&mut self) {
        if self.shared.is_some() {
            return; // SeqHandle's own drop frees the sequence
        }
        let _ = self.cmd_tx.send(UpstreamCommand::Shutdown);
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn upstream_thread_main(
    engine: std::sync::Arc<LlamaEngine>,
    cmd_rx: Receiver<UpstreamCommand>,
) -> Result<()> {
    let mut graph = engine.open_upstream_graph()?;
    for cmd in cmd_rx {
        match cmd {
            UpstreamCommand::ExportPrefill {
                prompt_tokens,
                chunk_size,
                cached,
                downstream_cached_prefix,
                handoff_tx,
                progress_tx,
                respond_to,
            } => {
                let result = (|| {
                    let total = prompt_tokens.len() as u32;
                    let upstream_hit_len = cached
                        .as_ref()
                        .map(|hit| hit.prompt_tokens.len())
                        .unwrap_or(0);
                    let skip_len = wire_cache_skip_len(upstream_hit_len, downstream_cached_prefix);
                    let mut suffix_start = 0usize;
                    if skip_len > 0 {
                        if let Some(hit) = cached.as_ref() {
                            suffix_start = graph.restore_cached_session(hit)?;
                            // Restore may report the full hit; only skip what wire allows.
                            suffix_start = suffix_start.min(skip_len);
                            if let Some(tx) = progress_tx.as_ref() {
                                let _ = tx.send((suffix_start as u32, total));
                            }
                        }
                    } else if upstream_hit_len > 0 {
                        tracing::info!(
                            upstream_hit = upstream_hit_len,
                            downstream_cached = downstream_cached_prefix,
                            "upstream cache hit exceeds downstream coverage; cold-prefilling wire"
                        );
                    }
                    let mut streamed = 0u32;
                    for (offset, slice, _) in
                        chunk_prompt_tokens(&prompt_tokens[suffix_start..], chunk_size)
                    {
                        let chunk_start = suffix_start as u32 + offset;
                        let final_chunk = chunk_start + slice.len() as u32 >= total;
                        let handoff =
                            graph.prefill_chunk(&slice, chunk_start, total, final_chunk)?;
                        if let Some(tx) = progress_tx.as_ref() {
                            let prefilled = chunk_start + slice.len() as u32;
                            let _ = tx.send((prefilled, total));
                        }
                        handoff_tx
                            .send(handoff)
                            .context("prefill handoff consumer closed")?;
                        streamed += 1;
                    }
                    // Both stages share a full prefix hit → zero suffix chunks.
                    // Empty marker is only safe when skip_len covers the whole prompt.
                    if streamed == 0 {
                        tracing::info!(
                            seq_len = total,
                            cached_prefix = suffix_start,
                            downstream_cached = downstream_cached_prefix,
                            "shared full cache hit; sending prefill-complete marker"
                        );
                        if let Some(tx) = progress_tx.as_ref() {
                            let _ = tx.send((total, total));
                        }
                        handoff_tx
                            .send(PrefillHandoff::prefill_cache_hit(total))
                            .context("prefill handoff consumer closed")?;
                    }
                    Ok(())
                })();
                let _ = respond_to.send(result);
            }
            UpstreamCommand::ExportSessionState {
                prompt_tokens,
                respond_to,
            } => {
                let result = graph.export_session_state(&prompt_tokens);
                let _ = respond_to.send(result);
            }
            UpstreamCommand::PrefillChunk {
                tokens,
                chunk_start,
                total_seq_len,
                final_chunk,
                respond_to,
            } => {
                let result = graph.prefill_chunk(&tokens, chunk_start, total_seq_len, final_chunk);
                let _ = respond_to.send(result);
            }
            UpstreamCommand::DecodeBoundary {
                token,
                pos,
                respond_to,
            } => {
                let result = graph.decode_boundary(token, pos);
                let _ = respond_to.send(result);
            }
            UpstreamCommand::Shutdown => break,
        }
    }
    Ok(())
}

/// Decode request for one or several ids from `pos` (MTP: the sampled token plus drafts). One id = the classic request.
pub fn decode_rows_request_handoff(tokens: &[u32], pos: u32) -> PrefillHandoff {
    PrefillHandoff {
        seq_len: pos + tokens.len() as u32,
        hidden_dim: 0,
        hiddens: Vec::new(),
        kv_state: Vec::new(),
        prompt_tokens: tokens.to_vec(),
        flags: FLAG_UPSTREAM_DECODE_REQUEST,
        chunk_start: pos,
        chunk_len: 0,
        wire_dtype: crate::handoff::HandoffWireDtype::F32,
    }
}

#[cfg(test)]
mod tests {
    use super::wire_cache_skip_len;

    #[test]
    fn wire_skip_requires_downstream_coverage() {
        assert_eq!(wire_cache_skip_len(27, 0), 0);
        assert_eq!(wire_cache_skip_len(27, 27), 27);
        assert_eq!(wire_cache_skip_len(10, 27), 10);
        // Upstream longer than downstream → cold wire prefill.
        assert_eq!(wire_cache_skip_len(27, 10), 0);
        assert_eq!(wire_cache_skip_len(0, 0), 0);
    }
}
