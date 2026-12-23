//! Classic speculative decoding with an optional draft GGUF (F2.5).
//!
//! Draft propose uses a persistent [`DraftSession`]: KV and sampler state track the
//! target-committed context incrementally instead of re-prefilling every window.
//! Target verify decodes one proposal at a time (safe for M-RoPE / hybrid Qwen3.5).
//! Auto-fallback (F2.5e) disables the draft when acceptance is too low to beat target-only decode.

use std::num::NonZeroU32;
use std::path::Path;

use anyhow::{Context, Result};
use aqd_model_package::SpeculativeDraftConfig;
use encoding_rs::UTF_8;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use tracing::{debug, info, warn};

use crate::backend::shared_backend;
use crate::engine::{fixed_sampler, prefill_decode_tokens_at, prefill_last_sample_idx};

const DEFAULT_DRAFT_N_CTX_CAP: u32 = 2048;

/// Minimum speculative windows before evaluating auto-fallback (F2.5e).
const FALLBACK_MIN_WINDOWS: u32 = 3;
/// Mean output tokens per window below this → draft overhead likely dominates.
const FALLBACK_MIN_MEAN_OUTPUT: f32 = 1.35;
/// Fraction of windows with reject-at-0 above this → disable draft.
const FALLBACK_MAX_REJECT_AT_ZERO_RATE: f32 = 0.75;
/// Draft proposal acceptance rate below this → disable draft.
const FALLBACK_MIN_DRAFT_ACCEPT_RATE: f32 = 0.25;

pub struct DraftModel {
    model: LlamaModel,
    ctx_params: LlamaContextParams,
    n_ctx: u32,
}

/// Per-request persistent draft context (F2.5a) and sampler (repeat penalties aligned with target).
pub struct DraftSession<'a> {
    model: &'a LlamaModel,
    ctx: llama_cpp_2::context::LlamaContext<'a>,
    /// Tokens currently represented in draft KV (context + in-flight proposals).
    tokens: Vec<LlamaToken>,
    sampler: LlamaSampler,
    n_ctx: u32,
    /// Start index of the current `desired` slice within the full target context.
    window_start: usize,
    /// Logits row for the next `LlamaSampler::sample` call (see `prefill_last_sample_idx`).
    sample_idx: i32,
}

impl DraftModel {
    pub fn load(
        path: &Path,
        n_ctx: u32,
        n_gpu_layers: u32,
        n_threads: Option<i32>,
        kv_cache_dtype: aqd_model_package::KvCacheDtype,
    ) -> Result<Self> {
        let backend = shared_backend().context("init llama backend for draft")?;
        let model_params = LlamaModelParams::default().with_n_gpu_layers(n_gpu_layers);
        let model = LlamaModel::load_from_file(backend, path, &model_params)
            .with_context(|| format!("load draft model {}", path.display()))?;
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
        Ok(Self {
            model,
            ctx_params,
            n_ctx: n_ctx.get(),
        })
    }

    pub fn n_vocab(&self) -> i32 {
        self.model.n_vocab()
    }

    pub fn open_session(&self) -> Result<DraftSession<'_>> {
        let ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create draft session context")?;
        Ok(DraftSession {
            model: &self.model,
            ctx,
            tokens: Vec::new(),
            sampler: fixed_sampler(&self.model),
            n_ctx: self.n_ctx,
            window_start: 0,
            sample_idx: 0,
        })
    }
}

/// Tail of `desired` that fits in the draft context window.
fn draft_context_window<'a>(desired: &'a [LlamaToken], n_ctx: u32) -> (usize, &'a [LlamaToken]) {
    let n_ctx = n_ctx as usize;
    let window_start = desired.len().saturating_sub(n_ctx);
    (window_start, &desired[window_start..])
}

impl<'a> DraftSession<'a> {
    /// Align draft KV with `context` (= prompt + target-accepted tokens). Hybrid models
    /// (Qwen3.5) cannot partial-trim proposal tails — rebuild the window when it changes.
    fn sync_to_context(&mut self, desired: &[LlamaToken]) -> Result<()> {
        if desired.is_empty() {
            self.sync_sampler_to_committed(desired);
            return Ok(());
        }

        let (window_start, window) = draft_context_window(desired, self.n_ctx);
        self.window_start = window_start;

        if self.tokens != window {
            self.ctx.clear_kv_cache();
            self.tokens.clear();
            prefill_decode_tokens_at(
                &mut self.ctx,
                window,
                0,
                false,
                window.len() as u32,
                &mut None,
            )?;
            self.tokens.extend_from_slice(window);
            self.sample_idx = prefill_last_sample_idx(window.len());
            debug!(
                len = window.len(),
                window_start,
                sample_idx = self.sample_idx,
                "draft session resynced"
            );
        }

        self.sync_sampler_to_committed(window);
        Ok(())
    }

    /// Rebuild draft sampler penalty state to match target-committed tokens only.
    fn sync_sampler_to_committed(&mut self, committed: &[LlamaToken]) {
        self.sampler.reset();
        if !committed.is_empty() {
            self.sampler.accept_many(committed);
        }
    }

    /// Sample up to `n_draft` proposals from the current synced context.
    fn propose(&mut self, n_draft: u32) -> Result<Vec<LlamaToken>> {
        if self.tokens.is_empty() {
            return Ok(Vec::new());
        }

        let mut proposals = Vec::new();
        let mut pos = self.tokens.len() as i32;
        let mut step_batch = LlamaBatch::new(1, 1);
        let mut sample_idx = self.sample_idx;

        for _ in 0..n_draft {
            let token = self.sampler.sample(&self.ctx, sample_idx);
            if self.model.is_eog_token(token) {
                break;
            }
            self.sampler.accept(token);

            step_batch.clear();
            step_batch
                .add(token, pos, &[0], true)
                .map_err(|e| anyhow::anyhow!("draft step batch add: {e}"))?;
            self.ctx
                .decode(&mut step_batch)
                .map_err(|e| anyhow::anyhow!("draft decode step: {e}"))?;

            proposals.push(token);
            self.tokens.push(token);
            pos += 1;
            sample_idx = 0;
        }

        self.sample_idx = sample_idx;

        Ok(proposals)
    }
}

pub fn n_draft_from_config(config: &SpeculativeDraftConfig) -> u32 {
    config.n_draft.unwrap_or(4).max(1).min(16)
}

/// Resolve draft context size (F2.5c): manifest override, else min(target, cap).
pub fn draft_n_ctx_from_config(target_n_ctx: u32, config: Option<&SpeculativeDraftConfig>) -> u32 {
    config
        .and_then(|c| c.draft_n_ctx)
        .unwrap_or_else(|| target_n_ctx.min(DEFAULT_DRAFT_N_CTX_CAP))
        .max(512)
}

/// Sample from current logits, decode the token into KV, return `(token, piece)` or EOG.
fn sample_decode_one(
    target_model: &LlamaModel,
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    sampler: &mut llama_cpp_2::sampling::LlamaSampler,
    batch: &mut LlamaBatch,
    n_cur: &mut i32,
    sample_idx: i32,
    decoder: &mut encoding_rs::Decoder,
) -> Result<Option<(LlamaToken, String)>> {
    let token = sampler.sample(ctx, sample_idx);
    if target_model.is_eog_token(token) {
        return Ok(None);
    }
    sampler.accept(token);
    let piece = token_to_piece(target_model, token, decoder)?;

    batch.clear();
    batch
        .add(token, *n_cur, &[0], true)
        .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
    *n_cur += 1;
    ctx.decode(batch)
        .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
    Ok(Some((token, piece)))
}

fn decode_token(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    batch: &mut LlamaBatch,
    token: LlamaToken,
    pos: i32,
) -> Result<()> {
    batch.clear();
    batch
        .add(token, pos, &[0], true)
        .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
    ctx.decode(batch)
        .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
    Ok(())
}

struct VerifyEmit {
    tokens: Vec<LlamaToken>,
    pieces: Vec<String>,
    stopped: bool,
    n_proposed: usize,
    n_draft_accepted: usize,
    reject_at_zero: bool,
}

/// Per-request speculative metrics for auto-fallback (F2.5e).
#[derive(Debug, Default)]
struct SpecSessionStats {
    windows: u32,
    output_tokens: u32,
    draft_proposed: u32,
    draft_accepted: u32,
    reject_at_zero: u32,
    fell_back: bool,
}

impl SpecSessionStats {
    fn record_window(&mut self, emit: &VerifyEmit) {
        self.windows += 1;
        self.output_tokens += emit.tokens.len() as u32;
        self.draft_proposed += emit.n_proposed as u32;
        self.draft_accepted += emit.n_draft_accepted as u32;
        if emit.reject_at_zero {
            self.reject_at_zero += 1;
        }
    }

    fn should_fallback(&self) -> bool {
        if self.windows < FALLBACK_MIN_WINDOWS {
            return false;
        }
        let mean_output = self.output_tokens as f32 / self.windows as f32;
        if mean_output < FALLBACK_MIN_MEAN_OUTPUT {
            return true;
        }
        let reject_at_zero_rate = self.reject_at_zero as f32 / self.windows as f32;
        if reject_at_zero_rate >= FALLBACK_MAX_REJECT_AT_ZERO_RATE {
            return true;
        }
        if self.draft_proposed > 0 {
            let accept_rate = self.draft_accepted as f32 / self.draft_proposed as f32;
            if accept_rate < FALLBACK_MIN_DRAFT_ACCEPT_RATE {
                return true;
            }
        }
        false
    }

    fn mean_output_per_window(&self) -> f32 {
        if self.windows == 0 {
            0.0
        } else {
            self.output_tokens as f32 / self.windows as f32
        }
    }

    fn draft_accept_rate(&self) -> f32 {
        if self.draft_proposed == 0 {
            0.0
        } else {
            self.draft_accepted as f32 / self.draft_proposed as f32
        }
    }
}

/// Sequential target verify: one decode per accepted token. Avoids batched proposal
/// KV on M-RoPE / hybrid models (Qwen3.5) where partial `seq_rm` and position checks fail.
fn verify_proposals(
    target_model: &LlamaModel,
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    sampler: &mut llama_cpp_2::sampling::LlamaSampler,
    batch: &mut LlamaBatch,
    n_cur: &mut i32,
    sample_idx: i32,
    proposals: &[LlamaToken],
    decoder: &mut encoding_rs::Decoder,
    remaining: usize,
) -> Result<VerifyEmit> {
    let mut out = VerifyEmit {
        tokens: Vec::new(),
        pieces: Vec::new(),
        stopped: false,
        n_proposed: proposals.len(),
        n_draft_accepted: 0,
        reject_at_zero: false,
    };
    if proposals.is_empty() || remaining == 0 {
        return Ok(out);
    }

    let verified_0 = sampler.sample(ctx, sample_idx);
    if target_model.is_eog_token(verified_0) {
        sampler.accept(verified_0);
        out.tokens.push(verified_0);
        out.pieces
            .push(token_to_piece(target_model, verified_0, decoder)?);
        out.stopped = true;
        return Ok(out);
    }

    if verified_0 != proposals[0] {
        sampler.accept(verified_0);
        out.tokens.push(verified_0);
        out.pieces
            .push(token_to_piece(target_model, verified_0, decoder)?);
        decode_token(ctx, batch, verified_0, *n_cur)?;
        *n_cur += 1;
        out.reject_at_zero = true;
        info!(
            accepted = 0,
            proposed = proposals.len(),
            "speculative reject"
        );
        return Ok(out);
    }

    sampler.accept(verified_0);
    out.tokens.push(proposals[0]);
    out.pieces
        .push(token_to_piece(target_model, proposals[0], decoder)?);
    out.n_draft_accepted = 1;
    decode_token(ctx, batch, proposals[0], *n_cur)?;
    *n_cur += 1;

    if out.tokens.len() >= remaining {
        out.stopped = true;
        return Ok(out);
    }

    let mut n_accepted = 1usize;
    for i in 1..proposals.len() {
        let verified = sampler.sample(ctx, 0);
        if target_model.is_eog_token(verified) {
            sampler.accept(verified);
            decode_token(ctx, batch, verified, *n_cur)?;
            *n_cur += 1;
            out.tokens.push(verified);
            out.pieces
                .push(token_to_piece(target_model, verified, decoder)?);
            out.n_draft_accepted = i;
            out.stopped = true;
            return Ok(out);
        }

        if verified != proposals[i] {
            sampler.accept(verified);
            decode_token(ctx, batch, verified, *n_cur)?;
            *n_cur += 1;
            out.tokens.push(verified);
            out.pieces
                .push(token_to_piece(target_model, verified, decoder)?);
            out.n_draft_accepted = i;
            info!(
                accepted = n_accepted,
                proposed = proposals.len(),
                "speculative reject"
            );
            return Ok(out);
        }

        sampler.accept(verified);
        out.tokens.push(proposals[i]);
        out.pieces
            .push(token_to_piece(target_model, proposals[i], decoder)?);
        n_accepted += 1;
        out.n_draft_accepted = n_accepted;
        decode_token(ctx, batch, proposals[i], *n_cur)?;
        *n_cur += 1;

        if out.tokens.len() >= remaining {
            out.stopped = true;
            return Ok(out);
        }
    }

    debug!(
        n_accepted,
        n_proposed = proposals.len(),
        "speculative accept"
    );

    if out.tokens.len() < remaining {
        let bonus = sampler.sample(ctx, 0);
        if target_model.is_eog_token(bonus) {
            sampler.accept(bonus);
            out.tokens.push(bonus);
            out.pieces
                .push(token_to_piece(target_model, bonus, decoder)?);
            out.stopped = true;
            return Ok(out);
        }
        sampler.accept(bonus);
        decode_token(ctx, batch, bonus, *n_cur)?;
        *n_cur += 1;
        out.tokens.push(bonus);
        out.pieces
            .push(token_to_piece(target_model, bonus, decoder)?);
    }

    Ok(out)
}

pub(crate) fn push_piece(
    pieces: &mut Vec<String>,
    on_piece: &mut Option<&mut dyn FnMut(&str) -> Result<()>>,
    piece: String,
) -> Result<()> {
    if let Some(cb) = on_piece.as_mut() {
        cb(&piece)?;
    }
    pieces.push(piece);
    Ok(())
}

/// Target-model decode loop with optional draft verification.
pub fn sample_with_speculative(
    target_model: &LlamaModel,
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    mut n_cur: i32,
    max_tokens: u32,
    n_ctx: u32,
    first_sample_idx: Option<i32>,
    draft: Option<&DraftModel>,
    prompt_tokens: &[LlamaToken],
    n_draft: u32,
    sampler: &mut LlamaSampler,
    mut on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
) -> Result<Vec<String>> {
    let mut decoder = UTF_8.new_decoder();
    let mut pieces = Vec::new();
    let limit = max_tokens.max(1);
    let mut batch = LlamaBatch::new(512, 1);
    let mut sample_idx =
        first_sample_idx.unwrap_or_else(|| prefill_last_sample_idx(n_cur.max(0) as usize));
    let mut accepted_tokens: Vec<LlamaToken> = Vec::new();
    let n_ctx = n_ctx.max(512) as i32;

    let mut draft_session = if let Some(model) = draft {
        Some(model.open_session()?)
    } else {
        None
    };
    let mut spec_stats = SpecSessionStats::default();

    while pieces.len() < limit as usize {
        if n_cur >= n_ctx {
            break;
        }
        if draft_session.is_none() {
            let Some((token, piece)) = sample_decode_one(
                target_model,
                ctx,
                sampler,
                &mut batch,
                &mut n_cur,
                sample_idx,
                &mut decoder,
            )?
            else {
                break;
            };
            accepted_tokens.push(token);
            push_piece(&mut pieces, &mut on_piece, piece)?;
            sample_idx = 0;
            continue;
        }

        let context: Vec<LlamaToken> = prompt_tokens
            .iter()
            .chain(accepted_tokens.iter())
            .copied()
            .collect();
        let session = draft_session.as_mut().expect("draft session");
        session.sync_to_context(&context)?;
        let proposals = session.propose(n_draft)?;

        if proposals.is_empty() {
            let Some((token, piece)) = sample_decode_one(
                target_model,
                ctx,
                sampler,
                &mut batch,
                &mut n_cur,
                sample_idx,
                &mut decoder,
            )?
            else {
                break;
            };
            accepted_tokens.push(token);
            push_piece(&mut pieces, &mut on_piece, piece)?;
            sample_idx = 0;
            continue;
        }

        let remaining = limit as usize - pieces.len();
        let emit = verify_proposals(
            target_model,
            ctx,
            sampler,
            &mut batch,
            &mut n_cur,
            sample_idx,
            &proposals,
            &mut decoder,
            remaining,
        )?;

        spec_stats.record_window(&emit);
        let stopped = emit.stopped;
        for (token, piece) in emit.tokens.into_iter().zip(emit.pieces) {
            accepted_tokens.push(token);
            push_piece(&mut pieces, &mut on_piece, piece)?;
        }
        sample_idx = 0;

        if spec_stats.should_fallback() {
            info!(
                windows = spec_stats.windows,
                mean_output = spec_stats.mean_output_per_window(),
                draft_accept_rate = spec_stats.draft_accept_rate(),
                reject_at_zero = spec_stats.reject_at_zero,
                "speculative auto-fallback to target-only decode"
            );
            spec_stats.fell_back = true;
            draft_session = None;
        }

        if stopped || pieces.len() >= limit as usize {
            break;
        }
    }

    if spec_stats.windows > 0 {
        debug!(
            windows = spec_stats.windows,
            output_tokens = spec_stats.output_tokens,
            draft_accepted = spec_stats.draft_accepted,
            draft_proposed = spec_stats.draft_proposed,
            fell_back = spec_stats.fell_back,
            mean_output = spec_stats.mean_output_per_window(),
            draft_accept_rate = spec_stats.draft_accept_rate(),
            "speculative session complete"
        );
    }

    Ok(pieces)
}

/// Draft and target must share vocabulary size (necessary, not sufficient for acceptance).
pub fn validate_draft_vocab(target: &LlamaModel, draft: &DraftModel) -> Result<()> {
    let tv = target.n_vocab();
    let dv = draft.n_vocab();
    if tv != dv {
        warn!(
            target_vocab = tv,
            draft_vocab = dv,
            "speculative draft vocab mismatch; disabling draft model"
        );
        anyhow::bail!("draft vocab {dv} != target vocab {tv}");
    }
    Ok(())
}

pub(crate) fn token_to_piece(
    model: &LlamaModel,
    token: LlamaToken,
    decoder: &mut encoding_rs::Decoder,
) -> Result<String> {
    model
        .token_to_piece(token, decoder, true, None)
        .map_err(|e| anyhow::anyhow!("token to piece: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn common_prefix_len(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
        a.iter()
            .zip(b.iter())
            .take_while(|(left, right)| left == right)
            .count()
    }

    #[test]
    fn common_prefix_len_matches_shared_start() {
        let a = [LlamaToken(1), LlamaToken(2), LlamaToken(3), LlamaToken(9)];
        let b = [LlamaToken(1), LlamaToken(2), LlamaToken(3), LlamaToken(4)];
        assert_eq!(common_prefix_len(&a, &b), 3);
    }

    #[test]
    fn fallback_triggers_on_low_mean_output() {
        let mut stats = SpecSessionStats::default();
        for _ in 0..3 {
            stats.record_window(&VerifyEmit {
                tokens: vec![LlamaToken(1)],
                pieces: vec!["a".into()],
                stopped: false,
                n_proposed: 4,
                n_draft_accepted: 0,
                reject_at_zero: true,
            });
        }
        assert!(stats.should_fallback());
    }

    #[test]
    fn fallback_waits_until_min_windows() {
        let mut stats = SpecSessionStats::default();
        stats.record_window(&VerifyEmit {
            tokens: vec![LlamaToken(1)],
            pieces: vec!["a".into()],
            stopped: false,
            n_proposed: 4,
            n_draft_accepted: 0,
            reject_at_zero: true,
        });
        assert!(!stats.should_fallback());
    }

    #[test]
    fn fallback_holds_on_high_acceptance() {
        let mut stats = SpecSessionStats::default();
        for _ in 0..4 {
            stats.record_window(&VerifyEmit {
                tokens: vec![
                    LlamaToken(1),
                    LlamaToken(2),
                    LlamaToken(3),
                    LlamaToken(4),
                    LlamaToken(5),
                ],
                pieces: vec!["a".into(), "b".into(), "c".into(), "d".into(), "e".into()],
                stopped: false,
                n_proposed: 4,
                n_draft_accepted: 4,
                reject_at_zero: false,
            });
        }
        assert!(!stats.should_fallback());
    }

    #[test]
    fn draft_context_window_keeps_tail_within_n_ctx() {
        let tokens: Vec<LlamaToken> = (0..10).map(LlamaToken).collect();
        let (start, window) = draft_context_window(&tokens, 4);
        assert_eq!(start, 6);
        assert_eq!(window.len(), 4);
        assert_eq!(window[0], LlamaToken(6));
    }

    #[test]
    fn prefill_last_sample_idx_matches_chunk_tail() {
        assert_eq!(prefill_last_sample_idx(512), 511);
        assert_eq!(prefill_last_sample_idx(513), 0);
        assert_eq!(prefill_last_sample_idx(100), 99);
    }

    #[test]
    fn draft_n_ctx_defaults_to_cap() {
        assert_eq!(draft_n_ctx_from_config(8192, None), 2048);
        assert_eq!(
            draft_n_ctx_from_config(
                8192,
                Some(&SpeculativeDraftConfig {
                    draft_model_path: "d.gguf".into(),
                    n_draft: None,
                    draft_n_ctx: Some(4096),
                    draft_gpu_layers: None,
                })
            ),
            4096
        );
    }
}
