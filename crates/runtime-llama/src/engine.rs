use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use aqd_proto::{
    ChatMessage, OutputChunk, ReasoningOptions, SamplingParams, StreamDelta, ToolCallParams,
};
use encoding_rs::UTF_8;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::MtpSpeculative;
use llama_cpp_2::token::LlamaToken;
use std::time::Instant;
use tracing::{info, warn};

use crate::backend::shared_backend;
use crate::embd_batch::{into_llama_batch, EmbdBatch};
use crate::gguf_tensor::{gguf_has_output_norm, read_output_norm_weights};
use crate::handoff::{HandoffWireDtype, PrefillHandoff, FLAG_PREFILL_CHUNK, FLAG_PREFILL_FINAL};
use crate::reasoning::{is_job_cancelled, render_chat_prompt, ParsedGeneration};
use crate::sampling::build_sampler;
use crate::GenerationOutput;

/// Called after prompt KV is ready and before decode mutates the context.
pub(crate) type OnPromptKv<'a> =
    dyn FnMut(&llama_cpp_2::context::LlamaContext<'_>, &[LlamaToken]) -> Result<()> + 'a;

/// Runs after sampling and before the prompt context is freed.
///
/// The caller uses this to emit `done` while the KV cache still exists, then
/// returns so the free can proceed. The engine stays borrowed until it returns.
pub(crate) type BeforeContextFree<'a> = dyn FnMut(&GenerationOutput) -> Result<()> + 'a;

enum HeldPrompt<'a> {
    Ctx(LlamaContext<'a>),
    Mtp(MtpSpeculative<'a>),
}

pub struct EngineConfig {
    pub model_path: PathBuf,
    pub model_id: String,
    pub n_ctx: u32,
    pub n_gpu_layers: u32,
    pub n_threads: Option<i32>,
    pub layer_start: u32,
    pub layer_end: u32,
    pub kv_cache_dtype: aqd_model_package::KvCacheDtype,
    /// Native MTP draft window when set. Single-node only.
    pub mtp_n_max: Option<u32>,
}

pub struct LlamaEngine {
    model: LlamaModel,
    ctx_params: LlamaContextParams,
    n_ctx: u32,
    pub model_id: String,
    pub model_path: PathBuf,
    pub model_bytes: u64,
    layer_start: u32,
    layer_end: u32,
    mtp_n_max: Option<u32>,
}

impl LlamaEngine {
    /// Forward cost (ms) of decoding `rows` tokens for each of `seqs` sequences in one batch, after a
    /// `context`-token prompt per sequence: best of `reps` timed runs after one warm-up, for each `(seqs, rows)`
    /// shape. Every row requests logits, as a speculative verify does. Used by `aqd profile ceiling` (layer 2).
    /// Positions only advance (nothing is rolled back), so hybrid recurrent layers need no snapshots.
    pub fn probe_forward_ms(
        &self,
        shapes: &[(usize, usize)],
        context: usize,
        reps: usize,
    ) -> Result<Vec<(usize, usize, f64)>> {
        let max_seqs = shapes.iter().map(|s| s.0).max().unwrap_or(1).max(1);
        let max_rows = shapes.iter().map(|s| s.0 * s.1).max().unwrap_or(1).max(1);
        // Per sequence: the prompt plus every shape's rows (warm-up + reps), with headroom.
        let per_seq = context + shapes.iter().map(|(_, r)| r * (reps + 1)).sum::<usize>() + 64;
        let n_ctx = NonZeroU32::new((per_seq * max_seqs).max(512) as u32).expect("n_ctx");
        let n_batch = (max_rows.max(context.min(512))) as u32;
        let ctx_params = self
            .ctx_params
            .clone()
            .with_n_ctx(Some(n_ctx))
            .with_n_seq_max(max_seqs as u32)
            .with_n_batch(n_batch)
            .with_n_ubatch(n_batch);
        let mut ctx = self
            .model
            .new_context(shared_backend()?, ctx_params)
            .context("create probe context")?;
        let token = LlamaToken::new(1000);
        let mut pos = vec![0i32; max_seqs];
        // Prompt per sequence, in chunks of n_batch.
        for (seq, p) in pos.iter_mut().enumerate() {
            let mut left = context;
            while left > 0 {
                let n = left.min(n_batch as usize);
                let mut batch = LlamaBatch::new(n, 1);
                for i in 0..n {
                    batch
                        .add(token, *p + i as i32, &[seq as i32], i + 1 == n)
                        .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
                }
                ctx.decode(&mut batch).map_err(|e| anyhow::anyhow!("probe prompt decode: {e}"))?;
                *p += n as i32;
                left -= n;
            }
        }
        let mut out = Vec::with_capacity(shapes.len());
        for &(seqs, rows) in shapes {
            let mut best = f64::MAX;
            for rep in 0..=reps {
                let mut batch = LlamaBatch::new(seqs * rows, 1);
                for (seq, p) in pos.iter().enumerate().take(seqs) {
                    for i in 0..rows {
                        batch
                            .add(token, *p + i as i32, &[seq as i32], true)
                            .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
                    }
                }
                let t = Instant::now();
                ctx.decode(&mut batch).map_err(|e| anyhow::anyhow!("probe decode: {e}"))?;
                // Reading a logit waits for the GPU, so the time covers the whole forward.
                let _ = ctx.get_logits_ith((seqs * rows - 1) as i32).first().copied();
                let ms = t.elapsed().as_secs_f64() * 1000.0;
                for p in pos.iter_mut().take(seqs) {
                    *p += rows as i32;
                }
                if rep > 0 {
                    best = best.min(ms);
                }
            }
            out.push((seqs, rows, best));
        }
        Ok(out)
    }

    pub fn load(config: EngineConfig) -> Result<Self> {
        let model_bytes = std::fs::metadata(&config.model_path)
            .with_context(|| format!("stat model file {}", config.model_path.display()))?
            .len();

        info!(
            model = %config.model_id,
            path = %config.model_path.display(),
            bytes = model_bytes,
            gpu_layers = config.n_gpu_layers,
            layer_start = config.layer_start,
            layer_end = config.layer_end,
            cache_type = %config.kv_cache_dtype,
            "loading GGUF model"
        );

        let backend = shared_backend().context("init llama backend")?;

        // llama.cpp skips MTP / NextN layers unless load_mtp is set; the native MTP draft context needs them.
        // Files without the block (e.g. trunk-only shards) keep MTP off instead of aborting on the first draft.
        let mut mtp_n_max = config.mtp_n_max.filter(|n| *n > 0);
        if mtp_n_max.is_some()
            && !crate::gguf_tensor::gguf_has_nextn(&config.model_path).unwrap_or(false)
        {
            warn!(path = %config.model_path.display(), "MTP requested but the GGUF has no nextn block; MTP off");
            mtp_n_max = None;
        }
        let model_params = LlamaModelParams::default()
            .with_n_gpu_layers(config.n_gpu_layers)
            .with_load_mtp(mtp_n_max.is_some());
        let model =
            LlamaModel::load_from_file(backend, Path::new(&config.model_path), &model_params)
                .with_context(|| format!("load model {}", config.model_path.display()))?;

        let n_ctx = config.n_ctx.max(512);
        let n_ctx_nz = NonZeroU32::new(n_ctx).expect("n_ctx");
        let mut ctx_params = crate::kv_cache::apply_kv_cache(
            LlamaContextParams::default().with_n_ctx(Some(n_ctx_nz)),
            config.kv_cache_dtype,
        );
        if let Some(threads) = config.n_threads {
            ctx_params = ctx_params
                .with_n_threads(threads)
                .with_n_threads_batch(threads);
        }

        if let Err(e) = warmup_model(&model, &ctx_params) {
            warn!(model = %config.model_id, error = %e, "model warmup failed");
        }

        info!(model = %config.model_id, "GGUF model loaded");

        Ok(Self {
            model,
            ctx_params,
            n_ctx,
            model_id: config.model_id,
            model_path: config.model_path,
            model_bytes,
            layer_start: config.layer_start,
            layer_end: config.layer_end,
            mtp_n_max,
        })
    }

    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    pub fn n_ctx_train(&self) -> u32 {
        self.model.n_ctx_train()
    }

    fn clamp_max_tokens_for_prompt(&self, prompt_len: usize, max_tokens: u32) -> Result<u32> {
        if prompt_len as u32 >= self.n_ctx {
            anyhow::bail!(
                "prompt tokens ({prompt_len}) exceed context window ({})",
                self.n_ctx
            );
        }
        Ok(crate::context::clamp_max_tokens(
            self.n_ctx, prompt_len, max_tokens,
        ))
    }

    pub(crate) fn is_full_model(&self) -> bool {
        self.layer_end == u32::MAX && self.layer_start == 0
    }

    fn should_use_mtp(&self) -> bool {
        self.mtp_n_max.is_some() && self.is_full_model()
    }

    /// Manifest assigns a layer sub-range but the GGUF still contains all layers (a logical split).
    fn logical_shard_on_full_weights(&self) -> bool {
        // n_layer() on Inkling 2 Mini counts loop cache slots, so a physical shard
        // would look like a full file. Compare the layers stored in the GGUF.
        logical_shard_on_full_weights(
            self.model.n_layer_phys(),
            self.layer_start,
            self.layer_end,
        )
    }

    fn uses_kv_handoff(&self) -> bool {
        self.is_full_model() || self.logical_shard_on_full_weights()
    }

    /// Stage-0 physical shard: partial GGUF that ends before the model's final norm.
    fn physical_upstream_shard(&self) -> bool {
        !self.is_full_model() && !self.logical_shard_on_full_weights()
    }

    pub fn model(&self) -> &LlamaModel {
        &self.model
    }

    pub(crate) fn ctx_params(&self) -> &LlamaContextParams {
        &self.ctx_params
    }

    /// The package's MTP draft window if this GGUF has a nextn block (any layer range; split stages included).
    pub(crate) fn mtp_n_max_raw(&self) -> Option<u32> {
        self.mtp_n_max
    }

    /// Native MTP draft window when this engine can run MTP (full model with a nextn block).
    pub(crate) fn mtp_window(&self) -> Option<u32> {
        self.mtp_n_max.filter(|_| self.should_use_mtp())
    }

    /// Cold-prefill generation through the batched scheduler (with MTP when the model has it) (several requests share one forward per round).
    pub fn generate_batched(
        &self,
        batcher: &crate::batch::MtpBatcher,
        messages: &[ChatMessage],
        max_tokens: u32,
        reasoning: &ReasoningOptions,
        tools: &ToolCallParams,
        sampling: &SamplingParams,
        mut on_delta: Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
        task_started: Option<Instant>,
        mut on_prefill_progress: Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        mut before_context_free: Option<&mut BeforeContextFree<'_>>,
    ) -> Result<GenerationOutput> {
        let (prompt_tokens, mut parsed_gen, _reasoning) =
            ParsedGeneration::from_model(&self.model, messages, reasoning, tools)?;
        let prompt_total = prompt_tokens.len() as u32;
        let max_tokens = self.clamp_max_tokens_for_prompt(prompt_tokens.len(), max_tokens)?;
        let mut emitted_chunks = 0u32;
        let mut tokens_sampled = 0u32;
        let timing_started = task_started.unwrap_or_else(Instant::now);
        let mut first_token_ms = None;
        let mut collect: Option<&mut Vec<OutputChunk>> = None;
        let mut decoder = encoding_rs::UTF_8.new_decoder();
        {
            let mut on_token = |t: LlamaToken| -> Result<()> {
                let piece = crate::speculative::token_to_piece(&self.model, t, &mut decoder)?;
                tokens_sampled = tokens_sampled.saturating_add(1);
                if piece.is_empty() {
                    if let Some(cb) = on_delta.as_mut() {
                        cb(StreamDelta::default())?;
                    }
                    return Ok(());
                }
                if first_token_ms.is_none() {
                    first_token_ms = Some(timing_started.elapsed().as_millis() as u64);
                }
                parsed_gen.push_piece(&piece, &mut on_delta, &mut collect)?;
                emitted_chunks += 1;
                Ok(())
            };
            crate::batch::run_batched(
                batcher,
                &prompt_tokens,
                max_tokens as usize,
                sampling,
                &mut on_token,
                &mut on_prefill_progress,
            )?;
        }
        let parsed = parsed_gen.finish(&mut on_delta, &mut collect)?;
        let output = GenerationOutput {
            emitted_chunks,
            tokens_sampled,
            prompt_tokens: prompt_total,
            first_token_ms,
            parsed: Some(parsed),
        };
        if let Some(cb) = before_context_free.as_mut() {
            cb(&output)?;
        }
        Ok(output)
    }

    pub fn layer_start(&self) -> u32 {
        self.layer_start
    }

    pub fn layer_end(&self) -> u32 {
        self.layer_end
    }

    pub fn generate(&self, messages: &[ChatMessage], max_tokens: u32) -> Result<String> {
        Ok(self.generate_pieces(messages, max_tokens)?.content_text())
    }

    pub fn generate_pieces(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
    ) -> Result<crate::CollectedGeneration> {
        self.generate_pieces_sampled(messages, max_tokens, &SamplingParams::default())
    }

    /// `generate_pieces` with explicit sampling (e.g. greedy, for comparisons that must be deterministic).
    pub fn generate_pieces_sampled(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        sampling: &SamplingParams,
    ) -> Result<crate::CollectedGeneration> {
        let mut collected = Vec::new();
        let stats = self.generate_pieces_with_options(
            messages,
            max_tokens,
            &ReasoningOptions::default(),
            &ToolCallParams::default(),
            sampling,
            None,
            None,
            4,
            None,
            Some(&mut collected),
            None,
            None,
            None,
            None,
        )?;
        Ok(crate::CollectedGeneration {
            stats,
            chunks: collected,
        })
    }

    pub fn generate_pieces_with_options(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        reasoning: &ReasoningOptions,
        tools: &ToolCallParams,
        sampling: &SamplingParams,
        cached: Option<&crate::session_cache::CachedSession>,
        draft: Option<&crate::speculative::DraftModel>,
        n_draft: u32,
        mut on_delta: Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
        mut collect: Option<&mut Vec<OutputChunk>>,
        task_started: Option<Instant>,
        mut on_prefill_progress: Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        mut on_prompt_kv: Option<&mut OnPromptKv<'_>>,
        mut before_context_free: Option<&mut BeforeContextFree<'_>>,
    ) -> Result<GenerationOutput> {
        let (prompt_tokens, mut parsed_gen, _reasoning) =
            ParsedGeneration::from_model(&self.model, messages, reasoning, tools)?;
        let prompt_total = prompt_tokens.len() as u32;
        let max_tokens = self.clamp_max_tokens_for_prompt(prompt_tokens.len(), max_tokens)?;
        let mut emitted_chunks = 0u32;
        let mut tokens_sampled = 0u32;
        let timing_started = task_started.unwrap_or_else(Instant::now);
        let mut first_token_ms = None;
        let mut sampler = build_sampler(&self.model, sampling);

        let held = {
            let mut on_piece = |piece: &str| -> Result<()> {
                tokens_sampled = tokens_sampled.saturating_add(1);
                if piece.is_empty() {
                    // Still observe cancel between tokens that have no text yet.
                    if let Some(cb) = on_delta.as_mut() {
                        cb(StreamDelta::default())?;
                    }
                    return Ok(());
                }
                if first_token_ms.is_none() {
                    first_token_ms = Some(timing_started.elapsed().as_millis() as u64);
                }
                parsed_gen.push_piece(piece, &mut on_delta, &mut collect)?;
                emitted_chunks += 1;
                Ok(())
            };

            if let Some(hit) = cached {
                match self.generate_from_cached_session(
                    &prompt_tokens,
                    max_tokens,
                    hit,
                    draft,
                    n_draft,
                    &mut sampler,
                    Some(&mut on_piece),
                    prompt_total,
                    &mut on_prefill_progress,
                    &mut on_prompt_kv,
                ) {
                    Ok(ctx) => HeldPrompt::Ctx(ctx),
                    Err(err) if is_job_cancelled(&err) => return Err(err),
                    Err(err) => {
                        tracing::warn!(%err, "session KV cache restore failed; cold prefill");
                        let (mut ctx, _) = self.prefill_context_with_tokens(
                            &prompt_tokens,
                            prompt_total,
                            &mut on_prefill_progress,
                        )?;
                        emit_prompt_kv(&ctx, &prompt_tokens, &mut on_prompt_kv)?;
                        let prompt_ids: Vec<LlamaToken> = prompt_tokens.clone();
                        let n_cur = prompt_tokens.len() as i32;
                        let first_sample_idx = Some(prefill_last_sample_idx(prompt_tokens.len()));
                        crate::speculative::sample_with_speculative(
                            &self.model,
                            &mut ctx,
                            n_cur,
                            max_tokens,
                            self.n_ctx,
                            first_sample_idx,
                            draft,
                            &prompt_ids,
                            n_draft,
                            &mut sampler,
                            Some(&mut on_piece),
                        )?;
                        HeldPrompt::Ctx(ctx)
                    }
                }
            } else if let Some(spec) = self.try_mtp_generate(
                &prompt_tokens,
                max_tokens,
                &mut sampler,
                &mut on_piece,
                &mut on_prefill_progress,
                &mut on_prompt_kv,
            )? {
                HeldPrompt::Mtp(spec)
            } else {
                let (mut ctx, _) = self.prefill_context_with_tokens(
                    &prompt_tokens,
                    prompt_total,
                    &mut on_prefill_progress,
                )?;
                emit_prompt_kv(&ctx, &prompt_tokens, &mut on_prompt_kv)?;
                let prompt_ids: Vec<LlamaToken> = prompt_tokens.clone();
                let n_cur = prompt_tokens.len() as i32;
                let first_sample_idx = Some(prefill_last_sample_idx(prompt_tokens.len()));
                crate::speculative::sample_with_speculative(
                    &self.model,
                    &mut ctx,
                    n_cur,
                    max_tokens,
                    self.n_ctx,
                    first_sample_idx,
                    draft,
                    &prompt_ids,
                    n_draft,
                    &mut sampler,
                    Some(&mut on_piece),
                )?;
                HeldPrompt::Ctx(ctx)
            }
        };

        let parsed = parsed_gen.finish(&mut on_delta, &mut collect)?;
        let output = GenerationOutput {
            emitted_chunks,
            tokens_sampled,
            prompt_tokens: prompt_total,
            first_token_ms,
            parsed: Some(parsed),
        };
        if let Some(cb) = before_context_free.as_mut() {
            cb(&output)?;
        }
        match held {
            HeldPrompt::Ctx(ctx) => drop(ctx),
            HeldPrompt::Mtp(spec) => drop(spec),
        }
        Ok(output)
    }

    /// Native MTP on a cold prefill. `Some` keeps the MTP contexts alive for the caller.
    fn try_mtp_generate(
        &self,
        prompt_tokens: &[LlamaToken],
        max_tokens: u32,
        sampler: &mut LlamaSampler,
        on_piece: &mut dyn FnMut(&str) -> Result<()>,
        on_prefill_progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
    ) -> Result<Option<MtpSpeculative<'_>>> {
        let Some(n_max) = self.mtp_n_max.filter(|_| self.should_use_mtp()) else {
            return Ok(None);
        };
        // Count streamed pieces: once text has reached the client, a fallback re-decode would send it twice
        // (and the sampler has already advanced), so a mid-stream MTP failure fails the request instead.
        let mut emitted = 0usize;
        let mut counting = |piece: &str| -> Result<()> {
            emitted += 1;
            on_piece(piece)
        };
        match crate::mtp::sample_with_mtp(
            &self.model,
            self.ctx_params.clone(),
            prompt_tokens,
            max_tokens,
            self.n_ctx,
            n_max as i32,
            sampler,
            Some(&mut counting),
            on_prefill_progress,
            on_prompt_kv,
        ) {
            Ok(spec) => Ok(Some(spec)),
            Err(err) if is_job_cancelled(&err) => Err(err),
            Err(err) if emitted > 0 => Err(err.context("native MTP failed after streaming output")),
            Err(err) => {
                tracing::warn!(%err, "native MTP failed; falling back to target decode");
                Ok(None)
            }
        }
    }

    fn generate_from_cached_session(
        &self,
        prompt_tokens: &[LlamaToken],
        max_tokens: u32,
        cached: &crate::session_cache::CachedSession,
        draft: Option<&crate::speculative::DraftModel>,
        n_draft: u32,
        sampler: &mut LlamaSampler,
        on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
        prompt_total: u32,
        progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
    ) -> Result<LlamaContext<'_>> {
        let max_tokens = self.clamp_max_tokens_for_prompt(prompt_tokens.len(), max_tokens)?;
        let new_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        anyhow::ensure!(
            new_ids.starts_with(&cached.prompt_tokens),
            "cached token prefix mismatch"
        );
        anyhow::ensure!(
            prompt_tokens.len() >= cached.prompt_tokens.len(),
            "cached prompt shorter than current prompt"
        );

        let mut ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create cached session context")?;

        let path = write_session_file(&cached.kv_state)?;
        let restored = ctx
            .state_load_file(&path, cached.prompt_tokens.len() + max_tokens as usize + 8)
            .map_err(|e| anyhow::anyhow!("load cached session: {e}"))?;
        let _ = std::fs::remove_file(&path);

        if !restored.is_empty() && restored.len() != cached.prompt_tokens.len() {
            anyhow::bail!(
                "cached session token count mismatch: kv {} vs cached {}",
                restored.len(),
                cached.prompt_tokens.len()
            );
        }

        let suffix_start = cached.prompt_tokens.len();
        let (n_cur, prompt_for_decode, first_sample_idx) = if suffix_start < prompt_tokens.len() {
            let suffix = &prompt_tokens[suffix_start..];
            prefill_decode_tokens_at(
                &mut ctx,
                suffix,
                suffix_start,
                false,
                prompt_total,
                progress,
            )
            .map_err(|e| anyhow::anyhow!("cache suffix prefill: {e}"))?;
            let sample_idx = prefill_last_sample_idx(suffix.len());
            (
                prompt_tokens.len() as i32,
                prompt_tokens.to_vec(),
                Some(sample_idx),
            )
        } else {
            if let Some(cb) = progress.as_deref_mut() {
                cb(prompt_total, prompt_total)?;
            }
            // Exact duplicate: KV already ends at the last prompt token; re-decode it for logits.
            let tokens_for_logits = if restored.is_empty() {
                prompt_tokens.to_vec()
            } else {
                restored
            };
            restore_logits_after_session_load(&mut ctx, &tokens_for_logits)?;
            let n = tokens_for_logits.len() as i32;
            (n, prompt_tokens.to_vec(), Some(0))
        };

        emit_prompt_kv(&ctx, prompt_tokens, on_prompt_kv)?;
        crate::speculative::sample_with_speculative(
            &self.model,
            &mut ctx,
            n_cur,
            max_tokens,
            self.n_ctx,
            first_sample_idx,
            draft,
            &prompt_for_decode,
            n_draft,
            sampler,
            on_piece,
        )?;
        Ok(ctx)
    }

    pub fn n_embd(&self) -> u32 {
        u32::try_from(self.model.n_embd()).unwrap_or(896)
    }

    /// Width llama.cpp extracts at `embeddings_ith`. qwen4exp upstream shards
    /// export `hc * n_embd`. Inkling 2 Mini upstream shards export the hidden
    /// state packed with the residual block bank. Every other model stays `n_embd`.
    pub fn n_embd_out(&self) -> u32 {
        u32::try_from(self.model.n_embd_out()).unwrap_or_else(|_| self.n_embd())
    }

    /// Width of injected `llama_batch.embd`. Matches the upstream shard's `n_embd_out`.
    pub fn n_embd_inp(&self) -> u32 {
        u32::try_from(self.model.n_embd_inp()).unwrap_or_else(|_| self.n_embd())
    }

    pub fn open_upstream_graph(&self) -> Result<crate::stage_graph::UpstreamGraph<'_>> {
        crate::stage_graph::UpstreamGraph::open(
            &self.model,
            self.ctx_params.clone(),
            &self.model_path,
            self.layer_start,
            self.layer_end,
        )
    }

    pub fn open_downstream_graph(
        &self,
        sampling: &SamplingParams,
    ) -> Result<crate::stage_graph::DownstreamGraph<'_>> {
        crate::stage_graph::DownstreamGraph::open(&self.model, self.ctx_params.clone(), sampling)
    }

    /// Export prefill handoff for the next pipeline stage.
    ///
    /// Logical split (full GGUF, layer range from model-package.json): exports KV session state so the
    /// downstream stage continues decode without re-running the stack. A physical split exports per-token
    /// boundary hiddens only.
    pub fn export_prefill_handoff(
        &self,
        messages: &[ChatMessage],
        reasoning: &ReasoningOptions,
        tools: &ToolCallParams,
        cached: Option<&crate::session_cache::CachedSession>,
    ) -> Result<PrefillHandoff> {
        let prompt_tokens = self.tokenize_messages(messages, reasoning, tools)?;

        if self.physical_upstream_shard() {
            let hiddens = self.export_physical_boundary_hiddens(&prompt_tokens)?;
            let seq_len = prompt_tokens.len() as u32;
            return Ok(PrefillHandoff {
                seq_len,
                hidden_dim: self.n_embd_out(),
                hiddens,
                kv_state: Vec::new(),
                prompt_tokens: prompt_tokens.iter().map(|t| t.0 as u32).collect(),
                flags: FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL,
                chunk_start: 0,
                chunk_len: seq_len,
                wire_dtype: HandoffWireDtype::F32,
            });
        }

        let prompt_total = prompt_tokens.len() as u32;
        let mut no_progress = None;
        let (ctx, prompt_tokens) = if let Some(hit) = cached {
            match self.prefill_context_from_cache(
                &prompt_tokens,
                hit,
                true,
                prompt_total,
                &mut no_progress,
            ) {
                Ok(pair) => pair,
                Err(err) => {
                    tracing::warn!(%err, "upstream cache restore failed; cold prefill");
                    self.prefill_context_with_logits_tokens(
                        &prompt_tokens,
                        true,
                        prompt_total,
                        &mut no_progress,
                    )?
                }
            }
        } else {
            self.prefill_context_with_logits_tokens(
                &prompt_tokens,
                true,
                prompt_total,
                &mut no_progress,
            )?
        };
        let kv_state = if self.uses_kv_handoff() {
            export_session_state(&ctx, &prompt_tokens)?
        } else {
            Vec::new()
        };
        let hiddens = collect_position_hiddens(&ctx, self.n_embd() as usize, prompt_tokens.len())?;
        let seq_len = prompt_tokens.len() as u32;

        Ok(PrefillHandoff {
            seq_len,
            hidden_dim: self.n_embd(),
            hiddens,
            kv_state,
            prompt_tokens: prompt_tokens.iter().map(|t| t.0 as u32).collect(),
            flags: if self.uses_kv_handoff() {
                crate::handoff::FLAG_HAS_KV
            } else {
                FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL
            },
            chunk_start: 0,
            chunk_len: seq_len,
            wire_dtype: HandoffWireDtype::F32,
        })
    }

    /// Continue generation from an upstream [`PrefillHandoff`], collecting pieces (tests).
    ///
    /// Uses a fixed seed so logical-split parity tests stay deterministic.
    pub fn continue_from_handoff(
        &self,
        handoff: &PrefillHandoff,
        max_tokens: u32,
    ) -> Result<Vec<String>> {
        let mut pieces = Vec::new();
        let mut on_piece = |piece: &str| {
            pieces.push(piece.to_string());
            Ok(())
        };
        let sampling = SamplingParams {
            seed: Some(42),
            ..SamplingParams::default()
        };
        self.continue_from_handoff_with_options(
            handoff,
            max_tokens,
            Some(&mut on_piece),
            None,
            None,
            &sampling,
            None,
        )?;
        Ok(pieces)
    }

    /// Continue generation from an upstream [`PrefillHandoff`], streaming pieces via callback.
    pub fn continue_from_handoff_with_options(
        &self,
        handoff: &PrefillHandoff,
        max_tokens: u32,
        on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
        task_started: Option<Instant>,
        cached: Option<&crate::session_cache::CachedSession>,
        sampling: &SamplingParams,
        mut on_prompt_kv: Option<&mut OnPromptKv<'_>>,
    ) -> Result<GenerationOutput> {
        anyhow::ensure!(
            handoff.hidden_dim == self.n_embd_inp(),
            "handoff hidden_dim {} != model inp {}",
            handoff.hidden_dim,
            self.n_embd_inp()
        );

        let prompt_len = if !handoff.prompt_tokens.is_empty() {
            handoff.prompt_tokens.len()
        } else {
            handoff.seq_len as usize
        };
        let max_tokens = self.clamp_max_tokens_for_prompt(prompt_len, max_tokens)?;

        if let Some(hit) = cached {
            let prompt_tokens: Vec<LlamaToken> = handoff
                .prompt_tokens
                .iter()
                .map(|&id| LlamaToken(id as i32))
                .collect();
            if !prompt_tokens.is_empty() {
                match self.restore_cached_continuation_context(&prompt_tokens, hit, max_tokens) {
                    Ok((mut ctx, n_cur, first_sample_idx)) => {
                        return self.sample_from_context(
                            &mut ctx,
                            n_cur,
                            max_tokens,
                            first_sample_idx,
                            on_piece,
                            task_started,
                            sampling,
                            &prompt_tokens,
                            &mut on_prompt_kv,
                        );
                    }
                    Err(err) if is_job_cancelled(&err) => return Err(err),
                    Err(err) => {
                        tracing::warn!(%err, "downstream session KV cache restore failed; using activation handoff");
                    }
                }
            }
        }

        if !handoff.kv_state.is_empty() && self.uses_kv_handoff() {
            return self.continue_from_kv_state(
                handoff,
                max_tokens,
                on_piece,
                task_started,
                sampling,
                &mut on_prompt_kv,
            );
        }

        if !handoff.prompt_tokens.is_empty() && self.is_full_model() {
            return self.continue_from_prompt_tokens(
                handoff,
                max_tokens,
                on_piece,
                task_started,
                sampling,
                &mut on_prompt_kv,
            );
        }

        self.continue_from_boundary_hiddens(
            handoff,
            max_tokens,
            on_piece,
            task_started,
            sampling,
            &mut on_prompt_kv,
        )
    }

    fn continue_from_kv_state(
        &self,
        handoff: &PrefillHandoff,
        max_tokens: u32,
        on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
        task_started: Option<Instant>,
        sampling: &SamplingParams,
        on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
    ) -> Result<GenerationOutput> {
        if !handoff.prompt_tokens.is_empty() {
            return self.continue_from_prompt_tokens(
                handoff,
                max_tokens,
                on_piece,
                task_started,
                sampling,
                on_prompt_kv,
            );
        }

        let mut ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create session-restore context")?;

        let path = write_session_file(&handoff.kv_state)?;
        let tokens = ctx
            .state_load_file(&path, handoff.seq_len as usize + 8)
            .map_err(|e| anyhow::anyhow!("load session state: {e}"))?;
        let _ = std::fs::remove_file(&path);

        restore_logits_after_session_load(&mut ctx, &tokens)?;

        let n_cur = tokens.len() as i32;
        self.sample_from_context(
            &mut ctx,
            n_cur,
            max_tokens,
            Some(0),
            on_piece,
            task_started,
            sampling,
            &tokens,
            on_prompt_kv,
        )
    }

    fn continue_from_prompt_tokens(
        &self,
        handoff: &PrefillHandoff,
        max_tokens: u32,
        on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
        task_started: Option<Instant>,
        sampling: &SamplingParams,
        on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
    ) -> Result<GenerationOutput> {
        let mut ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create prompt-replay context")?;

        let tokens: Vec<LlamaToken> = handoff
            .prompt_tokens
            .iter()
            .map(|&id| LlamaToken(id as i32))
            .collect();
        prefill_decode_tokens(&mut ctx, &tokens, false, tokens.len() as u32, &mut None)
            .map_err(|e| anyhow::anyhow!("prefill replay: {e}"))?;

        self.sample_from_context(
            &mut ctx,
            tokens.len() as i32,
            max_tokens,
            Some(prefill_last_sample_idx(tokens.len())),
            on_piece,
            task_started,
            sampling,
            &tokens,
            on_prompt_kv,
        )
    }

    fn continue_from_boundary_hiddens(
        &self,
        handoff: &PrefillHandoff,
        max_tokens: u32,
        on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
        task_started: Option<Instant>,
        sampling: &SamplingParams,
        on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
    ) -> Result<GenerationOutput> {
        let n_embd = self.n_embd() as usize;
        let seq_len = handoff.seq_len as usize;
        anyhow::ensure!(seq_len > 0, "empty handoff sequence");
        anyhow::ensure!(
            handoff.hiddens.len() == seq_len * n_embd,
            "handoff hiddens length mismatch"
        );

        let mut ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create continuation context")?;

        // One embedding per position in order (same KV pattern as token prefill). A single
        // multi-token embd batch is not equivalent for causal models in llama.cpp.
        for i in 0..seq_len {
            let row = &handoff.hiddens[i * n_embd..(i + 1) * n_embd];
            let want_logits = i + 1 == seq_len;
            let mut embd = EmbdBatch::new(&self.model, 1, n_embd);
            embd.add(row, i as i32, want_logits)
                .context("add boundary embedding")?;
            let mut batch = into_llama_batch(embd)?;
            ctx.decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("inject boundary embedding at {i}: {e}"))?;
        }

        // Last decode used a batch of size 1 → sample from output index 0 at pos seq_len.
        let tokens: Vec<LlamaToken> = handoff
            .prompt_tokens
            .iter()
            .map(|&id| LlamaToken(id as i32))
            .collect();
        self.sample_from_context(
            &mut ctx,
            seq_len as i32,
            max_tokens,
            Some(0),
            on_piece,
            task_started,
            sampling,
            &tokens,
            on_prompt_kv,
        )
    }

    /// Physical upstream shard (distinct GGUF, not full weights).
    pub fn is_physical_upstream(&self) -> bool {
        self.physical_upstream_shard()
    }

    /// Physical downstream shard (distinct GGUF, not full weights).
    pub fn is_physical_downstream(&self) -> bool {
        !self.is_full_model() && !self.logical_shard_on_full_weights()
    }

    pub fn tokenize_messages(
        &self,
        messages: &[ChatMessage],
        reasoning: &ReasoningOptions,
        tools: &ToolCallParams,
    ) -> Result<Vec<LlamaToken>> {
        Ok(render_chat_prompt(&self.model, messages, reasoning, tools)?.0)
    }

    fn prefill_context_with_tokens(
        &self,
        prompt_tokens: &[LlamaToken],
        prompt_total: u32,
        progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
    ) -> Result<(llama_cpp_2::context::LlamaContext<'_>, Vec<LlamaToken>)> {
        // Logits and KV only. Embeddings mode marks every prefill token as an
        // output ("embeddings required ... overriding") and copies
        // n_outputs * n_embd_out from t_embd. That is required for physical
        // shard handoff, not for single-node generate.
        let mut ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create prefill context")?;

        prefill_decode_tokens(&mut ctx, prompt_tokens, false, prompt_total, progress)?;

        Ok((ctx, prompt_tokens.to_vec()))
    }

    fn prefill_context_with_logits_tokens(
        &self,
        prompt_tokens: &[LlamaToken],
        logits_all_positions: bool,
        prompt_total: u32,
        progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
    ) -> Result<(llama_cpp_2::context::LlamaContext<'_>, Vec<LlamaToken>)> {
        let ctx_params = self.ctx_params.clone().with_embeddings(true);
        let mut ctx = self
            .model
            .new_context(shared_backend()?, ctx_params)
            .context("create prefill context")?;
        prefill_decode_tokens(
            &mut ctx,
            prompt_tokens,
            logits_all_positions,
            prompt_total,
            progress,
        )?;
        Ok((ctx, prompt_tokens.to_vec()))
    }

    fn prefill_context_from_cache(
        &self,
        prompt_tokens: &[LlamaToken],
        cached: &crate::session_cache::CachedSession,
        logits_all_positions: bool,
        prompt_total: u32,
        progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
    ) -> Result<(llama_cpp_2::context::LlamaContext<'_>, Vec<LlamaToken>)> {
        let new_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        anyhow::ensure!(
            new_ids.starts_with(&cached.prompt_tokens),
            "cached token prefix mismatch"
        );
        let ctx_params = self.ctx_params.clone().with_embeddings(true);
        let mut ctx = self
            .model
            .new_context(shared_backend()?, ctx_params)
            .context("create cached prefill context")?;
        let path = write_session_file(&cached.kv_state)?;
        ctx.state_load_file(&path, prompt_tokens.len() + 8)
            .map_err(|e| anyhow::anyhow!("load cached prefill session: {e}"))?;
        let _ = std::fs::remove_file(&path);
        if new_ids.len() > cached.prompt_tokens.len() {
            let suffix = &prompt_tokens[cached.prompt_tokens.len()..];
            prefill_decode_tokens_at(
                &mut ctx,
                suffix,
                cached.prompt_tokens.len(),
                logits_all_positions,
                prompt_total,
                progress,
            )
            .map_err(|e| anyhow::anyhow!("cached suffix prefill: {e}"))?;
        } else if let Some(cb) = progress.as_deref_mut() {
            cb(cached.prompt_tokens.len() as u32, prompt_total)?;
        }
        Ok((ctx, prompt_tokens.to_vec()))
    }

    fn restore_cached_continuation_context(
        &self,
        prompt_tokens: &[LlamaToken],
        cached: &crate::session_cache::CachedSession,
        max_tokens: u32,
    ) -> Result<(llama_cpp_2::context::LlamaContext<'_>, i32, Option<i32>)> {
        let _ = self.clamp_max_tokens_for_prompt(prompt_tokens.len(), max_tokens)?;
        let new_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        anyhow::ensure!(
            new_ids.starts_with(&cached.prompt_tokens),
            "cached token prefix mismatch"
        );
        anyhow::ensure!(
            prompt_tokens.len() >= cached.prompt_tokens.len(),
            "cached prompt shorter than current prompt"
        );

        let mut ctx = self
            .model
            .new_context(shared_backend()?, self.ctx_params.clone())
            .context("create cached continuation context")?;
        let path = write_session_file(&cached.kv_state)?;
        ctx.state_load_file(&path, prompt_tokens.len() + max_tokens as usize + 8)
            .map_err(|e| anyhow::anyhow!("load cached continuation session: {e}"))?;
        let _ = std::fs::remove_file(&path);

        let suffix_start = cached.prompt_tokens.len();
        let (n_cur, first_sample_idx) = if suffix_start < prompt_tokens.len() {
            let suffix = &prompt_tokens[suffix_start..];
            prefill_decode_tokens_at(
                &mut ctx,
                suffix,
                suffix_start,
                false,
                prompt_tokens.len() as u32,
                &mut None,
            )
            .map_err(|e| anyhow::anyhow!("cached continuation suffix prefill: {e}"))?;
            (
                prompt_tokens.len() as i32,
                Some(prefill_last_sample_idx(suffix.len())),
            )
        } else {
            restore_logits_after_session_load(&mut ctx, prompt_tokens)?;
            (prompt_tokens.len() as i32, Some(0))
        };
        Ok((ctx, n_cur, first_sample_idx))
    }

    /// Causal boundary states for a physical upstream shard (one fresh prefill per prefix).
    fn export_physical_boundary_hiddens(&self, prompt_tokens: &[LlamaToken]) -> Result<Vec<f32>> {
        let n_embd = self.n_embd() as usize;
        let n_out = self.n_embd_out() as usize;
        let legacy_norm_invert =
            gguf_has_output_norm(&self.model_path)? && self.physical_upstream_shard();
        let (norm_weight, norm_eps) = if legacy_norm_invert {
            read_output_norm_weights(&self.model_path, n_embd)?
        } else {
            (Vec::new(), 0.0)
        };
        let mut hiddens = Vec::with_capacity(prompt_tokens.len() * n_out);

        for end in 0..prompt_tokens.len() {
            let prefix = &prompt_tokens[0..=end];
            let mut row = self.forward_upstream_boundary_row(prefix)?;
            if legacy_norm_invert {
                inverse_rms_norm_row(&mut row, &norm_weight, norm_eps);
            }
            hiddens.extend_from_slice(&row);
        }

        Ok(hiddens)
    }

    /// Run stage-0 prefill for `tokens` and return the post-`output_norm` embedding at the last index.
    fn forward_upstream_boundary_row(&self, tokens: &[LlamaToken]) -> Result<Vec<f32>> {
        let ctx_params = self.ctx_params.clone().with_embeddings(true);
        let mut ctx = self
            .model
            .new_context(shared_backend()?, ctx_params)
            .context("create upstream boundary context")?;

        let mut batch = LlamaBatch::new(tokens.len().max(1), 1);
        let last = tokens.len().saturating_sub(1);
        for (i, token) in tokens.iter().enumerate() {
            // Embeddings mode requires every token marked as output; llama.cpp would
            // override anyway ("embeddings required but some input tokens were not marked
            // as outputs"). We only read `embeddings_ith(last)` for this prefix.
            batch
                .add(*token, i as i32, &[0], true)
                .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("upstream boundary decode: {e}"))?;

        let last = last as i32;
        let emb = ctx
            .embeddings_ith(last)
            .map_err(|e| anyhow::anyhow!("embeddings_ith({last}): {e}"))?;
        Ok(emb.to_vec())
    }

    fn sample_from_context(
        &self,
        ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
        mut n_cur: i32,
        max_tokens: u32,
        first_sample_idx: Option<i32>,
        mut on_piece: Option<&mut dyn FnMut(&str) -> Result<()>>,
        task_started: Option<Instant>,
        sampling: &SamplingParams,
        prompt_tokens: &[LlamaToken],
        on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
    ) -> Result<GenerationOutput> {
        emit_prompt_kv(ctx, prompt_tokens, on_prompt_kv)?;
        let mut sampler = build_sampler(&self.model, sampling);
        let mut decoder = UTF_8.new_decoder();
        let timing_started = task_started.unwrap_or_else(Instant::now);
        let mut first_token_ms = None;
        let mut emitted_chunks = 0u32;
        let mut tokens_sampled = 0u32;
        let limit = max_tokens.max(1);
        let mut batch = LlamaBatch::new(512, 1);
        // llama.cpp sampling `idx` refers to the *idx-th output of the last evaluation*.
        // After chunked prefill that is the last token of the final chunk, not the global
        // sequence index; then decode proceeds with batch size 1 where idx must be 0.
        let mut sample_idx =
            first_sample_idx.unwrap_or_else(|| prefill_last_sample_idx(n_cur.max(0) as usize));
        let n_ctx = self.n_ctx as i32;

        for _ in 0..limit {
            if n_cur >= n_ctx {
                break;
            }
            let token = sampler.sample(ctx, sample_idx);
            if self.model.is_eog_token(token) {
                break;
            }
            sampler.accept(token);
            tokens_sampled = tokens_sampled.saturating_add(1);
            let piece = self
                .model
                .token_to_piece(token, &mut decoder, true, None)
                .map_err(|e| anyhow::anyhow!("token to piece: {e}"))?;
            if !piece.is_empty() && first_token_ms.is_none() {
                first_token_ms = Some(timing_started.elapsed().as_millis() as u64);
            }
            if let Some(cb) = on_piece.as_mut() {
                cb(&piece)?;
            }
            if !piece.is_empty() {
                emitted_chunks += 1;
            }

            batch.clear();
            batch
                .add(token, n_cur, &[0], true)
                .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
            n_cur += 1;
            ctx.decode(&mut batch)
                .map_err(|e| anyhow::anyhow!("decode: {e}"))?;
            sample_idx = 0;
        }

        Ok(GenerationOutput {
            emitted_chunks,
            tokens_sampled,
            prompt_tokens: prompt_tokens.len() as u32,
            first_token_ms,
            parsed: None,
        })
    }
}

/// True when the loaded file has more layers than the manifest shard span (full GGUF, logical split).
pub fn logical_shard_on_full_weights(
    file_layer_count: u32,
    layer_start: u32,
    layer_end: u32,
) -> bool {
    if layer_end == u32::MAX && layer_start == 0 {
        return false;
    }
    if file_layer_count == 0 {
        return false;
    }
    let assigned = layer_end.saturating_sub(layer_start).saturating_add(1);
    file_layer_count > assigned
}

pub(crate) fn fixed_sampler(model: &LlamaModel) -> LlamaSampler {
    crate::sampling::build_sampler(
        model,
        &SamplingParams {
            seed: Some(42),
            ..SamplingParams::default()
        },
    )
}

/// `embeddings_ith` on an upstream physical shard is taken after that shard's
/// `output_norm` (llama.cpp always runs it). Invert so stage-1 receives pre-norm states.
pub(crate) fn inverse_rms_norm_row(post_norm: &mut [f32], weight: &[f32], eps: f32) {
    let n = post_norm.len();
    debug_assert_eq!(n, weight.len());
    let mut mean_y2_over_w2 = 0.0f64;
    for i in 0..n {
        let t = f64::from(post_norm[i]) / f64::from(weight[i]);
        mean_y2_over_w2 += t * t;
    }
    mean_y2_over_w2 /= n as f64;
    let eps64 = f64::from(eps);
    let rms2 = if (mean_y2_over_w2 - 1.0).abs() < 1e-12 {
        eps64
    } else {
        eps64 / (1.0 - mean_y2_over_w2)
    };
    let rms = rms2.max(0.0).sqrt() as f32;
    for i in 0..n {
        post_norm[i] = post_norm[i] * rms / weight[i];
    }
}

fn collect_position_hiddens(
    ctx: &llama_cpp_2::context::LlamaContext<'_>,
    n_embd: usize,
    seq_len: usize,
) -> Result<Vec<f32>> {
    let mut hiddens = Vec::with_capacity(seq_len * n_embd);
    for i in 0..seq_len as i32 {
        let emb = ctx
            .embeddings_ith(i)
            .map_err(|e| anyhow::anyhow!("embeddings_ith({i}): {e}"))?;
        hiddens.extend_from_slice(emb);
    }
    Ok(hiddens)
}

#[cfg(test)]
mod tests {
    use super::inverse_rms_norm_row;
    use super::logical_shard_on_full_weights;

    #[test]
    fn logical_shard_detects_full_gguf_with_layer_range() {
        assert!(logical_shard_on_full_weights(24, 0, 11));
        assert!(logical_shard_on_full_weights(24, 12, 23));
        assert!(!logical_shard_on_full_weights(24, 0, u32::MAX));
        assert!(!logical_shard_on_full_weights(12, 0, 11));
    }

    #[test]
    fn inverse_rms_norm_roundtrip() {
        let weight: Vec<f32> = (0..8).map(|i| 1.0 + i as f32 * 0.01).collect();
        let mut x: Vec<f32> = (0..8).map(|i| (i as f32 - 3.5) * 0.25).collect();
        let expected = x.clone();
        forward_rms_norm_row(&mut x, &weight, 1e-6);
        inverse_rms_norm_row(&mut x, &weight, 1e-6);
        for (a, b) in x.iter().zip(expected.iter()) {
            assert!(
                (a - b).abs() < 1e-2,
                "roundtrip drift too large: {a} vs {b}"
            );
        }
    }

    fn forward_rms_norm_row(x: &mut [f32], weight: &[f32], eps: f32) {
        let n = x.len();
        let mut ss = 0.0f64;
        for &xi in x.iter() {
            ss += f64::from(xi) * f64::from(xi);
        }
        let rms = ((ss / n as f64) + f64::from(eps)).sqrt() as f32;
        for i in 0..n {
            x[i] = (x[i] / rms) * weight[i];
        }
    }
}

pub(crate) fn emit_prompt_kv(
    ctx: &llama_cpp_2::context::LlamaContext<'_>,
    prompt_tokens: &[LlamaToken],
    on_prompt_kv: &mut Option<&mut OnPromptKv<'_>>,
) -> Result<()> {
    if let Some(cb) = on_prompt_kv.as_mut() {
        cb(ctx, prompt_tokens)?;
    }
    Ok(())
}

pub(crate) fn export_session_state(
    ctx: &llama_cpp_2::context::LlamaContext<'_>,
    prompt_tokens: &[LlamaToken],
) -> Result<Vec<u8>> {
    let path = std::env::temp_dir().join(format!(
        "aqd-session-{}-{}.bin",
        std::process::id(),
        prompt_tokens.len()
    ));
    ctx.state_save_file(&path, prompt_tokens)
        .map_err(|e| anyhow::anyhow!("save session: {e}"))?;
    let bytes =
        std::fs::read(&path).with_context(|| format!("read session file {}", path.display()))?;
    let _ = std::fs::remove_file(&path);
    Ok(bytes)
}

pub(crate) fn write_session_file(bytes: &[u8]) -> Result<PathBuf> {
    let path = std::env::temp_dir().join(format!(
        "aqd-session-restore-{}-{}.bin",
        std::process::id(),
        bytes.len()
    ));
    std::fs::write(&path, bytes)
        .with_context(|| format!("write session file {}", path.display()))?;
    Ok(path)
}

/// Decode a throwaway batch so the first served request is not the first graph
/// execution on this model.
///
/// The throwaway context is only as long as this batch. Real requests keep the
/// context size already stored on the engine. No logits are requested, which
/// keeps this valid on stage-0 shards that have no output tensor, and the
/// context is dropped here so there is no KV state to clear.
fn warmup_model(model: &LlamaModel, ctx_params: &LlamaContextParams) -> Result<()> {
    let tokens = [model.token_bos(), model.token_eos()];
    let n_ctx = NonZeroU32::new(u32::try_from(tokens.len()).expect("warmup batch"))
        .expect("warmup batch");
    let ctx_params = ctx_params.clone().with_n_ctx(Some(n_ctx));
    info!(n_ctx = n_ctx.get(), "warmup context");
    let mut ctx = model
        .new_context(shared_backend()?, ctx_params)
        .map_err(|e| anyhow::anyhow!("warmup context: {e}"))?;
    let mut batch = LlamaBatch::new(tokens.len(), 1);
    for (pos, token) in tokens.iter().enumerate() {
        batch
            .add(*token, pos as i32, &[0], false)
            .map_err(|e| anyhow::anyhow!("warmup batch add: {e}"))?;
    }
    ctx.decode(&mut batch)
        .map_err(|e| anyhow::anyhow!("warmup decode: {e}"))
}

/// Max tokens per llama.cpp decode batch during prompt prefill.
const PREFILL_BATCH_SIZE: usize = 512;

/// Logits index within the last prefill decode batch for `LlamaSampler::sample(ctx, idx)`.
pub(crate) fn prefill_last_sample_idx(prefill_len: usize) -> i32 {
    if prefill_len == 0 {
        0
    } else {
        ((prefill_len - 1) % PREFILL_BATCH_SIZE) as i32
    }
}

/// Run causal prefill, chunking when `prompt_tokens` exceeds [`PREFILL_BATCH_SIZE`].
fn prefill_decode_tokens(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    prompt_tokens: &[LlamaToken],
    logits_all_positions: bool,
    prompt_total: u32,
    progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
) -> Result<()> {
    prefill_decode_tokens_at(
        ctx,
        prompt_tokens,
        0,
        logits_all_positions,
        prompt_total,
        progress,
    )
}

/// Like [`prefill_decode_tokens`] but token positions start at `position_offset`.
pub(crate) fn prefill_decode_tokens_at(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    prompt_tokens: &[LlamaToken],
    position_offset: usize,
    logits_all_positions: bool,
    prompt_total: u32,
    progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
) -> Result<()> {
    if prompt_tokens.is_empty() {
        return Ok(());
    }

    let last_pos = position_offset + prompt_tokens.len() - 1;
    let mut batch = LlamaBatch::new(PREFILL_BATCH_SIZE, 1);

    for chunk_start in (0..prompt_tokens.len()).step_by(PREFILL_BATCH_SIZE) {
        batch.clear();
        let chunk_end = (chunk_start + PREFILL_BATCH_SIZE).min(prompt_tokens.len());
        for (i, token) in prompt_tokens[chunk_start..chunk_end].iter().enumerate() {
            let pos = position_offset + chunk_start + i;
            let logits = logits_all_positions || pos == last_pos;
            batch
                .add(*token, pos as i32, &[0], logits)
                .map_err(|e| anyhow::anyhow!("batch add: {e}"))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| anyhow::anyhow!("prefill decode: {e}"))?;
        if let Some(cb) = progress.as_deref_mut() {
            cb((position_offset + chunk_end) as u32, prompt_total)?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod prefill_tests {
    use super::*;

    #[test]
    fn last_sample_idx_within_final_chunk() {
        assert_eq!(prefill_last_sample_idx(512), 511);
        assert_eq!(prefill_last_sample_idx(513), 0);
        assert_eq!(prefill_last_sample_idx(613), 100);
        assert_eq!(prefill_last_sample_idx(653), 140);
    }

    #[test]
    fn cancel_is_not_a_cache_miss() {
        let err = anyhow::anyhow!("job cancelled");
        assert!(is_job_cancelled(&err));
        let wrapped = anyhow::anyhow!("cache suffix prefill: {err}");
        assert!(is_job_cancelled(&wrapped));
        assert!(!is_job_cancelled(&anyhow::anyhow!(
            "load cached session: boom"
        )));
    }
}

/// Drop KV cells at `from_pos` and beyond so a later decode/inject can occupy those slots.
///
/// llama.cpp session files store the live KV, including decode tokens if the snapshot was
/// taken after sampling. Re-decoding an already-filled position yields `n_tokens == 0`.
pub(crate) fn trim_kv_from(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    from_pos: usize,
) -> Result<()> {
    trim_ctx_before(ctx, i32::try_from(from_pos).context("kv trim pos")?)
}

/// Ensure sequence 0 KV ends strictly before `pos` (`kv_cache_seq_pos_max` < `pos`).
///
/// Hybrid / M-RoPE models often reject range `seq_rm`; pop one slot at a time from the tail.
pub(crate) fn trim_ctx_before(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    pos: i32,
) -> Result<()> {
    if pos < 0 {
        return Ok(());
    }
    loop {
        let max = ctx.kv_cache_seq_pos_max(0);
        if max < pos {
            return Ok(());
        }
        let max_u = u32::try_from(max).context("kv max pos")?;
        let removed = ctx
            .clear_kv_cache_seq(Some(0), Some(max_u), Some(max_u + 1))
            .map_err(|e| anyhow::anyhow!("pop kv tail at {max}: {e}"))?;
        if removed {
            continue;
        }
        let p0 = u32::try_from(pos).context("kv trim pos")?;
        let _ = ctx
            .clear_kv_cache_seq(Some(0), Some(p0), None)
            .map_err(|e| anyhow::anyhow!("seq_rm from {pos}: {e}"))?;
        if ctx.kv_cache_seq_pos_max(0) >= pos {
            anyhow::bail!(
                "cannot trim KV below position {pos} (max={})",
                ctx.kv_cache_seq_pos_max(0)
            );
        }
        return Ok(());
    }
}

/// Pop and re-decode one KV slot so logits are valid for sampling at `pos`.
pub(crate) fn restore_logits_at_pos(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    token: LlamaToken,
    pos: i32,
) -> Result<()> {
    if ctx.kv_cache_seq_pos_max(0) >= pos {
        ctx.clear_kv_cache_seq(Some(0), Some(pos as u32), Some(pos as u32 + 1))
            .map_err(|e| anyhow::anyhow!("pop kv slot at {pos}: {e}"))?;
    }
    let mut batch = LlamaBatch::new(1, 1);
    batch
        .add(token, pos, &[0], true)
        .map_err(|e| anyhow::anyhow!("batch add at {pos}: {e}"))?;
    ctx.decode(&mut batch)
        .map_err(|e| anyhow::anyhow!("restore logits at {pos}: {e}"))?;
    Ok(())
}

/// After `state_load_file`, KV ends at the last saved token. Pop that slot and re-decode
/// once so logits are valid for sampling (re-decoding in-place would yield `n_tokens == 0`).
fn restore_logits_after_session_load(
    ctx: &mut llama_cpp_2::context::LlamaContext<'_>,
    tokens: &[LlamaToken],
) -> Result<()> {
    let Some(&last) = tokens.last() else {
        anyhow::bail!("session has no tokens");
    };
    let last_pos = tokens.len().saturating_sub(1) as i32;
    restore_logits_at_pos(ctx, last, last_pos)
}
