//! llama.cpp GGUF inference for aqd workers.

mod activation;
mod backend;
mod batch;
mod context;
mod embd_batch;
mod engine;
mod gguf_metadata;
mod gguf_tensor;
mod handoff;
mod kernel_settings;
mod kv_cache;
mod mtp;
mod physical_job;
mod probe;
mod reasoning;
mod sampling;
mod session_cache;
mod speculative;
mod stage_batch;
mod stage_stub;
mod stage_graph;
mod upstream_job;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use aqd_model_package::{MtpConfig, SpeculativeDraftConfig};
use aqd_proto::{
    ActivationFrame, OutputChunk, PlanKind, ReasoningOptions, SamplingParams, StreamDelta,
    ToolCallParams, WireDtype, WorkerTask,
};
use engine::EngineConfig;
use uuid::Uuid;

pub use activation::validate_frame;
pub use context::{clamp_max_tokens, resolve_max_tokens_from_estimate};
pub use engine::{EngineConfig as LlamaEngineConfig, LlamaEngine};
pub use gguf_metadata::{
    architecture_from_gguf, canonical_model_id_from_gguf, family_from_gguf_or_hf_repo,
};
pub use gguf_tensor::gguf_has_output_norm;
pub use handoff::{
    HandoffWireDtype, PrefillHandoff, FLAG_DECODE_BOUNDARY, FLAG_HAS_KV, FLAG_PREFILL_CHUNK,
    FLAG_PREFILL_FINAL, FLAG_PREFILL_KEEPALIVE, FLAG_UPSTREAM_DECODE_REQUEST,
};
pub use kernel_settings::{apply_kernel_settings, METAL_KERNEL_SETTINGS};
pub use kv_cache::{apply_kv8, apply_kv_cache};
pub use physical_job::{
    build_decode_channel_frame, build_decode_request_frame, build_decode_rows_frame,
    build_prefill_keepalive_frame,
    chunk_prompt_tokens, export_upstream_prefill, export_upstream_prefill_streaming,
    export_upstream_session_state, handoff_to_frame,
    PhysicalDownstreamJob,
};
pub use probe::probe_gguf;
pub use reasoning::{render_chat_prompt, ParsedGeneration};
pub use session_cache::{CachedSession, SessionCache};
pub use stage_batch::{split_batch_slots_from_env, SeqHandle, StageBatcher, StageRole};
pub use speculative::{draft_n_ctx_from_config, n_draft_from_config, DraftModel};
pub use stage_graph::{default_ctx_params, run_physical_split, tokenize_chat};
pub use upstream_job::UpstreamJobHandle;

/// Persist prompt KV from the live context. No-ops without a session scope
/// so requests without `session_id`/`cache_key` skip `state_save` entirely.
fn store_live_session_kv(
    cache: &SessionCache,
    model_id: &str,
    task: &WorkerTask,
    ctx: &llama_cpp_2::context::LlamaContext<'_>,
    prompt_tokens: &[llama_cpp_2::token::LlamaToken],
) {
    if SessionCache::task_cache_scope(task).is_none() {
        return;
    }
    match crate::engine::export_session_state(ctx, prompt_tokens) {
        Ok(kv_state) => {
            cache.store_stage(model_id, task, task.stage_index, prompt_tokens, kv_state)
        }
        Err(err) => {
            tracing::warn!(%err, "session cache export failed; continuing without store")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct GenerationOutput {
    pub emitted_chunks: u32,
    /// Accepted decode token IDs from this model's sampler (excludes EOG).
    pub tokens_sampled: u32,
    /// Prompt token IDs from this model's tokenizer, when known.
    pub prompt_tokens: u32,
    /// Elapsed ms from `task_started` to the first emitted output piece (prefill + first decode).
    pub first_token_ms: Option<u64>,
    /// Structured assistant output when OAI response parsing is enabled.
    pub parsed: Option<aqd_proto::ParsedAssistantMessage>,
}

impl GenerationOutput {
    pub fn completion_tokens(&self) -> u32 {
        if self.tokens_sampled > 0 {
            self.tokens_sampled
        } else {
            self.emitted_chunks
        }
    }
}

/// Full collected output for sync APIs and golden tests.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CollectedGeneration {
    pub stats: GenerationOutput,
    pub chunks: Vec<OutputChunk>,
}

impl CollectedGeneration {
    pub fn content_text(&self) -> String {
        self.chunks
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Content(s) => Some(s.as_str()),
                OutputChunk::Reasoning(_) => None,
            })
            .collect()
    }

    pub fn reasoning_text(&self) -> String {
        self.chunks
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Reasoning(s) => Some(s.as_str()),
                OutputChunk::Content(_) => None,
            })
            .collect()
    }

    pub fn content_pieces(&self) -> Vec<String> {
        self.chunks
            .iter()
            .filter_map(|c| match c {
                OutputChunk::Content(s) => Some(s.clone()),
                OutputChunk::Reasoning(_) => None,
            })
            .collect()
    }
}

pub struct RuntimeConfig {
    pub model_path: Option<String>,
    pub model_id: Option<String>,
    pub n_ctx: u32,
    pub n_gpu_layers: u32,
    pub n_threads: Option<i32>,
    pub layer_start: u32,
    pub layer_end: u32,
    pub expert_start: Option<u32>,
    pub expert_end: Option<u32>,
    pub draft_model_path: Option<String>,
    pub speculative_n_draft: Option<u32>,
    pub draft_n_ctx: Option<u32>,
    pub draft_gpu_layers: Option<u32>,
    /// KV cache element dtype for K and V (default: Q8_0).
    pub kv_cache_dtype: aqd_model_package::KvCacheDtype,
    /// Native MTP draft window (`None` disables).
    pub mtp_n_max: Option<u32>,
}

pub struct StageRuntime {
    engine: Option<Arc<LlamaEngine>>,
    draft: Option<Arc<DraftModel>>,
    speculative_n_draft: u32,
    layer_start: u32,
    layer_end: u32,
    expert_start: Option<u32>,
    expert_end: Option<u32>,
    /// Held for the whole generation, including the KV free after `done`.
    inference: Arc<std::sync::Mutex<()>>,
    /// Batched native-MTP scheduler (default on for single-node MTP workers; AQD_LLAMA_BATCH=1 turns it off).
    batcher: Option<Arc<batch::MtpBatcher>>,
    /// Batched split-stage schedulers, started on first use (upstream, downstream).
    split_batchers: Arc<[std::sync::OnceLock<Option<Arc<StageBatcher>>>; 2]>,
}

impl Clone for StageRuntime {
    fn clone(&self) -> Self {
        Self {
            engine: self.engine.clone(),
            draft: self.draft.clone(),
            speculative_n_draft: self.speculative_n_draft,
            layer_start: self.layer_start,
            layer_end: self.layer_end,
            expert_start: self.expert_start,
            expert_end: self.expert_end,
            inference: Arc::clone(&self.inference),
            batcher: self.batcher.clone(),
            split_batchers: Arc::clone(&self.split_batchers),
        }
    }
}

impl StageRuntime {
    /// Llama engine slot used when another runtime (MLX) owns inference.
    pub fn without_gguf(config: &RuntimeConfig) -> Self {
        Self {
            engine: None,
            draft: None,
            speculative_n_draft: config.speculative_n_draft.unwrap_or(4),
            layer_start: config.layer_start,
            layer_end: config.layer_end,
            expert_start: config.expert_start,
            expert_end: config.expert_end,
            inference: Arc::new(std::sync::Mutex::new(())),
            batcher: None,
            split_batchers: Arc::new([std::sync::OnceLock::new(), std::sync::OnceLock::new()]),
        }
    }

    pub fn new(config: RuntimeConfig) -> Result<Self> {
        let Some(path) = config
            .model_path
            .as_deref()
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
        else {
            tracing::warn!("no GGUF model path; worker will reject inference tasks");
            return Ok(Self::without_gguf(&config));
        };

        let path = PathBuf::from(&path);
        let model_id = config
            .model_id
            .or_else(|| {
                canonical_model_id_from_gguf(&path).ok().or_else(|| {
                    path.file_stem()
                        .and_then(|s| s.to_str())
                        .map(str::to_string)
                })
            })
            .unwrap_or_else(|| "model".into());

        let engine = LlamaEngine::load(EngineConfig {
            model_path: path.clone(),
            model_id,
            n_ctx: config.n_ctx,
            n_gpu_layers: config.n_gpu_layers,
            n_threads: config.n_threads,
            layer_start: config.layer_start,
            layer_end: config.layer_end,
            kv_cache_dtype: config.kv_cache_dtype,
            mtp_n_max: config.mtp_n_max,
        })?;

        let prefer_mtp =
            config.mtp_n_max.is_some() && config.layer_start == 0 && config.layer_end == u32::MAX;

        let draft = if prefer_mtp {
            tracing::info!(n_max = ?config.mtp_n_max, "native MTP enabled; skipping draft GGUF");
            None
        } else if let Some(draft_path) = config.draft_model_path.filter(|p| !p.is_empty()) {
            let draft_n_ctx = draft_n_ctx_from_config(
                config.n_ctx,
                Some(&SpeculativeDraftConfig {
                    draft_model_path: String::new(),
                    n_draft: config.speculative_n_draft,
                    draft_n_ctx: config.draft_n_ctx,
                    draft_gpu_layers: config.draft_gpu_layers,
                }),
            );
            let draft_gpu_layers = config.draft_gpu_layers.unwrap_or(config.n_gpu_layers);
            let loaded = DraftModel::load(
                Path::new(&draft_path),
                draft_n_ctx,
                draft_gpu_layers,
                config.n_threads,
                config.kv_cache_dtype,
            )?;
            if speculative::validate_draft_vocab(engine.model(), &loaded).is_err() {
                None
            } else {
                Some(Arc::new(loaded))
            }
        } else {
            None
        };
        if draft.is_some() {
            tracing::info!("loaded speculative draft model");
        }

        if config.layer_end != u32::MAX {
            tracing::info!(
                path = %path.display(),
                layer_start = config.layer_start,
                layer_end = config.layer_end,
                "loaded stage shard"
            );
        }

        let engine = Arc::new(engine);
        // Batching needs a full single-node model; with native MTP it drafts too. A separate draft GGUF keeps the
        // single-request path (its speculative decoding isn't batched).
        let mtp = engine.mtp_window();
        let batcher = match batch::batch_slots_from_env() {
            Some(n_slots) if engine.is_full_model() && (mtp.is_some() || draft.is_none()) => {
                match batch::MtpBatcher::spawn(Arc::clone(&engine), n_slots, mtp.map(|n| n as i32)) {
                    Ok(b) => Some(Arc::new(b)),
                    Err(err) => {
                        tracing::warn!(%err, "batched scheduler failed to start; one generation at a time");
                        None
                    }
                }
            }
            Some(_) => {
                tracing::info!("batched decode off: split stage or separate draft model; one generation at a time");
                None
            }
            None => None,
        };

        Ok(Self {
            engine: Some(engine),
            draft,
            speculative_n_draft: config.speculative_n_draft.unwrap_or(4).max(1).min(16),
            layer_start: config.layer_start,
            layer_end: config.layer_end,
            expert_start: config.expert_start,
            expert_end: config.expert_end,
            inference: Arc::new(std::sync::Mutex::new(())),
            batcher,
            split_batchers: Arc::new([std::sync::OnceLock::new(), std::sync::OnceLock::new()]),
        })
    }

    /// The batched scheduler for this physical split stage (started on first use), or None when batching is off
    /// (`split_batch_slots` < 2), the model is not a physical shard, or the scheduler failed to start.
    pub fn split_batcher(&self, role: StageRole) -> Option<Arc<StageBatcher>> {
        let i = usize::from(role == StageRole::Downstream);
        self.split_batchers[i]
            .get_or_init(|| {
                let engine = self.engine.as_ref()?;
                if !(engine.is_physical_upstream() || engine.is_physical_downstream()) {
                    return None;
                }
                let slots = split_batch_slots_from_env()?;
                match StageBatcher::spawn(Arc::clone(engine), role, slots) {
                    Ok(b) => Some(b),
                    Err(err) => {
                        tracing::warn!(%err, ?role, "split batch scheduler failed to start; one context per job");
                        None
                    }
                }
            })
            .clone()
    }

    pub fn with_speculative_from_manifest(
        mut config: RuntimeConfig,
        spec: Option<&SpeculativeDraftConfig>,
        mtp: Option<&MtpConfig>,
    ) -> Result<Self> {
        if let Some(n_max) = mtp
            .filter(|m| m.enabled)
            .map(|m| m.n_max.unwrap_or(2).clamp(1, 8))
        {
            let skip_qwen4exp = config
                .model_path
                .as_deref()
                .and_then(|p| crate::gguf_metadata::architecture_from_gguf(Path::new(p)).ok())
                .as_deref()
                == Some("qwen4exp");
            if skip_qwen4exp {
                tracing::info!("skipping native MTP; qwen4exp has no MTP graph");
            } else {
                config.mtp_n_max = Some(n_max);
            }
        }
        let skip_draft =
            config.mtp_n_max.is_some() && config.layer_start == 0 && config.layer_end == u32::MAX;
        if !skip_draft {
            if let Some(s) = spec.filter(|s| !s.draft_model_path.is_empty()) {
                let target = config
                    .model_path
                    .as_ref()
                    .map(PathBuf::from)
                    .filter(|p| !p.as_os_str().is_empty());
                config.draft_model_path = Some(
                    target
                        .map(|t| {
                            aqd_model_package::resolve_speculative_draft_path(
                                &t,
                                &s.draft_model_path,
                            )
                            .to_string_lossy()
                            .into_owned()
                        })
                        .unwrap_or_else(|| s.draft_model_path.clone()),
                );
                config.speculative_n_draft = s.n_draft;
                config.draft_n_ctx = s.draft_n_ctx;
                config.draft_gpu_layers = s.draft_gpu_layers;
            }
        }
        Self::new(config)
    }

    pub fn model_id(&self) -> Option<&str> {
        self.engine.as_ref().map(|e| e.model_id.as_str())
    }

    pub fn model_path(&self) -> &Path {
        self.engine
            .as_ref()
            .map(|e| e.model_path.as_path())
            .unwrap_or(Path::new(""))
    }

    pub fn model_bytes(&self) -> u64 {
        self.engine.as_ref().map(|e| e.model_bytes).unwrap_or(0)
    }

    pub fn hidden_dim(&self) -> u32 {
        self.engine.as_ref().map(|e| e.n_embd()).unwrap_or(0)
    }

    pub fn expert_start(&self) -> Option<u32> {
        self.expert_start
    }

    pub fn expert_end(&self) -> Option<u32> {
        self.expert_end
    }

    pub fn engine(&self) -> Option<&LlamaEngine> {
        self.engine.as_deref()
    }

    pub fn shared_engine(&self) -> Option<Arc<LlamaEngine>> {
        self.engine.clone()
    }

    pub fn run_task_streaming(
        &self,
        task: &WorkerTask,
        on_delta: &mut dyn FnMut(StreamDelta) -> Result<()>,
        session_cache: Option<&SessionCache>,
    ) -> Result<GenerationOutput> {
        self.run_task_with_options(task, Some(on_delta), session_cache, None, None, None)
    }

    pub fn run_task_with_options(
        &self,
        task: &WorkerTask,
        on_delta: Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
        session_cache: Option<&SessionCache>,
        task_started: Option<std::time::Instant>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        before_context_free: Option<&mut crate::engine::BeforeContextFree<'_>>,
    ) -> Result<GenerationOutput> {
        // Batched MTP: cold, session-less requests share the scheduler's forward passes (no inference lock).
        if let (Some(batcher), Some(engine)) = (self.batcher.as_deref(), self.engine.as_deref()) {
            if task.envelope.model_id == engine.model_id && SessionCache::task_cache_scope(task).is_none() {
                let reasoning = ReasoningOptions::from_task(task);
                let tools = ToolCallParams::from_task(task);
                let sampling = SamplingParams::from_task(task);
                return engine.generate_batched(
                    batcher,
                    &task.messages,
                    task.envelope.max_tokens,
                    &reasoning,
                    &tools,
                    &sampling,
                    on_delta,
                    task_started,
                    on_prefill_progress,
                    before_context_free,
                );
            }
        }
        let _inference = self.inference.lock().unwrap_or_else(|err| err.into_inner());
        let engine = self
            .engine
            .as_ref()
            .context("no model loaded on this worker")?;

        if task.envelope.model_id != engine.model_id {
            anyhow::bail!(
                "worker model {:?} does not match job model {:?}",
                engine.model_id,
                task.envelope.model_id
            );
        }

        let reasoning = ReasoningOptions::from_task(task);
        let tools = ToolCallParams::from_task(task);
        let sampling = SamplingParams::from_task(task);
        let prompt_tokens = engine.tokenize_messages(&task.messages, &reasoning, &tools)?;
        let token_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        let cached = session_cache.and_then(|cache| {
            cache.lookup_stage(&engine.model_id, task, task.stage_index, &token_ids)
        });

        let draft_ref = self.draft.as_deref();
        // Snapshot KV from the live context at the prefill/decode boundary.
        // A post-decode cold re-prefill hangs after the last token and is
        // counted in decode TPS; generated slots also break turn-2+ restore.
        let model_id = engine.model_id.clone();
        let mut store_kv = |ctx: &llama_cpp_2::context::LlamaContext<'_>,
                            tokens: &[llama_cpp_2::token::LlamaToken]| {
            if let Some(cache) = session_cache {
                store_live_session_kv(cache, &model_id, task, ctx, tokens);
            }
            Ok(())
        };
        engine.generate_pieces_with_options(
            &task.messages,
            task.envelope.max_tokens,
            &reasoning,
            &tools,
            &sampling,
            cached.as_ref(),
            draft_ref,
            self.speculative_n_draft,
            on_delta,
            None,
            task_started,
            on_prefill_progress,
            Some(&mut store_kv),
            before_context_free,
        )
    }

    pub fn export_stage_activation(
        &self,
        task: &WorkerTask,
        job_id: Uuid,
        to_stage: u32,
        session_cache: Option<&SessionCache>,
    ) -> Result<ActivationFrame> {
        let engine = self
            .engine
            .as_ref()
            .context("no model loaded on this worker")?;

        let reasoning = ReasoningOptions::from_task(task);
        let tools = ToolCallParams::from_task(task);
        let prompt_tokens = engine.tokenize_messages(&task.messages, &reasoning, &tools)?;
        let token_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        let cached = session_cache.and_then(|cache| {
            cache.lookup_stage(&engine.model_id, task, task.stage_index, &token_ids)
        });

        let handoff =
            engine.export_prefill_handoff(&task.messages, &reasoning, &tools, cached.as_ref())?;
        // Reuse the live prefill KV already in the handoff. A second
        // export_session_for_messages would cold-re-prefill the full prompt.
        if let Some(cache) = session_cache {
            if SessionCache::task_cache_scope(task).is_some() && !handoff.kv_state.is_empty() {
                cache.store_stage(
                    &engine.model_id,
                    task,
                    task.stage_index,
                    &prompt_tokens,
                    handoff.kv_state.clone(),
                );
            }
        }
        let payload = handoff.encode();

        Ok(ActivationFrame {
            job_id,
            from_stage: task.stage_index,
            to_stage,
            seq_pos: handoff.seq_len.saturating_sub(1),
            dtype: WireDtype::F16,
            payload,
            done: true,
            wire_auth: String::new(),
            reply_addr: None,
            sender_listen_addr: None,
        })
    }

    pub fn continue_from_activation_with_options(
        &self,
        task: &WorkerTask,
        frame: &ActivationFrame,
        mut on_delta: Option<&mut dyn FnMut(StreamDelta) -> Result<()>>,
        task_started: Option<std::time::Instant>,
        session_cache: Option<&SessionCache>,
    ) -> Result<GenerationOutput> {
        let engine = self
            .engine
            .as_ref()
            .context("no model loaded on this worker")?;

        validate_frame(frame, task.wire.as_ref().map(|w| w.hidden_dim).unwrap_or(0))?;
        let handoff = crate::handoff::PrefillHandoff::decode(&frame.payload)?;

        tracing::debug!(
            layer_start = self.layer_start,
            layer_end = self.layer_end,
            seq_len = handoff.seq_len,
            has_kv = !handoff.kv_state.is_empty(),
            from_stage = frame.from_stage,
            "continuing from upstream handoff"
        );

        let reasoning = ReasoningOptions::from_task(task);
        let tools = ToolCallParams::from_task(task);
        let (prompt_tokens, mut parsed_gen, _) = crate::reasoning::ParsedGeneration::from_model(
            engine.model(),
            &task.messages,
            &reasoning,
            &tools,
        )?;
        let token_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        let cached = session_cache.and_then(|cache| {
            cache.lookup_stage(&engine.model_id, task, task.stage_index, &token_ids)
        });

        let sampling = SamplingParams::from_task(task);
        let model_id = engine.model_id.clone();
        let mut store_kv = |ctx: &llama_cpp_2::context::LlamaContext<'_>,
                            tokens: &[llama_cpp_2::token::LlamaToken]| {
            if let Some(cache) = session_cache {
                store_live_session_kv(cache, &model_id, task, ctx, tokens);
            }
            Ok(())
        };
        let mut output = {
            let mut on_piece = |piece: &str| parsed_gen.push_piece(piece, &mut on_delta, &mut None);
            engine.continue_from_handoff_with_options(
                &handoff,
                task.envelope.max_tokens,
                Some(&mut on_piece),
                task_started,
                cached.as_ref(),
                &sampling,
                Some(&mut store_kv),
            )?
        };
        output.parsed = Some(parsed_gen.finish(&mut on_delta, &mut None)?);

        Ok(output)
    }

    pub fn is_final_stage_task(task: &WorkerTask) -> bool {
        match task.envelope.plan_kind {
            PlanKind::SingleNode => true,
            PlanKind::MoeSplit => task
                .wire
                .as_ref()
                .map(|w| w.is_final_stage)
                .unwrap_or(false),
            PlanKind::LayerSplit => task
                .wire
                .as_ref()
                .map(|w| w.is_final_stage)
                .unwrap_or_else(|| task.stage_index + 1 >= task.envelope.stages.len() as u32),
        }
    }
}
