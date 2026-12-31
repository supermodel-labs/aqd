//! MLX inference engine for Apple Silicon workers.
//!
//! mlx-lm is Python, so the engine runs in a bundled CPython. The worker API
//! matches llama.cpp: one loaded model, concurrent generate via BatchGenerator.

mod sidecar;

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use aqd_model_package::{ModelPackageManifest, MANIFEST_FILENAME};
use aqd_proto::{
    think_prefill::sanitize_parsed_message, ReasoningOptions,
    SamplingParams, StreamDelta, ToolCallParams, WorkerTask,
};
use aqd_runtime_llama::{
    GenerationOutput, PrefillHandoff, SessionCache,
};
use uuid::Uuid;

pub use sidecar::{is_mlx_package, mlx_python, SplitRound};

use sidecar::MlxSidecar;

fn is_safetensors(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
}

fn source_weights_file(dir: &Path) -> Option<PathBuf> {
    let manifest = ModelPackageManifest::from_file(dir.join(MANIFEST_FILENAME)).ok()?;
    let source = manifest.source_weights?;
    let file = dir.join(&source.path);
    file.is_file().then_some(file)
}

/// File the worker hashed and must attest (full package or split shard).
///
/// Prefer `model.safetensors` (layer shards / single-file packages), then
/// `source_weights` from `model-package.json` (multi-file MLX roots). Never pick
/// an arbitrary sharded `model-NNNN-of-MMMM.safetensors` via readdir order —
/// package-level weight samples are offsets into `source_weights`.
pub fn resolve_mlx_weight_file(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let named = path.join("model.safetensors");
    if named.is_file() {
        return Ok(named);
    }
    if let Some(source) = source_weights_file(path) {
        return Ok(source);
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(path)
        .with_context(|| format!("read {}", path.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file() && is_safetensors(p))
        .collect();
    match candidates.len() {
        1 => Ok(candidates.pop().expect("len checked")),
        0 => bail!("no safetensors in {}", path.display()),
        _ => bail!(
            "multiple safetensors in {}; set source_weights in {}",
            path.display(),
            MANIFEST_FILENAME
        ),
    }
}

pub struct MlxRuntimeConfig {
    pub model_path: PathBuf,
    pub model_id: Option<String>,
    pub layer_start: u32,
    pub layer_end: u32,
    pub draft_model_path: Option<PathBuf>,
    pub kv_bits: Option<u32>,
}

pub struct MlxRuntime {
    engine: MlxSidecar,
    model_id: String,
    model_path: PathBuf,
    weight_file: PathBuf,
    model_bytes: u64,
    hidden_dim: u32,
    n_layers: u32,
    layer_start: u32,
    layer_end: u32,
    role: String,
}

impl MlxRuntime {
    pub fn load(config: MlxRuntimeConfig) -> Result<Self> {
        let path = if config.model_path.is_file() {
            config
                .model_path
                .parent()
                .unwrap_or(&config.model_path)
                .to_path_buf()
        } else {
            config.model_path.clone()
        };
        let weight_file = resolve_mlx_weight_file(&path)?;
        let engine = MlxSidecar::spawn(&path)?;
        let info = engine.load(
            &path,
            config.model_id.as_deref(),
            config.layer_start,
            config.layer_end,
            config.draft_model_path.as_deref(),
            config.kv_bits,
        )?;
        let model_bytes = dir_weight_bytes(&path).unwrap_or(0);
        Ok(Self {
            engine,
            model_id: info.model_id,
            model_path: path,
            weight_file,
            model_bytes,
            hidden_dim: info.hidden_dim,
            n_layers: info.n_layers,
            layer_start: config.layer_start,
            layer_end: config.layer_end,
            role: info.role,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    pub fn weight_file(&self) -> &Path {
        &self.weight_file
    }

    pub fn model_bytes(&self) -> u64 {
        self.model_bytes
    }

    pub fn hidden_dim(&self) -> u32 {
        self.hidden_dim
    }

    pub fn n_layers(&self) -> u32 {
        self.n_layers
    }

    pub fn is_physical_upstream(&self) -> bool {
        self.role == "upstream" || (self.layer_start == 0 && self.layer_end != u32::MAX)
    }

    pub fn is_physical_downstream(&self) -> bool {
        self.role == "downstream" || self.layer_start > 0
    }

    /// Exact prompt length for this task, rendered with the same template,
    /// reasoning and tool options that generation will use.
    pub fn count_prompt_tokens(&self, task: &WorkerTask) -> Result<u32> {
        let tools = ToolCallParams::from_task(task);
        let template_src = mlx_chat_template_src(&self.model_path);
        let supports_thinking =
            template_src.contains("enable_thinking") || template_src.contains("enable_reasoning");
        let reasoning =
            ReasoningOptions::from_task(task).with_model_default(supports_thinking, &template_src);
        let ids = self
            .engine
            .tokenize_messages(&task.messages, &reasoning, &tools)?;
        Ok(u32::try_from(ids.len()).unwrap_or(u32::MAX))
    }

    pub fn run_task_streaming(
        &self,
        task: &WorkerTask,
        on_delta: &mut dyn FnMut(StreamDelta) -> Result<()>,
        task_started: Option<Instant>,
    ) -> Result<GenerationOutput> {
        self.run_task_with_options(task, on_delta, None, task_started, None, None)
    }

    pub fn run_task_with_options(
        &self,
        task: &WorkerTask,
        on_delta: &mut dyn FnMut(StreamDelta) -> Result<()>,
        session_cache: Option<&SessionCache>,
        task_started: Option<Instant>,
        on_prefill_progress: Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        mut before_done: Option<&mut dyn FnMut(&GenerationOutput) -> Result<()>>,
    ) -> Result<GenerationOutput> {
        if task.envelope.model_id != self.model_id {
            anyhow::bail!(
                "worker model {:?} does not match job model {:?}",
                self.model_id,
                task.envelope.model_id
            );
        }
        let sampling = SamplingParams::from_task(task);
        let tools = ToolCallParams::from_task(task);
        let template_src = mlx_chat_template_src(&self.model_path);
        let supports_thinking =
            template_src.contains("enable_thinking") || template_src.contains("enable_reasoning");
        let reasoning =
            ReasoningOptions::from_task(task).with_model_default(supports_thinking, &template_src);

        let token_ids = self
            .engine
            .tokenize_messages(&task.messages, &reasoning, &tools)
            .unwrap_or_default();
        // The engine process keeps the live KV for this session. Shipping the
        // snapshot again would copy it on every turn. A restarted engine still
        // needs the bytes.
        let session_live = task
            .session_id
            .as_deref()
            .or(task.cache_key.as_deref())
            .is_some_and(|id| self.engine.session_is_live(id));
        let cached = if session_live {
            None
        } else {
            session_cache.and_then(|cache| {
                if token_ids.is_empty() {
                    return None;
                }
                cache.lookup_stage(&self.model_id, task, task.stage_index, &token_ids)
            })
        };
        let export_cache = SessionCache::task_cache_scope(task).is_some();

        let mut settle = before_done.as_deref_mut().map(|callback| {
            move |output: &GenerationOutput| {
                let mut ready = output.clone();
                if let Some(parsed) = ready.parsed.as_mut() {
                    sanitize_parsed_message(parsed);
                }
                callback(&ready)
            }
        });
        let (mut output, exported) = self.engine.generate(
            &task.messages,
            task.envelope.max_tokens,
            &sampling,
            &tools,
            &reasoning,
            on_delta,
            on_prefill_progress,
            task_started,
            task.session_id.as_deref().or(task.cache_key.as_deref()),
            Some(task.envelope.job_id),
            cached.as_ref().map(|c| c.kv_state.as_slice()),
            cached.as_ref().map(|c| c.prompt_tokens.as_slice()),
            export_cache,
            settle
                .as_mut()
                .map(|callback| callback as &mut dyn FnMut(&GenerationOutput) -> Result<()>),
        )?;

        if let Some(parsed) = output.parsed.as_mut() {
            sanitize_parsed_message(parsed);
        }

        if let (Some(cache), Some((tokens, kv))) = (session_cache, exported) {
            cache.store_stage_u32(&self.model_id, task, task.stage_index, &tokens, kv);
        }
        Ok(output)
    }

    pub fn cancel_job(&self, job_id: Uuid) -> Result<()> {
        self.engine.cancel_job(job_id)
    }

    pub fn abort(&self) {
        self.engine.abort();
    }

    pub fn export_upstream_prefill_streaming(
        &self,
        task: &WorkerTask,
        chunk_size: u32,
        mut on_chunk: impl FnMut(PrefillHandoff) -> Result<()>,
    ) -> Result<Vec<u32>> {
        let job_key = task.envelope.job_id.to_string();
        let tools = ToolCallParams::from_task(task);
        let template_src = mlx_chat_template_src(&self.model_path);
        let supports_thinking =
            template_src.contains("enable_thinking") || template_src.contains("enable_reasoning");
        let reasoning =
            ReasoningOptions::from_task(task).with_model_default(supports_thinking, &template_src);
        self.engine.prefill_export(
            &task.messages,
            chunk_size.max(1),
            Some(job_key.as_str()),
            &tools,
            &reasoning,
            &mut on_chunk,
        )
    }

    pub fn decode_boundary(
        &self,
        token: u32,
        pos: u32,
        job_id: Option<&str>,
    ) -> Result<PrefillHandoff> {
        self.engine.decode_boundary(token, pos, job_id)
    }

    pub fn decode_rows(&self, tokens: &[u32], pos: u32, job_id: Option<&str>) -> Result<PrefillHandoff> {
        self.engine.decode_rows(tokens, pos, job_id)
    }

    /// Forward cost (ms) per `(seqs, rows)` shape through the loaded model, for `aqd profile ceiling`.
    pub fn probe_costs(&self, shapes: &[(u32, u32)], context: u32, reps: u32) -> Result<Vec<(u32, u32, f64)>> {
        self.engine.probe_costs(shapes, context, reps)
    }

    pub fn kl_score(&self, ref_path: &str, write_ref: bool) -> Result<serde_json::Value> {
        self.engine.kl_score(ref_path, write_ref)
    }

    pub fn split_round(
        &self,
        boundary: Option<&PrefillHandoff>,
        sampling: &SamplingParams,
        max_new: u32,
        job_id: Option<&str>,
        tools: Option<&ToolCallParams>,
    ) -> Result<SplitRound> {
        self.engine.split_round(boundary, sampling, max_new, job_id, tools)
    }

    pub fn ingest_prefill(&self, handoff: &PrefillHandoff, job_id: Option<&str>) -> Result<()> {
        self.engine.ingest_prefill(handoff, job_id)
    }

}

fn mlx_chat_template_src(model_path: &Path) -> String {
    let jinja = model_path.join("chat_template.jinja");
    if let Ok(src) = std::fs::read_to_string(&jinja) {
        return src;
    }
    let cfg = model_path.join("tokenizer_config.json");
    let Ok(text) = std::fs::read_to_string(&cfg) else {
        return String::new();
    };
    serde_json::from_str::<serde_json::Value>(&text)
        .ok()
        .and_then(|value| {
            value
                .get("chat_template")
                .and_then(|tmpl| tmpl.as_str())
                .map(str::to_string)
        })
        .unwrap_or_default()
}

fn dir_weight_bytes(dir: &Path) -> Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            total += entry.metadata()?.len();
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_model_package::MANIFEST_FILENAME;
    use std::fs;
    use std::io::Write;

    #[test]
    fn resolve_mlx_weight_file_from_shard_dir() {
        let dir = tempfile::TempDir::new().unwrap();
        let shard = dir.path().join("layers-0-14");
        fs::create_dir(&shard).unwrap();
        let weights = shard.join("model.safetensors");
        fs::File::create(&weights)
            .unwrap()
            .write_all(b"mlx")
            .unwrap();
        assert_eq!(resolve_mlx_weight_file(&shard).unwrap(), weights);
        assert_eq!(resolve_mlx_weight_file(&weights).unwrap(), weights);
    }

    #[test]
    fn resolve_mlx_weight_file_prefers_source_weights() {
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        for name in [
            "model-00004-of-00004.safetensors",
            "model-00001-of-00004.safetensors",
            "model-00002-of-00004.safetensors",
        ] {
            fs::File::create(root.join(name))
                .unwrap()
                .write_all(b"mlx")
                .unwrap();
        }
        fs::write(
            root.join(MANIFEST_FILENAME),
            r#"{
                "model_id": "test/mlx",
                "family": "test",
                "total_bytes": 3,
                "n_layers": 1,
                "hidden_dim": 1,
                "n_kv_heads": 1,
                "n_attn_heads": 1,
                "head_dim": 1,
                "kv_elems_per_layer": [1],
                "vocab_size": 1,
                "engine": "mlx",
                "package_format": "mlx-package-v1",
                "valid_split_layers": [],
                "shards": [],
                "source_weights": {
                    "path": "model-00001-of-00004.safetensors",
                    "bytes": 3,
                    "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
                },
                "weight_samples": []
            }"#,
        )
        .unwrap();
        assert_eq!(
            resolve_mlx_weight_file(root).unwrap(),
            root.join("model-00001-of-00004.safetensors")
        );
    }
}
