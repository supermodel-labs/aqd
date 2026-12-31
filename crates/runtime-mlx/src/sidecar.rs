use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use aqd_proto::{ChatMessage, ParsedAssistantMessage, ReasoningOptions, SamplingParams, StreamDelta, ToolCallParams};
use aqd_runtime_llama::{GenerationOutput, PrefillHandoff};
use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use serde::Deserialize;
use serde_json::{json, Value};

const ENGINE_PY: &str = include_str!("../python/mlx_engine.py");
/// Modules the engine imports from its own folder. Only Inkling uses them, so an engine without them breaks Inkling
/// alone (float8 NVFP4 scales misload; splits cannot compute the handoff width).
const ENGINE_MODULES: [(&str, &str); 2] = [
    ("mlx_split.py", include_str!("../python/mlx_split.py")),
    ("mlx_quant.py", include_str!("../python/mlx_quant.py")),
];
/// The packages this aqd's engine needs. `scripts/bundle-mlx-sidecar.sh` copies the file into the sidecar once its
/// install succeeds, so the copy records what the sidecar holds.
const RUNTIME_REQUIREMENTS: &str = include_str!("../python/requirements-runtime.txt");
const SIDECAR_STAMP: &str = "requirements-runtime.txt";

struct EngineIo {
    stdin: Mutex<ChildStdin>,
    next_id: AtomicU64,
    waiters: Mutex<HashMap<u64, Sender<Value>>>,
    alive: AtomicBool,
}

#[derive(Clone)]
struct LoadParams {
    path: PathBuf,
    model_id: Option<String>,
    layer_start: u32,
    layer_end: u32,
    draft_path: Option<PathBuf>,
    kv_bits: Option<u32>,
}

pub struct MlxSidecar {
    child: Mutex<Child>,
    io: Arc<Mutex<Arc<EngineIo>>>,
    load_params: Mutex<Option<LoadParams>>,
    restart: Mutex<()>,
    /// Exact sessions whose KV is still resident in the engine process.
    ///
    /// A respawn clears this. The next turn then receives the snapshot once,
    /// and later turns trim the process-local cache instead of copying it.
    live_sessions: Mutex<HashSet<String>>,
    /// The model's config.json `model_type`: picks its defaults for the engine's settings at every (re)start.
    model_type: Option<String>,
}

/// One stage-1 MTP round (`split_round`): tokens to emit, and the ids to send stage 0 next (empty once stopped).
#[derive(Debug, Clone, Default)]
pub struct SplitRound {
    pub tokens: Vec<u32>,
    pub text: String,
    pub reasoning: String,
    pub stop: bool,
    pub send: Vec<u32>,
    pub pos: u32,
    /// OpenAI-style calls the engine parsed out of this round's text (requests with tools only).
    pub tool_calls: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct LoadInfo {
    pub model_id: String,
    pub hidden_dim: u32,
    #[allow(dead_code)]
    pub n_layers: u32,
    #[serde(default)]
    pub role: String,
}

impl MlxSidecar {
    /// Start the engine for the model in `model_dir` (its settings' defaults depend on the model).
    pub fn spawn(model_dir: &Path) -> Result<Self> {
        let model_type = aqd_profile::model_type(model_dir);
        let (child, io) = start_process(model_type.as_deref())?;
        Ok(Self {
            child: Mutex::new(child),
            io: Arc::new(Mutex::new(io)),
            load_params: Mutex::new(None),
            restart: Mutex::new(()),
            live_sessions: Mutex::new(HashSet::new()),
            model_type,
        })
    }

    pub(crate) fn session_is_live(&self, session_id: &str) -> bool {
        self.live_sessions
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .contains(session_id)
    }

    fn note_session_live(&self, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        self.live_sessions
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .insert(session_id.to_string());
    }

    fn io(&self) -> Arc<EngineIo> {
        self.io
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clone()
    }

    /// Reload the model after the engine process exits, so the next job is not stuck.
    fn ensure_running(&self) -> Result<()> {
        if self.io().alive.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self
            .restart
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if self.io().alive.load(Ordering::Acquire) {
            return Ok(());
        }
        let _params = self
            .load_params
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clone()
            .context("mlx engine stopped before the model was loaded")?;
        tracing::warn!("mlx engine stopped; reloading the model");
        self.live_sessions
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clear();
        {
            let mut child = self.child.lock().unwrap_or_else(|err| err.into_inner());
            let _ = child.kill();
            let _ = child.wait();
        }
        let (child, io) = start_process(self.model_type.as_deref())?;
        *self.child.lock().unwrap_or_else(|err| err.into_inner()) = child;
        *self.io.lock().unwrap_or_else(|err| err.into_inner()) = io;
        if let Err(err) = self.load_current() {
            self.io().alive.store(false, Ordering::Release);
            self.abort();
            return Err(err);
        }
        tracing::info!("mlx engine reloaded");
        Ok(())
    }

    fn request(&self, body: Value) -> Result<(u64, Receiver<Value>)> {
        self.ensure_running()?;
        self.request_live(body)
    }

    fn request_live(&self, mut body: Value) -> Result<(u64, Receiver<Value>)> {
        let io = self.io();
        if !io.alive.load(Ordering::Acquire) {
            bail!("mlx engine stopped");
        }
        let id = io.next_id.fetch_add(1, Ordering::Relaxed);
        body["id"] = json!(id);
        let (tx, rx) = mpsc::channel();
        io.waiters
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .insert(id, tx);
        {
            let mut stdin = io.stdin.lock().unwrap_or_else(|err| err.into_inner());
            writeln!(stdin, "{body}").context("write mlx engine")?;
            stdin.flush().context("flush mlx engine")?;
        }
        Ok((id, rx))
    }

    fn drop_waiter(&self, id: u64) {
        self.io()
            .waiters
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .remove(&id);
    }

    fn recv(rx: &Receiver<Value>) -> Result<Value> {
        rx.recv().context("mlx engine closed stdout")
    }

    pub fn load(
        &self,
        path: &Path,
        model_id: Option<&str>,
        layer_start: u32,
        layer_end: u32,
        draft_path: Option<&Path>,
        kv_bits: Option<u32>,
    ) -> Result<LoadInfo> {
        *self
            .load_params
            .lock()
            .unwrap_or_else(|err| err.into_inner()) = Some(LoadParams {
            path: path.to_path_buf(),
            model_id: model_id.map(str::to_string),
            layer_start,
            layer_end,
            draft_path: draft_path.map(Path::to_path_buf),
            kv_bits,
        });
        self.load_current()
    }

    fn load_current(&self) -> Result<LoadInfo> {
        let params = self
            .load_params
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .clone()
            .context("mlx engine has no model to load")?;
        let mut body = json!({
            "cmd": "load",
            "path": params.path,
            "model_id": params.model_id,
            "layer_start": params.layer_start,
            "layer_end": params.layer_end,
        });
        if let Some(draft) = &params.draft_path {
            body["draft_path"] = json!(draft.to_string_lossy());
        }
        if let Some(bits) = params.kv_bits {
            body["kv_bits"] = json!(bits);
        }
        let (id, rx) = self.request_live(body)?;
        let reply = self.wait_ok(id, &rx)?;
        Ok(LoadInfo {
            model_id: reply
                .get("model_id")
                .and_then(|v| v.as_str())
                .unwrap_or("model")
                .to_string(),
            hidden_dim: reply.get("hidden_dim").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            n_layers: reply.get("n_layers").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            role: reply
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("full")
                .to_string(),
        })
    }

    fn wait_ok(&self, id: u64, rx: &Receiver<Value>) -> Result<Value> {
        let reply = Self::recv(rx);
        self.drop_waiter(id);
        let reply = reply?;
        if reply.get("ok").and_then(|v| v.as_bool()) == Some(false) {
            bail!("{}", mlx_reply_error(&reply, "mlx engine error"));
        }
        Ok(reply)
    }

    pub fn generate(
        &self,
        messages: &[ChatMessage],
        max_tokens: u32,
        sampling: &SamplingParams,
        tools: &ToolCallParams,
        reasoning: &ReasoningOptions,
        on_delta: &mut dyn FnMut(StreamDelta) -> Result<()>,
        mut on_prefill: Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
        task_started: Option<Instant>,
        session_id: Option<&str>,
        job_id: Option<uuid::Uuid>,
        cache_kv: Option<&[u8]>,
        cache_tokens: Option<&[u32]>,
        export_cache: bool,
        mut on_settled: Option<&mut dyn FnMut(&GenerationOutput) -> Result<()>>,
    ) -> Result<(GenerationOutput, Option<(Vec<u32>, Vec<u8>)>)> {
        let mut body = json!({
            "cmd": "generate",
            "messages": messages,
            "max_tokens": max_tokens,
            "enable_thinking": reasoning.enable_thinking,
            "extract_reasoning": reasoning.extract_reasoning,
            "export_cache": export_cache,
            "sampling": sampling_json(sampling),
            "reasoning": {
                "enable_thinking": reasoning.enable_thinking,
                "extract_reasoning": reasoning.extract_reasoning,
            },
        });
        if let Some(kwargs) = reasoning.chat_template_kwargs_json.as_deref() {
            if let Ok(value) = serde_json::from_str::<Value>(kwargs) {
                body["chat_template_kwargs"] = value.clone();
                body["reasoning"]["chat_template_kwargs"] = value;
            }
        }
        if let Some(effort) = reasoning.reasoning_effort {
            body["reasoning"]["reasoning_effort"] = json!(effort);
        }
        insert_tools(&mut body, tools);
        if let Some(session) = session_id {
            body["session_id"] = json!(session);
        }
        if let Some(job_id) = job_id {
            body["job_id"] = json!(job_id.to_string());
        }
        if let Some(kv) = cache_kv {
            body["cache_kv_b64"] = json!(B64.encode(kv));
        }
        if let Some(tokens) = cache_tokens {
            body["cache_tokens"] = json!(tokens);
        }
        let remember_session = session_id.filter(|id| !id.is_empty());
        let (id, rx) = self.request(body)?;
        let mut output = GenerationOutput::default();
        let mut parsed = ParsedAssistantMessage::default();
        let started = task_started.unwrap_or_else(Instant::now);
        let mut logged_prefill = 0u32;
        let result = (|| {
            loop {
                let reply = Self::recv(&rx)?;
                if reply.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                    bail!("{}", mlx_reply_error(&reply, "mlx generate failed"));
                }
                match reply.get("event").and_then(|v| v.as_str()) {
                    Some("prefill") => {
                        let prefilled = reply
                            .get("tokens_prefilled")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32;
                        let total = reply
                            .get("prompt_tokens_total")
                            .and_then(|v| v.as_u64())
                            .unwrap_or(0) as u32;
                        if prefilled == total
                            || prefilled.saturating_sub(logged_prefill) >= 1024
                        {
                            tracing::info!(
                                tokens_prefilled = prefilled,
                                prompt_tokens = total,
                                "mlx prefill"
                            );
                            logged_prefill = prefilled;
                        }
                        if let Some(cb) = on_prefill.as_mut() {
                            cb(prefilled, total)?;
                        }
                    }
                    Some("token") => {
                        let mut delta = StreamDelta::default();
                        if let Some(tool_calls) = reply.get("tool_calls").cloned() {
                            // OpenAI clients require an array; normalize a lone object.
                            let tool_calls = match tool_calls {
                                serde_json::Value::Object(_) => {
                                    serde_json::Value::Array(vec![tool_calls])
                                }
                                other => other,
                            };
                            if !tool_calls.is_null() {
                                delta.tool_calls = Some(tool_calls);
                            }
                        }
                        if let Some(text) = reply.get("text").and_then(|v| v.as_str()) {
                            if !text.is_empty() {
                                let reasoning = reply
                                    .get("reasoning")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                if reasoning {
                                    delta.reasoning = Some(text.to_string());
                                    delta.reasoning_content = Some(text.to_string());
                                } else {
                                    delta.content = Some(text.to_string());
                                }
                            }
                        }
                        if delta.content.is_none()
                            && delta.reasoning.is_none()
                            && delta.tool_calls.is_none()
                        {
                            continue;
                        }
                        if output.first_token_ms.is_none() {
                            output.first_token_ms = Some(started.elapsed().as_millis() as u64);
                        }
                        output.emitted_chunks += 1;
                        if output.emitted_chunks == 1 || output.emitted_chunks.is_multiple_of(16) {
                            tracing::info!(tokens = output.emitted_chunks, "mlx decode");
                        }
                        parsed.merge_stream_delta(&delta);
                        on_delta(delta)?;
                    }
                    Some("done") => {
                        if let Some(n) = reply.get("tokens_sampled").and_then(|v| v.as_u64()) {
                            output.tokens_sampled = n as u32;
                        }
                        if let Some(n) = reply.get("prompt_tokens").and_then(|v| v.as_u64()) {
                            output.prompt_tokens = n as u32;
                        }
                        if output.tokens_sampled == 0 {
                            output.tokens_sampled = output.emitted_chunks;
                        }
                        if let Some(raw) = reply.get("parsed") {
                            if let Ok(final_parsed) =
                                serde_json::from_value::<ParsedAssistantMessage>(raw.clone())
                            {
                                let streamed_empty = parsed.tool_calls.is_none()
                                    && parsed.content.is_none()
                                    && parsed.reasoning_content.is_none();
                                if final_parsed.tool_calls.is_some() || streamed_empty {
                                    parsed = final_parsed;
                                } else if parsed.tool_calls.is_none() {
                                    if let Some(content) = final_parsed.content {
                                        parsed.content = Some(content);
                                    }
                                    if let Some(reasoning) = final_parsed.reasoning_content {
                                        parsed.reasoning_content = Some(reasoning);
                                    }
                                    parsed.finish_reason = final_parsed.finish_reason;
                                }
                            }
                        }
                        if parsed.tool_calls.is_some() {
                            parsed.finish_reason = "tool_calls".into();
                        } else if parsed.finish_reason.is_empty() {
                            parsed.finish_reason = "stop".into();
                        }
                        aqd_proto::think_prefill::sanitize_parsed_message(&mut parsed);
                        if parsed.content.is_some()
                            || parsed.reasoning_content.is_some()
                            || parsed.tool_calls.is_some()
                        {
                            output.parsed = Some(parsed);
                        }
                        if let Some(cb) = on_settled.as_mut() {
                            cb(&output)?;
                        }
                        // An empty in-process cache must not count as live.
                        // The next turn still needs the snapshot.
                        let cache_ready = reply
                            .get("cache_ready")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        if cache_ready {
                            if let Some(session) = remember_session {
                                self.note_session_live(session);
                            }
                        }
                        if !reply
                            .get("cache_follows")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false)
                        {
                            return Ok((output, None));
                        }
                        loop {
                            let next = Self::recv(&rx)?;
                            if next.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                                bail!("{}", mlx_reply_error(&next, "mlx generate failed"));
                            }
                            if next.get("event").and_then(|v| v.as_str()) == Some("cache") {
                                return Ok((output, cache_export_from_reply(&next)));
                            }
                        }
                    }
                    _ => {}
                }
            }
        })();
        self.drop_waiter(id);
        result
    }

    pub fn tokenize_messages(
        &self,
        messages: &[ChatMessage],
        reasoning: &ReasoningOptions,
        tools: &ToolCallParams,
    ) -> Result<Vec<u32>> {
        let mut body = json!({
            "cmd": "tokenize",
            "messages": messages,
            "enable_thinking": reasoning.enable_thinking,
            "reasoning": {
                "enable_thinking": reasoning.enable_thinking,
            },
        });
        if let Some(kwargs) = reasoning.chat_template_kwargs_json.as_deref() {
            if let Ok(value) = serde_json::from_str::<Value>(kwargs) {
                body["chat_template_kwargs"] = value.clone();
                body["reasoning"]["chat_template_kwargs"] = value;
            }
        }
        if tools.is_active() {
            if let Some(tools_json) = tools.tools_json.as_deref() {
                if let Ok(value) = serde_json::from_str::<Value>(tools_json) {
                    body["tools"] = value;
                }
            }
        }
        let (id, rx) = self.request(body)?;
        let reply = self.wait_ok(id, &rx)?;
        Ok(reply
            .get("tokens")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_u64().map(|n| n as u32))
                    .collect()
            })
            .unwrap_or_default())
    }

    pub fn prefill_export(
        &self,
        messages: &[ChatMessage],
        chunk_size: u32,
        job_id: Option<&str>,
        tools: &ToolCallParams,
        reasoning: &ReasoningOptions,
        on_chunk: &mut dyn FnMut(PrefillHandoff) -> Result<()>,
    ) -> Result<Vec<u32>> {
        // Rendered with the request's reasoning options, as `tokenize` and `generate` are: without them a split
        // prompt dropped enable_thinking and the model answered without thinking.
        let mut body = json!({
            "cmd": "prefill_export",
            "messages": messages,
            "chunk_size": chunk_size,
            "reasoning": {
                "enable_thinking": reasoning.enable_thinking,
            },
        });
        if let Some(kwargs) = reasoning.chat_template_kwargs_json.as_deref() {
            if let Ok(value) = serde_json::from_str::<Value>(kwargs) {
                body["reasoning"]["chat_template_kwargs"] = value;
            }
        }
        insert_tools(&mut body, tools);
        if let Some(job_id) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            body["job_id"] = json!(job_id);
        }
        let (id, rx) = self.request(body)?;
        let mut tokens = Vec::new();
        let result = (|| {
            loop {
                let reply = Self::recv(&rx)?;
                if reply.get("ok").and_then(|v| v.as_bool()) == Some(false) {
                    bail!("{}", mlx_reply_error(&reply, "mlx prefill failed"));
                }
                match reply.get("event").and_then(|v| v.as_str()) {
                    Some("chunk") => {
                        let handoff = decode_b64_handoff(&reply)?;
                        if !handoff.prompt_tokens.is_empty() {
                            tokens = handoff.prompt_tokens.clone();
                        }
                        on_chunk(handoff)?;
                    }
                    Some("done") => {
                        if tokens.is_empty() {
                            if let Some(seq) = reply.get("tokens").and_then(|v| v.as_array()) {
                                tokens = seq
                                    .iter()
                                    .filter_map(|v| v.as_u64().map(|n| n as u32))
                                    .collect();
                            }
                        }
                        return Ok(tokens);
                    }
                    _ => {}
                }
            }
        })();
        self.drop_waiter(id);
        result
    }

    pub fn decode_boundary(
        &self,
        token: u32,
        pos: u32,
        job_id: Option<&str>,
    ) -> Result<PrefillHandoff> {
        let mut body = json!({
            "cmd": "decode_boundary",
            "token": token,
            "pos": pos,
        });
        if let Some(job_id) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            body["job_id"] = json!(job_id);
        }
        let (id, rx) = self.request(body)?;
        decode_b64_handoff(&self.wait_ok(id, &rx)?)
    }

    pub fn ingest_prefill(
        &self,
        handoff: &PrefillHandoff,
        job_id: Option<&str>,
    ) -> Result<()> {
        let mut body = json!({
            "cmd": "ingest_prefill",
            "handoff_b64": B64.encode(handoff.encode()),
        });
        if let Some(job_id) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            body["job_id"] = json!(job_id);
        }
        let (id, rx) = self.request(body)?;
        self.wait_ok(id, &rx)?;
        Ok(())
    }

    /// Stage 1 MTP round: verify `boundary` (rows for the ids sent last round; None on the first round), emit
    /// tokens, draft, and return the ids to send next and the position they start at.
    pub fn split_round(
        &self,
        boundary: Option<&PrefillHandoff>,
        sampling: &SamplingParams,
        max_new: u32,
        job_id: Option<&str>,
        tools: Option<&ToolCallParams>,
    ) -> Result<SplitRound> {
        let mut body = json!({
            "cmd": "split_round",
            "sampling": sampling_json(sampling),
            "max_new": max_new,
        });
        // The job's first round names the request's tools, so stage 1 splits tool calls out of the text.
        if let Some(tools) = tools {
            insert_tools(&mut body, tools);
        }
        if let Some(handoff) = boundary {
            body["handoff_b64"] = json!(B64.encode(handoff.encode()));
        }
        if let Some(job_id) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            body["job_id"] = json!(job_id);
        }
        let (id, rx) = self.request(body)?;
        let reply = self.wait_ok(id, &rx)?;
        let ids = |key: &str| -> Vec<u32> {
            reply
                .get(key)
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|t| t.as_u64()).map(|t| t as u32).collect())
                .unwrap_or_default()
        };
        let text = |key: &str| reply.get(key).and_then(|v| v.as_str()).unwrap_or("").to_string();
        Ok(SplitRound {
            tokens: ids("tokens"),
            text: text("text"),
            reasoning: text("reasoning"),
            stop: reply.get("stop").and_then(|v| v.as_bool()).unwrap_or(false),
            send: ids("send"),
            pos: reply.get("pos").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            tool_calls: reply.get("tool_calls").filter(|v| v.as_array().is_some_and(|a| !a.is_empty())).cloned(),
        })
    }

    /// Stage 0: run `tokens` (1..4 ids) from `pos`, rolling back rows the previous round rejected.
    /// Forward cost (ms) per `(seqs, rows)` shape through the loaded model (see the engine's `probe_costs`).
    pub fn probe_costs(&self, shapes: &[(u32, u32)], context: u32, reps: u32) -> Result<Vec<(u32, u32, f64)>> {
        let body = json!({"cmd": "probe_costs", "shapes": shapes, "context": context, "reps": reps});
        let (id, rx) = self.request(body)?;
        let v = self.wait_ok(id, &rx)?;
        let costs = v["costs"].as_array().context("probe_costs result")?;
        Ok(costs
            .iter()
            .filter_map(|c| Some((c["seqs"].as_u64()? as u32, c["rows"].as_u64()? as u32, c["ms"].as_f64()?)))
            .collect())
    }

    /// KL scores for `aqd profile tune` (see `kl_score` in mlx_engine.py): writes the reference with `write_ref`,
    /// otherwise compares this load against it. Returns the engine's JSON reply.
    pub fn kl_score(&self, ref_path: &str, write_ref: bool) -> Result<Value> {
        let body = json!({"cmd": "kl_score", "ref_path": ref_path, "write_ref": write_ref});
        let (id, rx) = self.request(body)?;
        self.wait_ok(id, &rx)
    }

    pub fn decode_rows(&self, tokens: &[u32], pos: u32, job_id: Option<&str>) -> Result<PrefillHandoff> {
        let mut body = json!({
            "cmd": "decode_rows",
            "tokens": tokens,
            "pos": pos,
        });
        if let Some(job_id) = job_id.map(str::trim).filter(|s| !s.is_empty()) {
            body["job_id"] = json!(job_id);
        }
        let (id, rx) = self.request(body)?;
        decode_b64_handoff(&self.wait_ok(id, &rx)?)
    }

    pub fn cancel_job(&self, job_id: uuid::Uuid) -> Result<()> {
        let (id, rx) = self.request(json!({
            "cmd": "cancel",
            "job_id": job_id.to_string(),
        }))?;
        self.wait_ok(id, &rx)?;
        Ok(())
    }

    pub fn abort(&self) {
        let mut child = self
            .child
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let _ = child.kill();
    }
}

fn start_process(model_type: Option<&str>) -> Result<(Child, Arc<EngineIo>)> {
    let script = engine_script_path()?;
    let python = mlx_python()?;
    tracing::info!(script = %script.display(), python = %python, "MLX sidecar engine");
    let mut cmd = Command::new(&python);
    cmd.arg(&script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME");
    // The engine reads its tuning settings as AQD_* variables and holds no defaults: give it every setting's value,
    // the profile's or else the default for this model (release builds first strip any tuning or development
    // variables inherited from the user's environment).
    let profile_env = aqd_profile::child_env(model_type);
    for name in &profile_env.remove {
        cmd.env_remove(name);
    }
    let mut child = cmd
        .envs(profile_env.set)
        .spawn()
        .with_context(|| format!("spawn MLX engine ({python} {})", script.display()))?;
    let stdin = child.stdin.take().context("mlx engine stdin")?;
    let stdout = child.stdout.take().context("mlx engine stdout")?;
    let io = Arc::new(EngineIo {
        stdin: Mutex::new(stdin),
        next_id: AtomicU64::new(1),
        waiters: Mutex::new(HashMap::new()),
        alive: AtomicBool::new(true),
    });
    let reader_io = io.clone();
    std::thread::Builder::new()
        .name("mlx-engine-stdout".into())
        .spawn(move || dispatch_engine_stdout(stdout, reader_io))
        .context("start MLX engine reader")?;
    Ok((child, io))
}

fn fail_waiters(io: &EngineIo) {
    io.alive.store(false, Ordering::Release);
    let waiters = std::mem::take(
        &mut *io
            .waiters
            .lock()
            .unwrap_or_else(|err| err.into_inner()),
    );
    if waiters.is_empty() {
        return;
    }
    tracing::error!(
        waiting = waiters.len(),
        "mlx engine stopped; failing the in-flight generation"
    );
    for (_, tx) in waiters {
        let _ = tx.send(json!({
            "ok": false,
            "error": "mlx engine stopped during generation",
        }));
    }
}

fn dispatch_engine_stdout(stdout: std::process::ChildStdout, io: Arc<EngineIo>) {
    let mut reader = BufReader::new(stdout);
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let Ok(value) = serde_json::from_str::<Value>(line.trim()) else {
            continue;
        };
        deliver(&io, value);
    }
    fail_waiters(&io);
}

impl Drop for MlxSidecar {
    fn drop(&mut self) {
        self.abort();
        if let Ok(mut child) = self.child.lock() {
            let _ = child.wait();
        }
    }
}

fn deliver(io: &EngineIo, value: Value) {
    let Some(id) = value.get("id").and_then(|v| v.as_u64()) else {
        return;
    };
    let tx = io
        .waiters
        .lock()
        .unwrap_or_else(|err| err.into_inner())
        .get(&id)
        .cloned();
    if let Some(tx) = tx {
        if tx.send(value).is_err() {
            io.waiters
                .lock()
                .unwrap_or_else(|err| err.into_inner())
                .remove(&id);
        }
    }
}


fn decode_b64_handoff(reply: &Value) -> Result<PrefillHandoff> {
    let b64 = reply
        .get("handoff_b64")
        .and_then(|v| v.as_str())
        .context("missing handoff_b64")?;
    let bytes = B64.decode(b64).context("decode handoff b64")?;
    PrefillHandoff::decode(&bytes)
}

pub fn is_mlx_package(path: &Path) -> bool {
    let dir = if path.is_file() {
        path.parent().unwrap_or(path)
    } else {
        path
    };
    dir.join("config.json").is_file()
        && std::fs::read_dir(dir)
            .ok()
            .map(|entries| {
                entries.filter_map(|e| e.ok()).any(|e| {
                    e.path()
                        .extension()
                        .and_then(|s| s.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
                })
            })
            .unwrap_or(false)
}

fn python_has_mlx(python: &Path) -> bool {
    Command::new(python)
        .args(["-c", "import numpy, mlx, mlx_lm"])
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn bundled_sidecar_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?.join("mlx-sidecar");
    dir.is_dir().then_some(dir)
}

fn bundled_python() -> Option<PathBuf> {
    let dir = bundled_sidecar_dir()?;
    for name in ["bin/python3", "bin/python"] {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// The sidecar folder holding `python` (`<root>/bin/python3`), when it is an aqd sidecar rather than a user's Python.
/// Sidecars bundled before the stamp existed still carry the engine.
fn sidecar_root(python: &Path) -> Option<PathBuf> {
    let root = python.parent()?.parent()?;
    let is_sidecar = root.join(SIDECAR_STAMP).is_file() || root.join("mlx_engine.py").is_file();
    is_sidecar.then(|| root.to_path_buf())
}

/// A macOS app bundle ships its sidecar with the matching aqd, signed. It is never rewritten.
fn inside_app_bundle(path: &Path) -> bool {
    let parts: Vec<String> = path
        .components()
        .map(|part| part.as_os_str().to_string_lossy().into_owned())
        .collect();
    parts
        .windows(2)
        .any(|pair| pair[0].ends_with(".app") && pair[1] == "Contents")
}

fn sidecar_is_current(root: &Path) -> bool {
    std::fs::read_to_string(root.join(SIDECAR_STAMP)).is_ok_and(|stamp| stamp == RUNTIME_REQUIREMENTS)
}

/// Bring a sidecar installed from older requirements up to this aqd's, in place.
///
/// A sidecar outlives aqd rebuilds (dev `target/`, an install.sh upgrade), so its packages fall behind when a pin
/// moves, e.g. Inkling's unreleased mlx-lm. pip reinstalls only what differs.
fn refresh_stale_sidecar(python: &Path) -> Result<()> {
    let Some(root) = sidecar_root(python) else {
        return Ok(());
    };
    if inside_app_bundle(&root) || sidecar_is_current(&root) {
        return Ok(());
    }
    // One aqd updates at a time; the others wait here and then find it current.
    let lock_path = root.join(".update.lock");
    let lock = std::fs::File::create(&lock_path)
        .with_context(|| format!("The MLX runtime at {} is out of date and not writable", root.display()))?;
    lock.lock()
        .with_context(|| format!("lock {}", lock_path.display()))?;
    if sidecar_is_current(&root) {
        return Ok(());
    }

    tracing::warn!(sidecar = %root.display(), "MLX runtime is out of date; updating its packages");
    let pending = root.join(".requirements-runtime.txt.pending");
    std::fs::write(&pending, RUNTIME_REQUIREMENTS)
        .with_context(|| format!("write {}", pending.display()))?;
    let pip = Command::new(python)
        .args(["-m", "pip", "install", "--disable-pip-version-check", "--no-input", "-r"])
        .arg(&pending)
        .env("PYTHONNOUSERSITE", "1")
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .stdin(Stdio::null())
        .output();
    let failure = match pip {
        Ok(output) if output.status.success() => None,
        Ok(output) => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let lines: Vec<&str> = stderr.lines().collect();
            Some(format!("{}\n{}", output.status, lines[lines.len().saturating_sub(20)..].join("\n")))
        }
        Err(err) => Some(format!("could not run pip: {err}")),
    };
    if let Some(reason) = failure {
        let _ = std::fs::remove_file(&pending);
        bail!(
            "Updating the MLX runtime at {} failed. Delete that folder and rebundle it \
             (scripts/bundle-mlx-sidecar.sh): {reason}",
            root.display()
        );
    }
    std::fs::rename(&pending, root.join(SIDECAR_STAMP))
        .with_context(|| format!("record the MLX runtime update in {}", root.display()))?;
    tracing::info!(sidecar = %root.display(), "MLX runtime updated");
    Ok(())
}

/// Write `contents` unless `dest` already holds exactly that, so a read-only sidecar that matches works as is.
fn sync_file(dest: &Path, contents: &str) -> std::io::Result<()> {
    if std::fs::read(dest).is_ok_and(|current| current == contents.as_bytes()) {
        return Ok(());
    }
    std::fs::write(dest, contents)
}

/// Write the embedded engine to `dest` and the modules it imports beside it.
fn write_embedded_engine(dest: &Path) -> Result<PathBuf> {
    let dir = dest
        .parent()
        .with_context(|| format!("{} has no folder", dest.display()))?;
    std::fs::create_dir_all(dir).ok();
    sync_file(dest, ENGINE_PY)
        .with_context(|| format!("write embedded mlx_engine.py to {}", dest.display()))?;
    for (name, contents) in ENGINE_MODULES {
        let module = dir.join(name);
        sync_file(&module, contents)
            .with_context(|| format!("write embedded {name} to {}", module.display()))?;
    }
    Ok(dest.to_path_buf())
}

/// The Python that runs the MLX engine (bundled beside aqd, or `AQD_MLX_PYTHON`); also used for machine probes.
/// A stale aqd sidecar is updated first.
pub fn mlx_python() -> Result<String> {
    if let Ok(explicit) = std::env::var("AQD_MLX_PYTHON") {
        let explicit = explicit.trim();
        if !explicit.is_empty() {
            refresh_stale_sidecar(Path::new(explicit))?;
            if python_has_mlx(Path::new(explicit)) {
                return Ok(explicit.to_string());
            }
            bail!("Python is missing numpy/mlx. Needs bundled mlx-sidecar python");
        }
    }

    if let Some(python) = bundled_python() {
        refresh_stale_sidecar(&python)?;
        if python_has_mlx(&python) {
            return Ok(python.display().to_string());
        }
        bail!("The MLX runtime is missing numpy/mlx. Needs bundled mlx-sidecar python");
    }

    let expected = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join("mlx-sidecar")))
        .map(|dir| dir.display().to_string())
        .unwrap_or_else(|| "mlx-sidecar beside aqd".into());
    bail!("No MLX runtime at {expected}")
}


/// The request's tools, tool_choice and parallel_tool_calls on a sidecar command (nothing when tools are off).
fn insert_tools(body: &mut Value, tools: &ToolCallParams) {
    if !tools.is_active() {
        return;
    }
    if let Some(tools_json) = tools.tools_json.as_deref() {
        if let Ok(value) = serde_json::from_str::<Value>(tools_json) {
            body["tools"] = value;
        }
    }
    if let Some(choice) = tools.tool_choice_json.as_deref() {
        if let Ok(value) = serde_json::from_str::<Value>(choice) {
            body["tool_choice"] = value;
        } else {
            body["tool_choice"] = json!(choice);
        }
    }
    body["parallel_tool_calls"] = json!(tools.parallel_tool_calls);
}

fn sampling_json(sampling: &SamplingParams) -> Value {
    let mut obj = json!({
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "top_k": sampling.top_k,
        "repeat_penalty": sampling.repeat_penalty,
        "frequency_penalty": sampling.frequency_penalty,
        "presence_penalty": sampling.presence_penalty,
    });
    if let Some(min_p) = sampling.min_p {
        obj["min_p"] = json!(min_p);
    }
    if let Some(seed) = sampling.seed {
        obj["seed"] = json!(seed);
    }
    obj
}

fn cache_export_from_reply(reply: &Value) -> Option<(Vec<u32>, Vec<u8>)> {
    let tokens = reply.get("cache_tokens").and_then(|v| v.as_array()).map(|arr| {
        arr.iter()
            .filter_map(|v| v.as_u64().map(|n| n as u32))
            .collect::<Vec<_>>()
    })?;
    let kv = reply
        .get("cache_kv_b64")
        .and_then(|v| v.as_str())
        .and_then(|s| B64.decode(s).ok())?;
    Some((tokens, kv))
}

fn mlx_reply_error(reply: &Value, fallback: &str) -> String {
    let err = reply
        .get("error")
        .and_then(|v| v.as_str())
        .unwrap_or(fallback);
    match reply.get("trace").and_then(|v| v.as_str()) {
        Some(trace) if !trace.trim().is_empty() => format!("{err}\n{trace}"),
        _ => err.to_string(),
    }
}

/// A folder of its own: the engine's modules sit beside it.
fn temp_engine_path() -> PathBuf {
    std::env::temp_dir().join("aqd-mlx-engine").join("mlx_engine.py")
}

fn live_engine_source() -> Option<PathBuf> {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("python/mlx_engine.py");
    manifest.is_file().then_some(manifest)
}

fn engine_dest() -> PathBuf {
    std::env::var("AQD_MLX_ENGINE")
        .ok()
        .map(PathBuf::from)
        .filter(|path| !path.as_os_str().is_empty())
        .or_else(|| bundled_sidecar_dir().map(|dir| dir.join("mlx_engine.py")))
        .unwrap_or_else(temp_engine_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    /// A sidecar whose `bin/python3` records its arguments and exits with `code`.
    fn fake_sidecar(code: i32) -> (tempfile::TempDir, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("mlx-sidecar");
        std::fs::create_dir_all(root.join("bin")).expect("bin");
        std::fs::write(root.join("mlx_engine.py"), "old engine").expect("engine");
        let python = root.join("bin/python3");
        let script = format!("#!/bin/sh\necho \"$@\" >> \"$(dirname \"$0\")/../pip-calls\"\nexit {code}\n");
        std::fs::write(&python, script).expect("python");
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o755)).expect("chmod");
        (dir, python)
    }

    fn pip_calls(python: &Path) -> usize {
        let log = python.parent().unwrap().parent().unwrap().join("pip-calls");
        std::fs::read_to_string(log).map(|s| s.lines().count()).unwrap_or(0)
    }

    #[test]
    fn stale_sidecar_is_updated_once_and_stamped() {
        let (_dir, python) = fake_sidecar(0);
        let root = sidecar_root(&python).expect("sidecar");
        refresh_stale_sidecar(&python).expect("refresh");
        assert_eq!(pip_calls(&python), 1);
        assert!(sidecar_is_current(&root));
        refresh_stale_sidecar(&python).expect("refresh again");
        assert_eq!(pip_calls(&python), 1, "a current sidecar is left alone");
    }

    #[test]
    fn failed_update_leaves_the_sidecar_stale() {
        let (_dir, python) = fake_sidecar(1);
        let root = sidecar_root(&python).expect("sidecar");
        std::fs::write(root.join(SIDECAR_STAMP), "mlx-lm==0.1\n").expect("old stamp");
        let err = refresh_stale_sidecar(&python).expect_err("pip failed");
        assert!(err.to_string().contains("Updating the MLX runtime"), "{err}");
        assert!(!sidecar_is_current(&root));
        assert!(!root.join(".requirements-runtime.txt.pending").exists());
    }

    #[test]
    fn user_python_and_app_bundles_are_never_updated() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(sidecar_root(&dir.path().join("venv/bin/python3")).is_none());
        assert!(inside_app_bundle(Path::new(
            "/Applications/Aquaduck.app/Contents/Resources/worker-lib-native/mlx-sidecar"
        )));
        assert!(!inside_app_bundle(Path::new("/Users/me/dev/aqd/target/release/mlx-sidecar")));
    }

    #[test]
    fn embedded_engine_brings_its_modules_and_skips_identical_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let engine = dir.path().join("mlx_engine.py");
        write_embedded_engine(&engine).expect("write");
        for (name, contents) in ENGINE_MODULES {
            assert_eq!(std::fs::read_to_string(dir.path().join(name)).expect(name), contents);
        }
        // Same content in a read-only folder (a translocated app bundle) still works.
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o555)).expect("chmod");
        let again = write_embedded_engine(&engine);
        std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).expect("chmod");
        again.expect("identical files need no write");
    }

    #[test]
    fn engine_exit_fails_the_waiting_generation() {
        let mut child = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .expect("sleep");
        let stdin = child.stdin.take().expect("stdin");
        let io = Arc::new(EngineIo {
            stdin: Mutex::new(stdin),
            next_id: AtomicU64::new(1),
            waiters: Mutex::new(HashMap::new()),
            alive: AtomicBool::new(true),
        });
        let (tx, rx) = mpsc::channel();
        io.waiters.lock().expect("waiters").insert(1, tx);
        fail_waiters(&io);
        let reply = rx
            .recv_timeout(Duration::from_secs(1))
            .expect("waiter should wake when the engine stops");
        assert_eq!(reply.get("ok").and_then(|v| v.as_bool()), Some(false));
        assert!(!io.alive.load(Ordering::Acquire));
        let _ = child.kill();
    }
}

fn engine_script_path() -> Result<PathBuf> {
    // Prefer the crate source so Python-only edits apply without a rebuild.
    // Refresh the sidecar copy so AQD_MLX_ENGINE cannot pin a stale script.
    if let Some(manifest) = live_engine_source() {
        let dest = engine_dest();
        if dest != manifest {
            let _ = std::fs::copy(&manifest, &dest);
            if let (Some(src_dir), Some(dest_dir)) = (manifest.parent(), dest.parent()) {
                for (name, _) in ENGINE_MODULES {
                    let _ = std::fs::copy(src_dir.join(name), dest_dir.join(name));
                }
            }
        }
        return Ok(manifest);
    }
    let dest = engine_dest();
    match write_embedded_engine(&dest) {
        Ok(path) => Ok(path),
        Err(_) if dest != temp_engine_path() => write_embedded_engine(&temp_engine_path()),
        Err(err) => Err(err),
    }
}
