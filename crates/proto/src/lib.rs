//! Shared protocol types for the aqd inference network.

mod anthropic;
mod openai;
mod reasoning;
mod sampling;
pub mod usage;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

pub use anthropic::{
    anthropic_error_body, anthropic_message_id, anthropic_message_response, AnthropicSseEvent,
    AnthropicStreamEncoder, AnthropicStreamInput, MessagesRequest, ResponseShape,
};
pub use openai::{
    ManifestSummary, ModelCapabilities, ModelDetailResponse, ModelListEntry, ModelListResponse,
};
pub use reasoning::{
    think_prefill, JobCompletion, OutputChunk, ReasoningConfig, ReasoningEffort, ReasoningOptions,
    StreamDelta,
};
pub use sampling::{ParsedAssistantMessage, SamplingParams, ToolCallParams};

pub const PROTOCOL_VERSION: u32 = 4;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageAssignment {
    pub worker_id: Uuid,
    pub layer_start: u32,
    pub layer_end: u32,
    #[serde(default)]
    pub expert_start: Option<u32>,
    #[serde(default)]
    pub expert_end: Option<u32>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PlanKind {
    SingleNode,
    LayerSplit,
    MoeSplit,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobEnvelope {
    pub protocol_version: u32,
    pub job_id: Uuid,
    pub network_id: Uuid,
    pub model_id: String,
    pub plan_kind: PlanKind,
    pub stages: Vec<StageAssignment>,
    pub prompt_hash: String,
    pub max_tokens: u32,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    pub gateway_key_id: String,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Prior-turn thinking text. Chat templates that understand it keep it out of visible content.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
}

impl ChatMessage {
    pub fn user_text(content: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(Value::String(content.into())),
            tool_calls: None,
            tool_call_id: None,
            name: None,
            reasoning_content: None,
        }
    }

    pub fn content_len(&self) -> usize {
        let content = match &self.content {
            None | Some(Value::Null) => 0,
            Some(Value::String(s)) => s.len(),
            Some(other) => other.to_string().len(),
        };
        content + self.reasoning_content.as_ref().map_or(0, String::len)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InferenceRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
    pub stream: Option<bool>,
    /// Agent session pin (body extension). Gateway also accepts `X-Session-Id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// Optional worker KV cache key override (defaults to `session_id` when set).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    /// OpenAI `reasoning` object (enabled, effort, max_tokens, exclude).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    /// OpenAI `reasoning_effort` (`none`, `low`, `medium`, `high`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Qwen-style thinking toggle (also accepts `enable_reasoning` via alias).
    /// Omitted: follow the chat template default (Qwen/GLM on, Gemma off).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "enable_reasoning"
    )]
    pub enable_thinking: Option<bool>,
    /// Split think markup into `reasoning_content`. Defaults on when omitted.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_reasoning: Option<bool>,
    /// Token budget for thinking blocks (`0` disables thinking).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    /// Extra chat template kwargs merged into llama.cpp template rendering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// OpenAI-compatible sampling (llama.cpp-backed).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    /// OpenAI `tools` array.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WireDtype {
    F16,
    F32,
}

/// Signed wire graph edge for one activation hop in a job.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WireEdge {
    pub from_stage: u32,
    pub to_stage: u32,
    pub sender_worker_id: Uuid,
    pub receiver_worker_id: Uuid,
    pub sender_iroh_id: String,
    pub receiver_iroh_id: String,
    /// Gateway-signed token authorizing this edge for `job_id`.
    pub wire_auth: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageWireConfig {
    pub downstream_addr: Option<String>,
    pub upstream_addr: Option<String>,
    pub hidden_dim: u32,
    pub prefill_chunk_tokens: u32,
    pub is_final_stage: bool,
    #[serde(default)]
    pub upstream_worker_id: Option<Uuid>,
    #[serde(default)]
    pub downstream_worker_id: Option<Uuid>,
    #[serde(default)]
    pub wire_auth: Option<String>,
    #[serde(default)]
    pub wire_edges: Vec<WireEdge>,
    /// How far the immediate downstream stage can skip prefill (from its StageReady).
    #[serde(default)]
    pub downstream_cached_prefix: u32,
}

impl Default for StageWireConfig {
    fn default() -> Self {
        Self {
            downstream_addr: None,
            upstream_addr: None,
            hidden_dim: 0,
            prefill_chunk_tokens: 64,
            is_final_stage: false,
            upstream_worker_id: None,
            downstream_worker_id: None,
            wire_auth: None,
            wire_edges: Vec::new(),
            downstream_cached_prefix: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerTask {
    pub envelope: JobEnvelope,
    pub messages: Vec<ChatMessage>,
    pub stage_index: u32,
    #[serde(default)]
    pub wire: Option<StageWireConfig>,
    /// When true, worker emits `TokenChunk` per piece before `done`.
    #[serde(default)]
    pub stream: bool,
    /// Session affinity / KV cache scope (gateway → worker).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<ReasoningEffort>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "enable_reasoning"
    )]
    pub enable_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extract_reasoning: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking_budget: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tools: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActivationFrame {
    pub job_id: Uuid,
    pub from_stage: u32,
    pub to_stage: u32,
    pub seq_pos: u32,
    pub dtype: WireDtype,
    #[serde(with = "serde_bytes")]
    pub payload: Vec<u8>,
    pub done: bool,
    #[serde(default)]
    pub wire_auth: String,
    /// When set, upstream stage sends the decode boundary response to this Iroh listen token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_addr: Option<String>,
    /// Iroh listen token of the stage that produced this frame (for decode coordination).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sender_listen_addr: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageReady {
    pub job_id: Uuid,
    pub stage_index: u32,
    pub worker_id: Uuid,
    pub listen_addr: String,
    pub worker_public_key: String,
    /// Tokens covered by this stage's local session KV cache for the job prompt.
    /// Upstream stages may only skip wire prefill through this prefix.
    #[serde(default)]
    pub cached_prefix_tokens: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenChunk {
    pub job_id: Uuid,
    pub stage_index: u32,
    /// Assistant visible content delta.
    #[serde(default)]
    pub token: String,
    /// Reasoning/thinking delta when response parsing is enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parsed: Option<ParsedAssistantMessage>,
    pub done: bool,
    /// Sampler token IDs accepted for this completion (model vocab). Present on `done`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u32>,
    /// Prompt token IDs from this model's tokenizer. Present on `done` when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u32>,
}

/// Worker heartbeat while prompt prefill is in progress (no decode tokens yet).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct PrefillProgress {
    pub job_id: Uuid,
    pub stage_index: u32,
    /// Prompt tokens processed so far (monotonic within a job stage).
    pub tokens_prefilled: u32,
    /// Total prompt tokens for this stage when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_total: Option<u32>,
}

/// Worker reports unrecoverable job failure (gateway aborts waiters immediately).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct JobFailed {
    pub job_id: Uuid,
    pub stage_index: u32,
    pub worker_id: Uuid,
    pub error: String,
    /// Decode tokens already emitted before failure (for partial accounting).
    #[serde(default)]
    pub decode_tokens: u32,
}

/// Worker reports stage compute finished (gateway emits accounting).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageComplete {
    pub job_id: Uuid,
    pub stage_index: u32,
    pub worker_id: Uuid,
    pub prefill_tokens_equiv: u32,
    pub decode_tokens: u32,
    pub activation_bytes_out: u64,
    pub wall_ms: u64,
    /// Worker-local ms from task start to first generated output token.
    #[serde(default)]
    pub ttft_ms: Option<u64>,
    #[serde(default)]
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelInventoryEntry {
    pub model_id: String,
    pub bytes_loaded: u64,
    #[serde(default)]
    pub layer_start: Option<u32>,
    #[serde(default)]
    pub layer_end: Option<u32>,
    #[serde(default)]
    pub expert_start: Option<u32>,
    #[serde(default)]
    pub expert_end: Option<u32>,
    #[serde(default)]
    pub n_layers: Option<u32>,
    #[serde(default)]
    pub hidden_dim: Option<u32>,
    #[serde(default)]
    pub n_kv_heads: Option<u32>,
    #[serde(default)]
    pub gguf_path: Option<String>,
    #[serde(default)]
    pub shard_path: Option<String>,
    /// Lowercase hex SHA-256 of the loaded GGUF shard bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_sha256: Option<String>,
}

/// Fixed-offset byte range digest for live weight attestation.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightSample {
    pub offset: u64,
    pub len: u32,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightChallenge {
    pub challenge_id: Uuid,
    pub model_id: String,
    pub offset: u64,
    pub len: u32,
    pub nonce: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightChallengeResponse {
    pub challenge_id: Uuid,
    pub worker_id: Uuid,
    pub network_id: Uuid,
    pub model_id: String,
    pub offset: u64,
    pub len: u32,
    pub chunk_sha256: String,
    pub attestation_hash: String,
    #[serde(with = "serde_bytes")]
    pub chunk: Vec<u8>,
    pub signature: String,
}

/// Worker → gateway, sent right after `Hello` on every control connection: the `model-package.json` this
/// worker serves `model_id` from, so the gateway can plan splits without a hub-side catalog, or why there is
/// none. Weight samples are left out (planning does not use them). Signed with the worker identity key and carrying
/// the public key, like heartbeats, so it verifies before the first heartbeat arrives.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ModelManifestAnnounce {
    pub worker_id: Uuid,
    pub network_id: Uuid,
    pub worker_public_key: String,
    pub model_id: String,
    /// `ModelPackageManifest` as JSON (this crate cannot name that type). `None` when the worker has none.
    pub manifest_json: Option<String>,
    /// Why there is no manifest (e.g. no `model-package.json` beside the weights). The worker still serves the
    /// model on its own; it just cannot take part in a split.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_reason: Option<String>,
    pub signature: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WorkerHeartbeat {
    pub worker_id: Uuid,
    pub network_id: Uuid,
    pub hostname: String,
    pub available_bytes: u64,
    pub backend: String,
    pub model_inventory: Vec<ModelInventoryEntry>,
    pub sent_at: DateTime<Utc>,
    #[serde(default = "default_n_ctx_max")]
    pub n_ctx_max: u32,
    #[serde(default)]
    pub listen_addr: Option<String>,
    #[serde(default)]
    pub rtt_ms: Option<u32>,
    /// Set when the worker joined with `--split` (only accepts that pipeline stage).
    #[serde(default)]
    pub pipeline_stage: Option<u32>,
    pub worker_public_key: String,
    #[serde(default)]
    pub iroh_endpoint_id: String,
    #[serde(default)]
    pub signature: String,
}

fn default_n_ctx_max() -> u32 {
    4096
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnrollmentRequest {
    pub token: String,
    pub hostname: String,
    pub worker_public_key: String,
    #[serde(default)]
    pub iroh_endpoint_id: String,
    /// Same as worker CLI `--split` when enrolling for layer-split tests.
    #[serde(default)]
    pub pipeline_stage: Option<u32>,
    /// KV cache element dtype for this join (`q8_0`, `q4_0`, `f16`). Fixed for the process;
    /// omitted by older workers → gateway defaults to `q8_0`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EnrollmentResponse {
    pub network_id: Uuid,
    pub worker_id: Uuid,
    pub control_addr: String,
    /// Ed25519 public key (base64) for verifying signed jobs from the gateway.
    pub gateway_public_key: String,
    /// Hex id of `gateway_public_key` (same as gateway job envelope `gateway_key_id`).
    pub gateway_key_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ControlHello {
    pub worker_id: Uuid,
    pub network_id: Uuid,
    pub worker_public_key: String,
    pub iroh_endpoint_id: String,
}

/// Gateway tells a connected worker its enroll record is missing (e.g. after
/// gateway restart wiped in-memory `registered`). Worker should re-POST `/v1/enroll`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReenrollRequired {
    pub reason: String,
}

/// Worker ↔ gateway control plane messages (Iroh bi-stream).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ControlMessage {
    Hello {
        hello: ControlHello,
    },
    Heartbeat {
        heartbeat: WorkerHeartbeat,
    },
    Task {
        task: WorkerTask,
    },
    StageReady {
        ready: StageReady,
    },
    TokenChunk {
        chunk: TokenChunk,
    },
    PrefillProgress {
        progress: PrefillProgress,
    },
    StageComplete {
        complete: StageComplete,
    },
    JobFailed {
        failed: JobFailed,
    },
    WeightChallenge {
        challenge: WeightChallenge,
    },
    WeightChallengeResponse {
        response: WeightChallengeResponse,
    },
    ReenrollRequired {
        reenroll: ReenrollRequired,
    },
    /// Gateway → worker: stop generating for this job (client abort / disconnect).
    CancelJob {
        job_id: Uuid,
    },
    /// Worker → gateway, right after `Hello`: the package manifest of the model it serves.
    ModelManifest {
        announce: ModelManifestAnnounce,
    },
}

mod serde_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        let bytes: Vec<u8> = Deserialize::deserialize(deserializer)?;
        Ok(bytes)
    }
}
