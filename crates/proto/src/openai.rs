//! OpenAI-compatible `/v1/models` list types shared by gateway and local worker HTTP.

use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct ModelCapabilities {
    pub split: bool,
    pub moe: bool,
    pub max_context: u32,
    /// `single_node`, `layer_split`, `moe`, or `inventory` (heartbeat-only, no catalog entry).
    pub fit: String,
    /// Workers currently advertising this model with a fresh heartbeat.
    pub workers_online: u32,
    /// Online workers serving complete weights (no `pipeline_stage`).
    pub workers_online_full: u32,
    /// Online workers per pipeline stage (`"0"`, `"1"`, …) for split assignment.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub workers_online_by_stage: BTreeMap<String, u32>,
}

impl ModelCapabilities {
    /// One in-process full-model worker (`--local-listen` cannot serve a shard).
    pub fn local_full(split: bool, moe: bool, max_context: u32) -> Self {
        Self {
            split,
            moe,
            max_context,
            fit: if moe {
                "moe".into()
            } else if split {
                "layer_split".into()
            } else {
                "single_node".into()
            },
            workers_online: 1,
            workers_online_full: 1,
            workers_online_by_stage: BTreeMap::new(),
        }
    }
}

/// `owned_by` on every `/v1/models` entry: served by the open `aqd` stack.
pub const OWNED_BY: &str = "aqd";

#[derive(Debug, Clone, Serialize)]
pub struct ModelListEntry {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<ModelCapabilities>,
    /// Host package (`gguf` or `mlx`). Same `id` can be served as either.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
}

impl ModelListEntry {
    pub fn new(id: impl Into<String>, capabilities: ModelCapabilities) -> Self {
        Self {
            id: id.into(),
            object: "model",
            owned_by: OWNED_BY,
            capabilities: Some(capabilities),
            format: None,
        }
    }

    pub fn with_format(mut self, format: impl Into<String>) -> Self {
        self.format = Some(format.into());
        self
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelListResponse {
    pub object: &'static str,
    pub data: Vec<ModelListEntry>,
}

impl ModelListResponse {
    pub fn new(data: Vec<ModelListEntry>) -> Self {
        Self {
            object: "list",
            data,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ManifestSummary {
    pub model_id: String,
    pub family: String,
    pub total_bytes: u64,
    pub n_layers: u32,
    pub hidden_dim: u32,
    pub n_kv_heads: u32,
    pub valid_split_layers: Vec<u32>,
    pub moe_layer_count: usize,
    pub shard_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelDetailResponse {
    pub id: String,
    pub object: &'static str,
    pub owned_by: &'static str,
    pub capabilities: ModelCapabilities,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub manifest_summary: Option<ManifestSummary>,
}

impl ModelDetailResponse {
    pub fn new(
        id: impl Into<String>,
        capabilities: ModelCapabilities,
        manifest: Option<serde_json::Value>,
        manifest_summary: Option<ManifestSummary>,
    ) -> Self {
        Self {
            id: id.into(),
            object: "model",
            owned_by: OWNED_BY,
            capabilities,
            manifest,
            manifest_summary,
        }
    }
}
