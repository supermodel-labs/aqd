//! Layer package manifest parsing (`model-package.json` schema).

mod canonical_id;
mod catalog;
mod context_planning;
mod digest;
mod resolve;
mod shard;
mod speculative_pairings;
mod split;
mod stage_install;
mod weight_attestation;

use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub use canonical_id::{
    base_model_repo_url_metadata_key, canonical_model_id_from_download_source,
    canonical_model_id_from_hf_repo, family_from_download_source, family_from_hf_repo,
    first_hf_base_model_repo, is_hf_packaging_derivative, normalize_hf_repo_id,
    resolve_root_hf_base_model, resolve_root_hf_base_model_with_depth,
    HF_BASE_MODEL_CRAWL_MAX_DEPTH,
};
pub use catalog::{
    load_manifest_dir, load_manifest_paths, matching_package, merge_catalogs, package_engine,
    primary_package, validate_manifest, ModelCatalog,
};
pub use context_planning::{max_n_ctx_for_budget, max_n_ctx_for_budget_with_dtype, MIN_N_CTX};
pub use digest::{
    catalog_declares_weight_digest, enrich_manifest_integrity, expected_weight_sha256,
    inventory_looks_mlx, is_valid_sha256_hex, package_contains_digest, sha256_file,
    sync_shard_file_integrity,
};
pub use resolve::{
    package_root_for_weights, resolve_manifest, resolve_speculative_draft_path,
    sibling_manifest_path, speculative_draft_sibling_path, supports_layer_split,
    synthesize_from_inventory, synthesize_minimal, GgufProbeInput, ManifestSource, ResolvedManifest,
    MANIFEST_FILENAME,
};
pub use shard::{resolve_shard_for_layers, resolve_shard_path};
pub use speculative_pairings::{load_builtin_pairings, lookup_pairing, SpeculativePairing};
pub use split::{
    layer_shard_source_stem, midpoint_split_layer, midpoint_valid_split_layers,
    plan_midpoint_shards, plan_shards_at_layer, SplitPlan,
};
pub use stage_install::{
    find_package_shard, published_weight_path, shard_path_basename, stage_manifest_for_shard,
};
pub use weight_attestation::{
    attestation_hash, catalog_has_weight_samples, enrich_hybrid_manifest,
    enrich_layer_slice_shard_weight_samples, generate_weight_samples,
    generate_weight_samples_with_digest, read_file_chunk, weight_samples_are_valid,
    weight_samples_for_stage, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN,
};

/// `model-package.json` shard entry from `gguf-shard split` (layer-aligned, standalone load).
pub const SHARD_KIND_LAYER_SLICE: &str = "layer_slice";

/// Element dtype for llama.cpp KV cache (`type_k` / `type_v`).
///
/// aqd defaults to [`KvCacheDtype::Q8_0`] (KV8): ~half F16 memory with flash attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvCacheDtype {
    F16,
    /// ggml `Q8_0` (34 bytes / 32 elements).
    Q8_0,
    /// ggml `Q4_0` (18 bytes / 32 elements).
    Q4_0,
}

/// Runtime default: Q8_0 for both K and V (KV8).
pub const DEFAULT_KV_CACHE_DTYPE: KvCacheDtype = KvCacheDtype::Q8_0;

impl KvCacheDtype {
    /// ggml block layout as `(numerator, denominator)` bytes per element.
    pub fn bytes_per_element_frac(self) -> (u64, u64) {
        match self {
            Self::F16 => (2, 1),
            Self::Q8_0 => (34, 32),
            Self::Q4_0 => (18, 32),
        }
    }

    /// CLI / env token (`q8_0`, `q4_0`, `f16`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
        }
    }
}

impl std::fmt::Display for KvCacheDtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for KvCacheDtype {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8_0" | "q8" | "kv8" => Ok(Self::Q8_0),
            "q4_0" | "q4" | "kv4" => Ok(Self::Q4_0),
            "f16" | "fp16" => Ok(Self::F16),
            other => Err(format!(
                "unknown cache type '{other}'; expected q8_0, q4_0, or f16"
            )),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MoeLayerConfig {
    pub layer_index: u32,
    pub num_experts: u32,
    pub experts_per_token: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExpertShardRef {
    pub expert_index: u32,
    pub path: String,
    pub bytes: u64,
}

/// Classic speculative decoding with a small draft GGUF on the same worker (F2.5).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SpeculativeDraftConfig {
    /// Path relative to model package dir or absolute GGUF for the draft model.
    pub draft_model_path: String,
    /// Draft tokens proposed per verification round (default 4 in runtime).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_draft: Option<u32>,
    /// Draft context size; defaults to `min(target_n_ctx, 2048)` when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_n_ctx: Option<u32>,
    /// GPU layers for the draft model; defaults to the target worker setting when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_gpu_layers: Option<u32>,
}

/// Native MTP heads (same-GGUF speculative decode via llama.cpp `draft-mtp`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MtpConfig {
    /// When true, single-node workers run native MTP instead of a draft GGUF.
    #[serde(default)]
    pub enabled: bool,
    /// Optional companion draft GGUF when not using in-model MTP tensors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_model_path: Option<String>,
    /// Max draft tokens per window. Defaults to 2 (Qwen3.8 recipe). llama.cpp default is 3.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_max: Option<u32>,
}

/// A separate MTP head file shipped next to the layer shards (MLX packages: `mtp.safetensors` at the package root,
/// which the MLX engine loads for single-node MTP and, on the final split stage, for MTP across the pipe).
/// Downloads of the full package and of the final stage's slice fetch it; other stages do not need it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MtpHeadFile {
    /// Path relative to the package root.
    pub path: String,
    pub bytes: u64,
    /// Lowercase hex SHA-256 of the file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

/// Default file name of an MLX package's MTP head (see [`MtpHeadFile`]).
pub const MLX_MTP_HEAD_FILE: &str = "mtp.safetensors";

/// Full downloaded GGUF used for single-node workers (digest + package-level attestation).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceWeights {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelPackageManifest {
    pub model_id: String,
    pub family: String,
    pub total_bytes: u64,
    pub n_layers: u32,
    pub hidden_dim: u32,
    pub n_kv_heads: u32,
    /// Query heads. Used with `hidden_dim` when `head_dim` is unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_attn_heads: Option<u32>,
    /// Key head size (`attention.key_length`). Prefer this over `hidden_dim / n_kv_heads`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim: Option<u32>,
    /// Value head size (`attention.value_length`). Defaults to `head_dim`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_dim_v: Option<u32>,
    /// Global layer indices that keep a full-attention KV cache.
    /// Empty means every layer in the stage range (dense transformer).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kv_layers: Vec<u32>,
    /// KV elements (K + V) cached per token, indexed by global layer.
    ///
    /// Preferred over the scalar head fields: it is the only way to express
    /// architectures whose layers differ, such as gemma4, where sliding-window
    /// layers use a smaller head size and a larger KV head count than the
    /// full-attention layers. Layers that cache nothing are `0`. Empty means
    /// uniform geometry — fall back to the scalars and `kv_layers`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub kv_elems_per_layer: Vec<u32>,
    pub vocab_size: u32,
    #[serde(default)]
    pub shards: Vec<ShardRef>,
    #[serde(default)]
    pub valid_split_layers: Vec<u32>,
    #[serde(default)]
    pub moe_layers: Vec<MoeLayerConfig>,
    #[serde(default)]
    pub expert_shards: Vec<ExpertShardRef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub speculative_draft: Option<SpeculativeDraftConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp: Option<MtpConfig>,
    /// Separate MTP head file (MLX packages). Unrelated to `mtp.enabled`, which drives llama.cpp native MTP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_head: Option<MtpHeadFile>,
    /// Package layout version (`layer-package-v1` or `mlx-package-v1`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub package_format: Option<String>,
    /// Inference engine (`llama` default, `mlx` for Apple Silicon packages).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Random byte-range samples for live weight attestation challenges.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_samples: Vec<aqd_proto::WeightSample>,
    /// Full-model weights for single-node digest checks (split catalogs keep physical shards in `shards`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_weights: Option<SourceWeights>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardRef {
    pub path: String,
    pub layer_start: u32,
    pub layer_end: u32,
    pub bytes: u64,
    /// `layer_slice` (standalone stage GGUF) vs `storage_part` (llama multi-file split).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_kind: Option<String>,
    /// Lowercase hex SHA-256 of the GGUF bytes at `path`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Byte-range samples for weight attestation on this physical shard file.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weight_samples: Vec<aqd_proto::WeightSample>,
}

impl ModelPackageManifest {
    pub fn from_json_str(s: &str) -> Result<Self> {
        serde_json::from_str(s).context("parse model-package.json")
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let text = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("read {}", path.as_ref().display()))?;
        Self::from_json_str(&text)
    }

    pub fn is_moe(&self) -> bool {
        !self.moe_layers.is_empty()
    }

    pub fn openai_summary(&self) -> aqd_proto::ManifestSummary {
        aqd_proto::ManifestSummary {
            model_id: self.model_id.clone(),
            family: self.family.clone(),
            total_bytes: self.total_bytes,
            n_layers: self.n_layers,
            hidden_dim: self.hidden_dim,
            n_kv_heads: self.n_kv_heads,
            valid_split_layers: self.valid_split_layers.clone(),
            moe_layer_count: self.moe_layers.len(),
            shard_count: self.shards.len(),
        }
    }

    pub fn mtp_enabled(&self) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.enabled)
    }

    pub fn is_mlx(&self) -> bool {
        matches!(self.engine.as_deref(), Some("mlx"))
            || self.package_format.as_deref() == Some("mlx-package-v1")
    }

    /// MTP draft window size when [`Self::mtp_enabled`].
    pub fn mtp_n_max(&self) -> Option<u32> {
        self.mtp
            .as_ref()
            .filter(|m| m.enabled)
            .map(|m| m.n_max.unwrap_or(2).clamp(1, 8))
    }

    /// This manifest without weight samples (top-level and per shard), as a worker announces it to a
    /// coordinator for planning. Samples only serve weight attestation, which needs a trusted source anyway.
    pub fn without_weight_samples(&self) -> Self {
        let mut m = self.clone();
        m.weight_samples.clear();
        for shard in &mut m.shards {
            shard.weight_samples.clear();
        }
        m
    }

    pub fn default_split_layer(&self) -> u32 {
        if let Some(&layer) = self.valid_split_layers.first() {
            return layer;
        }
        self.n_layers / 2
    }

    /// Estimate KV cache bytes for `n_ctx` tokens on `layers_on_stage` layers.
    ///
    /// Uses the runtime default KV dtype ([`DEFAULT_KV_CACHE_DTYPE`] = Q8_0 / KV8).
    pub fn estimate_kv_bytes(&self, n_ctx: u32, layers_on_stage: u32) -> u64 {
        self.estimate_kv_bytes_with_dtype(n_ctx, layers_on_stage, DEFAULT_KV_CACHE_DTYPE)
    }

    /// KV elements per token across every layer, when per-layer geometry is known.
    pub fn kv_elems_per_token(&self) -> Option<u64> {
        (!self.kv_elems_per_layer.is_empty())
            .then(|| self.kv_elems_per_layer.iter().map(|e| u64::from(*e)).sum())
    }

    /// Estimate KV cache bytes for the layers in `[layer_start, layer_end]`.
    ///
    /// Sums per-layer geometry when the manifest carries it, so models whose
    /// layers differ (gemma4) and stages holding an uneven share of
    /// full-attention layers both come out right. Falls back to the uniform
    /// `n_kv_heads`/`head_dim` formula for manifests without it.
    pub fn estimate_kv_bytes_for_range(
        &self,
        layer_start: u32,
        layer_end: u32,
        n_ctx: u32,
        dtype: KvCacheDtype,
    ) -> u64 {
        if self.kv_elems_per_layer.is_empty() {
            let layers = self.kv_layer_count(layer_start, layer_end);
            return self.estimate_kv_bytes_with_dtype(n_ctx, layers, dtype);
        }
        let (num, den) = dtype.bytes_per_element_frac();
        let elems: u64 = self
            .kv_elems_per_layer
            .iter()
            .enumerate()
            .filter(|(layer, _)| {
                let layer = *layer as u32;
                layer >= layer_start && layer <= layer_end
            })
            .map(|(_, elems)| u64::from(*elems))
            .sum();
        u64::from(n_ctx) * elems * num / den
    }

    /// Estimate KV cache bytes for an explicit cache element dtype.
    ///
    /// Takes a layer *count*, so it cannot see which layers a stage holds.
    /// Prefer [`Self::estimate_kv_bytes_for_range`] when the range is known.
    pub fn estimate_kv_bytes_with_dtype(
        &self,
        n_ctx: u32,
        layers_on_stage: u32,
        dtype: KvCacheDtype,
    ) -> u64 {
        let head_k = self.kv_head_dim_k();
        let head_v = self.kv_head_dim_v();
        let (num, den) = dtype.bytes_per_element_frac();
        // K + V: n_ctx × kv_layers × n_kv_heads × (head_k + head_v) × bytes/elem
        u64::from(n_ctx)
            * u64::from(layers_on_stage)
            * u64::from(self.n_kv_heads.max(1))
            * (u64::from(head_k) + u64::from(head_v))
            * num
            / den
    }

    /// K head size. Old packages without `head_dim` keep `hidden_dim / n_kv_heads`.
    pub fn kv_head_dim_k(&self) -> u32 {
        if let Some(dim) = self.head_dim.filter(|d| *d > 0) {
            return dim;
        }
        if let Some(n_q) = self.n_attn_heads.filter(|n| *n > 0) {
            return (self.hidden_dim / n_q).max(1);
        }
        (self.hidden_dim / self.n_kv_heads.max(1)).max(1)
    }

    pub fn kv_head_dim_v(&self) -> u32 {
        self.head_dim_v
            .filter(|d| *d > 0)
            .unwrap_or_else(|| self.kv_head_dim_k())
    }

    /// Layers in `[layer_start, layer_end]` that keep a full-attention KV cache.
    pub fn kv_layer_count(&self, layer_start: u32, layer_end: u32) -> u32 {
        let span = layer_end.saturating_sub(layer_start).saturating_add(1);
        if self.kv_layers.is_empty() {
            return span;
        }
        self.kv_layers
            .iter()
            .filter(|layer| **layer >= layer_start && **layer <= layer_end)
            .count() as u32
    }

    pub fn estimate_weight_bytes(&self, layer_start: u32, layer_end: u32) -> u64 {
        if self.n_layers == 0 {
            return self.total_bytes;
        }
        let count = layer_end.saturating_sub(layer_start) + 1;
        self.total_bytes * u64::from(count) / u64::from(self.n_layers)
    }

    pub fn shard_covering_layers(&self, layer_start: u32, layer_end: u32) -> Option<&ShardRef> {
        self.shards.iter().find(|s| {
            s.layer_start == layer_start
                && s.layer_end == layer_end
                && s.shard_kind.as_deref() == Some(SHARD_KIND_LAYER_SLICE)
                && s.bytes > 0
        })
    }

    pub fn required_bytes_for_stage(&self, layer_start: u32, layer_end: u32, n_ctx: u32) -> u64 {
        self.required_bytes_for_stage_with_dtype(
            layer_start,
            layer_end,
            n_ctx,
            DEFAULT_KV_CACHE_DTYPE,
        )
    }

    pub fn required_bytes_for_stage_with_dtype(
        &self,
        layer_start: u32,
        layer_end: u32,
        n_ctx: u32,
        dtype: KvCacheDtype,
    ) -> u64 {
        let weights = if let Some(shard) = self.shard_covering_layers(layer_start, layer_end) {
            shard.bytes
        } else {
            self.estimate_weight_bytes(layer_start, layer_end)
        };
        let kv = self.estimate_kv_bytes_for_range(layer_start, layer_end, n_ctx, dtype);
        ((weights + kv) as f64 * 1.12) as u64
    }

    pub fn required_bytes_for_experts(&self, expert_start: u32, expert_end: u32) -> u64 {
        if self.expert_shards.is_empty() {
            return self.total_bytes;
        }
        let count = expert_end.saturating_sub(expert_start) + 1;
        let per_expert = self
            .expert_shards
            .first()
            .map(|s| s.bytes)
            .unwrap_or(self.total_bytes);
        per_expert * u64::from(count)
    }

    pub fn required_bytes_single_node(&self, n_ctx: u32) -> u64 {
        self.required_bytes_for_stage(0, self.n_layers.saturating_sub(1), n_ctx)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn mtp_head_round_trips_and_stays_optional() {
        let base = r#"{"model_id":"m","family":"f","total_bytes":1,"n_layers":1,"hidden_dim":1,"n_kv_heads":1,"vocab_size":1}"#;
        let m = ModelPackageManifest::from_json_str(base).unwrap();
        assert!(m.mtp_head.is_none());
        assert!(!serde_json::to_string(&m).unwrap().contains("mtp_head"));
        let with = base.replace('}', r#","mtp_head":{"path":"mtp.safetensors","bytes":3,"sha256":"ab"}}"#);
        let m = ModelPackageManifest::from_json_str(&with).unwrap();
        let h = m.mtp_head.as_ref().unwrap();
        assert_eq!((h.path.as_str(), h.bytes, h.sha256.as_deref()), (MLX_MTP_HEAD_FILE, 3, Some("ab")));
        assert!(!m.mtp_enabled(), "an MTP head file does not enable llama.cpp native MTP");
        let back = ModelPackageManifest::from_json_str(&serde_json::to_string(&m).unwrap()).unwrap();
        assert_eq!(back.mtp_head, m.mtp_head);
    }

    use super::*;

    #[test]
    fn parse_example_manifest() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let m = ModelPackageManifest::from_json_str(json).unwrap();
        assert_eq!(m.model_id, "qwen2.5-0.5b-instruct-q4_k_m");
        assert!(m.n_layers > 0);
    }

    #[test]
    fn estimate_kv_bytes_defaults_to_q8() {
        let m = ModelPackageManifest {
            model_id: "t".into(),
            family: String::new(),
            total_bytes: 1,
            n_layers: 32,
            hidden_dim: 4096,
            n_kv_heads: 4,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 1,
            shards: vec![],
            valid_split_layers: vec![],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: None,
            engine: None,
            weight_samples: vec![],
            source_weights: None,
        };
        // Legacy packages: head_dim = hidden / n_kv_heads
        // n_ctx=1: layers × n_kv_heads × head_dim × 2 × (34/32)
        assert_eq!(m.estimate_kv_bytes(1, 32), 278_528);
        assert_eq!(
            m.estimate_kv_bytes_with_dtype(1, 32, KvCacheDtype::F16),
            524_288
        );
    }

    #[test]
    fn estimate_kv_bytes_uses_gqa_head_dim() {
        let mut m = ModelPackageManifest {
            model_id: "t".into(),
            family: String::new(),
            total_bytes: 1,
            n_layers: 32,
            hidden_dim: 4096,
            n_kv_heads: 4,
            n_attn_heads: Some(32),
            head_dim: Some(128),
            head_dim_v: Some(128),
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 1,
            shards: vec![],
            valid_split_layers: vec![],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: None,
            engine: None,
            weight_samples: vec![],
            source_weights: None,
        };
        // n_ctx=1 Q8: 32 × 4 × (128+128) × 34/32
        assert_eq!(m.estimate_kv_bytes(1, 32), 34_816);
        m.kv_layers = vec![3, 7, 11, 15, 19, 23, 27, 31];
        assert_eq!(m.kv_layer_count(0, 31), 8);
        assert_eq!(m.kv_layer_count(0, 15), 4);
        let need_all = m.required_bytes_for_stage_with_dtype(0, 31, 1, KvCacheDtype::Q8_0);
        m.kv_layers.clear();
        let need_dense = m.required_bytes_for_stage_with_dtype(0, 31, 1, KvCacheDtype::Q8_0);
        assert!(need_all < need_dense);
    }

    /// gemma4: 25 sliding-window layers at 4096 elems, 5 full-attention at 2048.
    /// The split at 15 leaves 2 full-attention layers below and 3 above, so the
    /// stages must not be assumed equal.
    #[test]
    fn per_layer_geometry_beats_uniform_scalars() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.n_layers = 30;
        m.n_kv_heads = 8;
        m.head_dim = Some(512);
        m.head_dim_v = Some(512);
        m.kv_elems_per_layer = (0..30)
            .map(|l| if (l + 1) % 6 == 0 { 2048 } else { 4096 })
            .collect();

        assert_eq!(m.kv_elems_per_token(), Some(112_640));
        assert_eq!(
            m.estimate_kv_bytes_for_range(0, 29, 1, KvCacheDtype::F16),
            225_280
        );
        // The uniform formula assumes every layer is the widest shape.
        assert_eq!(
            m.estimate_kv_bytes_with_dtype(1, 30, KvCacheDtype::F16),
            491_520
        );

        // Stage 0 holds layers 5 and 11; stage 1 holds 17, 23 and 29.
        let stage0 = m.estimate_kv_bytes_for_range(0, 14, 1, KvCacheDtype::F16);
        let stage1 = m.estimate_kv_bytes_for_range(15, 29, 1, KvCacheDtype::F16);
        // 13 sliding-window + 2 full-attention vs 12 + 3.
        assert_eq!(stage0, 114_688);
        assert_eq!(stage1, 110_592);
        assert_eq!(stage0 + stage1, 225_280);
    }

    #[test]
    fn range_estimate_falls_back_without_per_layer_geometry() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.kv_elems_per_layer.clear();
        m.kv_layers = vec![3, 7];
        assert_eq!(m.kv_elems_per_token(), None);
        assert_eq!(
            m.estimate_kv_bytes_for_range(0, 7, 8, KvCacheDtype::F16),
            m.estimate_kv_bytes_with_dtype(8, 2, KvCacheDtype::F16)
        );
    }

    #[test]
    fn kv_elems_per_layer_survives_roundtrip() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.kv_elems_per_layer = vec![4096, 2048];
        let value = serde_json::to_value(&m).unwrap();
        assert_eq!(value["kv_elems_per_layer"], serde_json::json!([4096, 2048]));
        let parsed: ModelPackageManifest = serde_json::from_value(value).unwrap();
        assert_eq!(parsed.kv_elems_per_layer, vec![4096, 2048]);

        // Absent in older manifests, and omitted again when empty.
        m.kv_elems_per_layer.clear();
        let value = serde_json::to_value(&m).unwrap();
        assert!(value.get("kv_elems_per_layer").is_none());
    }

    #[test]
    fn kv_cache_dtype_parses_cli_tokens() {
        assert_eq!("q8_0".parse::<KvCacheDtype>().unwrap(), KvCacheDtype::Q8_0);
        assert_eq!("kv8".parse::<KvCacheDtype>().unwrap(), KvCacheDtype::Q8_0);
        assert_eq!("q4_0".parse::<KvCacheDtype>().unwrap(), KvCacheDtype::Q4_0);
        assert_eq!("f16".parse::<KvCacheDtype>().unwrap(), KvCacheDtype::F16);
        assert!("bf16".parse::<KvCacheDtype>().is_err());
    }

    #[test]
    fn mtp_roundtrips_on_clone_and_serialize() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.mtp = Some(MtpConfig {
            enabled: true,
            draft_model_path: None,
            n_max: Some(4),
        });
        let cloned = m.clone();
        let value = serde_json::to_value(&cloned).unwrap();
        assert_eq!(value["mtp"]["enabled"], true);
        assert_eq!(value["mtp"]["n_max"], 4);
        let parsed: ModelPackageManifest = serde_json::from_value(value).unwrap();
        assert_eq!(parsed.mtp, m.mtp);
    }
}
