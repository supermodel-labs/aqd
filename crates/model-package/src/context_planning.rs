//! Context size selection from memory budget.

use crate::ModelPackageManifest;

/// Minimum context llama.cpp accepts (matches runtime clamp).
pub const MIN_N_CTX: u32 = 512;

/// Standard context sizes tried for auto-ctx (largest first).
const N_CTX_CANDIDATES: &[u32] = &[
    131_072, 65_536, 32_768, 16_384, 8192, 4096, 2048, 1024, MIN_N_CTX,
];

/// Largest `n_ctx` where stage load (weights + KV + headroom) plus `extra_bytes` fits in `budget_bytes`.
pub fn max_n_ctx_for_budget(
    manifest: &ModelPackageManifest,
    layer_start: u32,
    layer_end: u32,
    budget_bytes: u64,
    extra_bytes: u64,
) -> u32 {
    max_n_ctx_for_budget_with_dtype(
        manifest,
        layer_start,
        layer_end,
        budget_bytes,
        extra_bytes,
        crate::DEFAULT_KV_CACHE_DTYPE,
    )
}

/// Like [`max_n_ctx_for_budget`] but plans KV for an explicit cache dtype.
pub fn max_n_ctx_for_budget_with_dtype(
    manifest: &ModelPackageManifest,
    layer_start: u32,
    layer_end: u32,
    budget_bytes: u64,
    extra_bytes: u64,
    dtype: crate::KvCacheDtype,
) -> u32 {
    for &n_ctx in N_CTX_CANDIDATES {
        let need =
            manifest.required_bytes_for_stage_with_dtype(layer_start, layer_end, n_ctx, dtype);
        if need.saturating_add(extra_bytes) <= budget_bytes {
            return n_ctx.max(MIN_N_CTX);
        }
    }
    MIN_N_CTX
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ShardRef;

    fn sample_manifest() -> ModelPackageManifest {
        ModelPackageManifest {
            model_id: "test".into(),
            family: String::new(),
            total_bytes: 4_000_000_000,
            n_layers: 32,
            hidden_dim: 4096,
            n_kv_heads: 8,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 32000,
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
        }
    }

    #[test]
    fn auto_ctx_scales_with_budget() {
        let m = sample_manifest();
        let small = max_n_ctx_for_budget(&m, 0, 31, 6_000_000_000, 0);
        let large = max_n_ctx_for_budget(&m, 0, 31, 60_000_000_000, 0);
        assert!(large >= small);
        assert!(small >= MIN_N_CTX);
    }

    #[test]
    fn auto_ctx_respects_extra_bytes() {
        let m = sample_manifest();
        let without = max_n_ctx_for_budget(&m, 0, 31, 12_000_000_000, 0);
        let with_draft = max_n_ctx_for_budget(&m, 0, 31, 12_000_000_000, 2_000_000_000);
        assert!(with_draft <= without);
    }

    #[test]
    fn auto_ctx_uses_shard_bytes_when_present() {
        let mut m = sample_manifest();
        m.shards.push(ShardRef {
            path: "shard-0.gguf".into(),
            bytes: 2_000_000_000,
            layer_start: 0,
            layer_end: 15,
            shard_kind: Some(crate::SHARD_KIND_LAYER_SLICE.into()),
            sha256: None,
            weight_samples: Vec::new(),
        });
        let n_ctx = max_n_ctx_for_budget(&m, 0, 15, 20_000_000_000, 0);
        assert!(n_ctx >= 4096);
    }
}
