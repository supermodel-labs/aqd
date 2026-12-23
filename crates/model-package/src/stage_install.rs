//! Install a published hybrid `model-package.json` beside a local worker GGUF
//! (full `source_weights` file or a layer-slice shard).

use crate::{ModelPackageManifest, ShardRef};

/// Basename of a shard path (POSIX or Windows separators).
pub fn shard_path_basename(path: &str) -> &str {
    path.rsplit(['/', '\\'])
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or(path)
}

/// Find the published shard entry whose path basename matches `local_filename`.
pub fn find_package_shard<'a>(
    package: &'a ModelPackageManifest,
    local_filename: &str,
) -> Option<&'a ShardRef> {
    let want = shard_path_basename(local_filename);
    package
        .shards
        .iter()
        .find(|shard| shard_path_basename(&shard.path) == want)
}

/// Published path in the package for this local file: a layer shard, or `source_weights`.
pub fn published_weight_path<'a>(
    package: &'a ModelPackageManifest,
    local_filename: &str,
) -> Option<&'a str> {
    if let Some(shard) = find_package_shard(package, local_filename) {
        return Some(shard.path.as_str());
    }
    let source = package.source_weights.as_ref()?;
    let want = shard_path_basename(local_filename);
    (shard_path_basename(&source.path) == want).then_some(source.path.as_str())
}

/// Keep the published hybrid package as the single source of truth for a worker install.
///
/// Returns the full package (shards, `source_weights`, digests, weight samples) when
/// `local_path` matches a published shard or `source_weights` by basename. Workers still
/// download only their GGUF; the rest of the metadata stays in the manifest so every
/// machine shares the same file.
pub fn stage_manifest_for_shard(
    package: &ModelPackageManifest,
    local_path: &str,
) -> Option<ModelPackageManifest> {
    published_weight_path(package, local_path)?;
    Some(package.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SHARD_KIND_LAYER_SLICE;
    use aqd_proto::WeightSample;

    fn sample_package() -> ModelPackageManifest {
        ModelPackageManifest {
            model_id: "zai-org/glm-4.7-flash".into(),
            family: "zai-org".into(),
            total_bytes: 20_000_000_000,
            n_layers: 47,
            hidden_dim: 2048,
            n_kv_heads: 1,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 0,
            shards: vec![
                ShardRef {
                    path: "GLM-4.7-Flash-Q4_K_M-layers-0-4.gguf".into(),
                    layer_start: 0,
                    layer_end: 3,
                    bytes: 1_486_439_968,
                    shard_kind: Some(SHARD_KIND_LAYER_SLICE.into()),
                    sha256: Some("aaa".into()),
                    weight_samples: vec![WeightSample {
                        offset: 1,
                        len: 65536,
                        sha256: "a".repeat(64),
                    }],
                },
                ShardRef {
                    path: "chunks/GLM-4.7-Flash-Q4_K_M-layers-4-8.gguf".into(),
                    layer_start: 4,
                    layer_end: 7,
                    bytes: 1_740_908_672,
                    shard_kind: Some(SHARD_KIND_LAYER_SLICE.into()),
                    sha256: Some("bbb".into()),
                    weight_samples: vec![WeightSample {
                        offset: 2,
                        len: 65536,
                        sha256: "b".repeat(64),
                    }],
                },
            ],
            valid_split_layers: vec![4, 8, 12],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: Some("layer-package-v1".into()),
            engine: None,
            weight_samples: vec![WeightSample {
                offset: 9,
                len: 65536,
                sha256: "c".repeat(64),
            }],
            source_weights: Some(crate::SourceWeights {
                path: "GLM-4.7-Flash-Q4_K_M.gguf".into(),
                bytes: 18_312_339_808,
                sha256: "d".repeat(64),
            }),
        }
    }

    #[test]
    fn keeps_full_package_for_either_half() {
        let pkg = sample_package();
        let stage0 =
            stage_manifest_for_shard(&pkg, "GLM-4.7-Flash-Q4_K_M-layers-0-4.gguf").expect("match");
        let stage1 =
            stage_manifest_for_shard(&pkg, "GLM-4.7-Flash-Q4_K_M-layers-4-8.gguf").expect("match");
        assert_eq!(stage0.model_id, "zai-org/glm-4.7-flash");
        assert_eq!(stage0.shards.len(), 2);
        assert_eq!(stage1.shards.len(), 2);
        assert_eq!(stage0.shards[1].sha256.as_deref(), Some("bbb"));
        assert_eq!(stage0.shards[1].weight_samples[0].offset, 2);
        assert_eq!(stage0.weight_samples[0].offset, 9);
        assert_eq!(
            serde_json::to_string(&stage0).unwrap(),
            serde_json::to_string(&stage1).unwrap(),
            "both halves must install the same model-package.json"
        );
    }

    #[test]
    fn matches_shard_by_basename_when_package_has_nested_path() {
        let pkg = sample_package();
        let stage =
            stage_manifest_for_shard(&pkg, "GLM-4.7-Flash-Q4_K_M-layers-4-8.gguf").expect("match");
        assert_eq!(
            stage.shards[1].path,
            "chunks/GLM-4.7-Flash-Q4_K_M-layers-4-8.gguf"
        );
    }

    #[test]
    fn matches_full_source_weights_and_keeps_hybrid_package() {
        let pkg = sample_package();
        let full = stage_manifest_for_shard(&pkg, "GLM-4.7-Flash-Q4_K_M.gguf").expect("match");
        assert_eq!(full.shards.len(), 2);
        assert_eq!(
            published_weight_path(&full, "GLM-4.7-Flash-Q4_K_M.gguf"),
            Some("GLM-4.7-Flash-Q4_K_M.gguf")
        );
        assert_eq!(
            serde_json::to_string(&full).unwrap(),
            serde_json::to_string(&pkg).unwrap(),
            "full-file install must keep the same hybrid model-package.json"
        );
    }

    #[test]
    fn returns_none_when_shard_missing_from_package() {
        let pkg = sample_package();
        assert!(stage_manifest_for_shard(&pkg, "missing-layers-0-4.gguf").is_none());
        assert!(stage_manifest_for_shard(&pkg, "other-Q4_K_M.gguf").is_none());
    }
}
