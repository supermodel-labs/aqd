//! Layer split planning for GGUF shard manifests.

use std::path::Path;

use crate::{ModelPackageManifest, ShardRef};

/// llama.cpp storage-split suffix: `-00001-of-00003` (15 chars).
const GGUF_SPLIT_SUFFIX_LEN: usize = 15;

/// Filename stem for `*-layers-{start}-{endExclusive}.gguf`.
///
/// Hugging Face storage parts (`foo-00001-of-00003.gguf`) are one logical GGUF,
/// so the layer-shard names drop the `-NNNNN-of-MMMMM` suffix.
pub fn layer_shard_source_stem(source_gguf: &str) -> String {
    let name = Path::new(source_gguf)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(source_gguf);
    let stem = name
        .strip_suffix(".gguf")
        .or_else(|| name.strip_suffix(".GGUF"))
        .unwrap_or(name);
    if stem.len() <= GGUF_SPLIT_SUFFIX_LEN {
        return stem.to_string();
    }
    let suffix_at = stem.len() - GGUF_SPLIT_SUFFIX_LEN;
    let suffix = &stem[suffix_at..];
    let bytes = suffix.as_bytes();
    if bytes[0] == b'-'
        && &bytes[6..10] == b"-of-"
        && bytes[1..6].iter().all(u8::is_ascii_digit)
        && bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return stem[..suffix_at].to_string();
    }
    stem.to_string()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitPlan {
    /// First layer of the second half.
    pub split_layer: u32,
    pub shards: Vec<ShardRef>,
}

/// Midpoint for a two-half split. Odd models put the extra layer in the first half.
pub fn midpoint_split_layer(n_layers: u32) -> Option<u32> {
    (n_layers >= 2).then_some(n_layers.div_ceil(2))
}

/// Certified `valid_split_layers` list: midpoint only.
pub fn midpoint_valid_split_layers(n_layers: u32) -> Vec<u32> {
    midpoint_split_layer(n_layers).into_iter().collect()
}

/// Plan two GGUF halves with stage 1 starting at `split_at`.
///
/// `split_at` is the first layer of the second shard (catalog `validSplitLayers`).
pub fn plan_shards_at_layer(
    manifest: &ModelPackageManifest,
    source_gguf: &str,
    split_at: u32,
) -> SplitPlan {
    let last = manifest.n_layers.saturating_sub(1);
    let split_at = split_at.clamp(1, last);
    let total = manifest.total_bytes;
    let n = manifest.n_layers.max(1);
    let bytes0 = total * u64::from(split_at) / u64::from(n);
    let bytes1 = total.saturating_sub(bytes0);

    let stem = layer_shard_source_stem(source_gguf);
    let shard0 = format!("{stem}-layers-0-{split_at}.gguf");
    let shard1 = format!("{stem}-layers-{split_at}-{}.gguf", manifest.n_layers);

    SplitPlan {
        split_layer: split_at,
        shards: vec![
            ShardRef {
                path: shard0,
                layer_start: 0,
                layer_end: split_at.saturating_sub(1),
                bytes: bytes0,
                shard_kind: None,
                sha256: None,
                weight_samples: Vec::new(),
            },
            ShardRef {
                path: shard1,
                layer_start: split_at,
                layer_end: last,
                bytes: bytes1,
                shard_kind: None,
                sha256: None,
                weight_samples: Vec::new(),
            },
        ],
    }
}

/// Plan exactly two GGUF halves at `ceil(n_layers / 2)`.
pub fn plan_midpoint_shards(manifest: &ModelPackageManifest, source_gguf: &str) -> SplitPlan {
    let split_at = midpoint_split_layer(manifest.n_layers).unwrap_or(1);
    plan_shards_at_layer(manifest, source_gguf, split_at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelPackageManifest;

    #[test]
    fn plans_two_midpoint_halves() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.n_layers = 47;
        let plan = plan_midpoint_shards(&m, "model.gguf");
        assert_eq!(plan.shards.len(), 2);
        assert_eq!(plan.split_layer, 24);
        assert_eq!(plan.shards[0].layer_start, 0);
        assert_eq!(plan.shards[0].layer_end, 23);
        assert_eq!(plan.shards[0].path, "model-layers-0-24.gguf");
        assert_eq!(plan.shards[1].layer_start, 24);
        assert_eq!(plan.shards[1].layer_end, 46);
        assert_eq!(plan.shards[1].path, "model-layers-24-47.gguf");
        assert_eq!(midpoint_split_layer(47), Some(24));
        assert_eq!(midpoint_split_layer(32), Some(16));
        assert_eq!(midpoint_valid_split_layers(64), vec![32]);
    }

    #[test]
    fn plans_custom_split_layer() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.n_layers = 48;
        let plan = plan_shards_at_layer(&m, "Qwen3.8-Flash-Next-UD-Q2_K_XL-00001-of-00003.gguf", 10);
        assert_eq!(plan.split_layer, 10);
        assert_eq!(plan.shards[0].layer_start, 0);
        assert_eq!(plan.shards[0].layer_end, 9);
        assert_eq!(
            plan.shards[0].path,
            "Qwen3.8-Flash-Next-UD-Q2_K_XL-layers-0-10.gguf"
        );
        assert_eq!(plan.shards[1].layer_start, 10);
        assert_eq!(plan.shards[1].layer_end, 47);
        assert_eq!(
            plan.shards[1].path,
            "Qwen3.8-Flash-Next-UD-Q2_K_XL-layers-10-48.gguf"
        );
    }

    #[test]
    fn layer_shard_names_drop_llama_cpp_storage_split_suffix() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.n_layers = 48;
        let plan = plan_midpoint_shards(&m, "Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf");
        assert_eq!(
            plan.shards[0].path,
            "Qwen3.8-Flash-Next-UD-Q3_K_XL-layers-0-24.gguf"
        );
        assert_eq!(
            plan.shards[1].path,
            "Qwen3.8-Flash-Next-UD-Q3_K_XL-layers-24-48.gguf"
        );
        assert_eq!(
            layer_shard_source_stem("dir/model-00002-of-00003.gguf"),
            "model"
        );
        assert_eq!(layer_shard_source_stem("model.gguf"), "model");
    }
}
