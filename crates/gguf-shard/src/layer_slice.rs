//! Layer-aligned GGUF shards: each output file is loadable standalone by llama.cpp.

use std::path::Path;

use anyhow::{bail, Context, Result};
use aqd_model_package::{sha256_file, ShardRef, SplitPlan, SHARD_KIND_LAYER_SLICE};
use tracing::info;

use crate::gguf_io::{GgufFile, TensorEntry};
use crate::split_files::gguf_split_parts_on_disk;

/// Split `source` into layer-aligned shard GGUFs described by `plan` (2-way or N-way).
pub fn split_layer_gguf(source: &Path, plan: &SplitPlan, out_dir: &Path) -> Result<Vec<ShardRef>> {
    if plan.shards.is_empty() {
        bail!("empty split plan");
    }

    let part_paths = gguf_split_parts_on_disk(source)
        .with_context(|| format!("discover GGUF split parts for {}", source.display()))?;
    if part_paths.len() > 1 {
        info!(
            parts = part_paths.len(),
            first = %part_paths[0].display(),
            "reading llama.cpp multi-file GGUF split set"
        );
    }
    let mut parts: Vec<GgufFile> = part_paths
        .iter()
        .map(|path| GgufFile::open(path).with_context(|| format!("open {}", path.display())))
        .collect::<Result<_>>()?;
    let metadata = parts
        .first()
        .context("GGUF split set is empty")?
        .metadata
        .clone();
    let n = plan.shards.len();
    let mut buckets: Vec<Vec<(TensorEntry, Vec<u8>)>> = (0..n).map(|_| Vec::new()).collect();

    let swa_pattern =
        GgufFile::per_layer_bool_array(&metadata, ".attention.sliding_window_pattern");
    let ple_layers = GgufFile::ple_layers(&metadata);
    let layer_ranges: Vec<(u32, u32)> = plan
        .shards
        .iter()
        .map(|shard| (shard.layer_start, shard.layer_end))
        .collect();
    let wants_rope = shards_wanting_rope(&layer_ranges, swa_pattern.as_deref());
    // trunk layers and total blocks of the source (block_count includes nextn_predict_layers MTP heads)
    let source_n_layer_all = GgufFile::n_layer(&metadata).unwrap_or(0);
    let source_block_count = metadata
        .iter()
        .find(|e| e.key.ends_with(".block_count") && e.value_type == gguf_rs_lib::format::types::GGUFValueType::U32 as u32)
        .and_then(|e| e.value_bytes.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
        .unwrap_or(source_n_layer_all);
    let wants_ple = shards_wanting_ple(&layer_ranges, ple_layers.as_deref());

    for gguf in &mut parts {
        let tensor_list: Vec<TensorEntry> = gguf.tensors.clone();
        for tensor in tensor_list {
            let bytes = gguf
                .read_tensor_bytes(&tensor)
                .with_context(|| format!("read tensor {}", tensor.name))?;

            if let Some(layer) = parse_blk_layer(&tensor.name) {
                // MTP / NextN heads sit past the trunk (blk.<n_layer>.., nextn_predict_layers of them): they follow the
                // final hidden state, so they belong to the last shard (renumbered after its trunk layers).
                let mtp_layer = source_n_layer_all > 0 && layer >= source_n_layer_all && layer < source_block_count;
                let Some(idx) = shard_index_for_layer(plan, layer).or(mtp_layer.then_some(n - 1)) else {
                    tracing::warn!(tensor = %tensor.name, layer, "blk layer outside all shards; skipped");
                    continue;
                };
                let layer_start = plan.shards[idx].layer_start;
                let name = renumber_blk_tensor(&tensor.name, layer_start);
                buckets[idx].push((
                    TensorEntry {
                        name,
                        ..tensor.clone()
                    },
                    bytes,
                ));
                continue;
            }

            let lower = tensor.name.to_ascii_lowercase();
            if is_embedding_tensor(&lower) {
                for bucket in &mut buckets {
                    bucket.push((
                        TensorEntry {
                            name: tensor.name.clone(),
                            ..tensor.clone()
                        },
                        bytes.clone(),
                    ));
                }
                continue;
            }
            if is_per_layer_token_embd(&lower) {
                for (bucket, wanted) in buckets.iter_mut().zip(wants_ple.iter()) {
                    if *wanted {
                        bucket.push((
                            TensorEntry {
                                name: tensor.name.clone(),
                                ..tensor.clone()
                            },
                            bytes.clone(),
                        ));
                    }
                }
                continue;
            }
            if is_hc_head_tensor(&lower) {
                buckets[n - 1].push((tensor, bytes));
                continue;
            }
            if is_output_norm_tensor(&lower)
                || is_lm_head_tensor(&lower)
                || is_output_res_query_tensor(&lower)
            {
                buckets[n - 1].push((tensor, bytes));
                continue;
            }
            if lower.contains("rope") || lower.contains("pos_embd") || lower.contains("position") {
                for (bucket, wanted) in buckets.iter_mut().zip(wants_rope.iter()) {
                    if *wanted {
                        bucket.push((
                            TensorEntry {
                                name: tensor.name.clone(),
                                ..tensor.clone()
                            },
                            bytes.clone(),
                        ));
                    }
                }
                continue;
            }

            tracing::warn!(
                tensor = %tensor.name,
                "unclassified tensor; including in first shard only"
            );
            buckets[0].push((tensor, bytes));
        }
    }

    for (idx, bucket) in buckets.iter().enumerate() {
        if bucket.is_empty() {
            bail!(
                "no tensors selected for shard {idx} (layers {}-{})",
                plan.shards[idx].layer_start,
                plan.shards[idx].layer_end
            );
        }
    }

    let mut out_shards = Vec::with_capacity(n);
    for (idx, plan_shard) in plan.shards.iter().enumerate() {
        let tensors = &buckets[idx];
        let out_path = out_dir.join(&plan_shard.path);
        let mut metadata = metadata.clone();
        // Read the source geometry before any patch overwrites it.
        let source_n_layer = GgufFile::n_layer(&metadata).unwrap_or(0);
        let source_nextn = GgufFile::nextn_predict_layers(&metadata);
        let nextn_layers = count_nextn_layers(tensors);
        // trunk layers of this shard plus any MTP heads it carries (llama.cpp: n_layer = block_count - nextn)
        let block_count = plan_shard.layer_end.saturating_sub(plan_shard.layer_start) + 1 + nextn_layers;
        let sliced_arrays = GgufFile::patch_per_layer_arrays(
            &mut metadata,
            plan_shard.layer_start,
            block_count.saturating_sub(nextn_layers),
            source_n_layer,
            source_nextn,
            nextn_layers,
        );
        GgufFile::patch_block_count(&mut metadata, block_count);
        GgufFile::patch_ple_layers(&mut metadata, plan_shard.layer_start, plan_shard.layer_end);
        GgufFile::patch_leading_dense_block_count(
            &mut metadata,
            plan_shard.layer_start,
            block_count,
        );
        GgufFile::patch_nextn_predict_layers(&mut metadata, nextn_layers);
        GgufFile::patch_layer_global_start(&mut metadata, plan_shard.layer_start);
        GgufFile::strip_llama_cpp_split_keys(&mut metadata);
        GgufFile::write(&out_path, &metadata, tensors)
            .with_context(|| format!("write shard {}", out_path.display()))?;

        let bytes = std::fs::metadata(&out_path)
            .with_context(|| format!("stat {}", out_path.display()))?
            .len();
        let sha256 =
            sha256_file(&out_path).with_context(|| format!("hash shard {}", out_path.display()))?;
        info!(
            shard = %out_path.display(),
            tensors = tensors.len(),
            block_count,
            bytes,
            layer_start = plan_shard.layer_start,
            layer_end = plan_shard.layer_end,
            sliced_arrays = ?sliced_arrays,
            "wrote layer_slice shard"
        );
        out_shards.push(ShardRef {
            path: plan_shard.path.clone(),
            layer_start: plan_shard.layer_start,
            layer_end: plan_shard.layer_end,
            bytes,
            shard_kind: Some(SHARD_KIND_LAYER_SLICE.to_string()),
            sha256: Some(sha256),
            weight_samples: Vec::new(),
        });
    }

    Ok(out_shards)
}

/// Which shards should carry the model's shared rope tables.
///
/// A rope frequency table is one layer-independent tensor (`rope_freqs.weight`,
/// no `blk.` prefix), but it is not always referenced: gemma4 creates it only for
/// full-attention layers, and llama.cpp rejects a shard holding a tensor it never
/// creates ("wrong number of tensors"). So give it to every shard that has a
/// full-attention layer, and to all shards when there is no per-layer pattern.
fn shards_wanting_rope(layer_ranges: &[(u32, u32)], swa_pattern: Option<&[bool]>) -> Vec<bool> {
    let Some(pattern) = swa_pattern else {
        return vec![true; layer_ranges.len()];
    };
    layer_ranges
        .iter()
        .map(|(start, end)| {
            let start = *start as usize;
            let end = (*end as usize + 1).min(pattern.len());
            match pattern.get(start..end) {
                // `true` marks a sliding-window layer, so `false` is full attention.
                Some(window) if !window.is_empty() => window.iter().any(|is_swa| !is_swa),
                _ => true,
            }
        })
        .collect()
}

/// Which shards should carry the shared `per_layer_token_embd` table.
///
/// Qwen4exp's PLE n-gram table is ~tens of GB and is only referenced by the
/// layers listed in `*.ple.layers`. Gemma-style PLE has no such list and is
/// used on every layer, so copy it to every shard.
fn shards_wanting_ple(layer_ranges: &[(u32, u32)], ple_layers: Option<&[u32]>) -> Vec<bool> {
    let Some(layers) = ple_layers else {
        return vec![true; layer_ranges.len()];
    };
    layer_ranges
        .iter()
        .map(|&(start, end)| layers.iter().any(|&layer| layer >= start && layer <= end))
        .collect()
}

/// Leading `blk.*` layers that carry a dense FFN, i.e. no MoE router tensor.
///
/// This is what `.leading_dense_block_count` must say for a given set of layers.
pub fn leading_dense_block_count(names: impl IntoIterator<Item = impl AsRef<str>>) -> u32 {
    let mut layers = std::collections::BTreeSet::new();
    let mut moe_layers = std::collections::BTreeSet::new();
    for name in names {
        let lower = name.as_ref().to_ascii_lowercase();
        if lower.contains(".nextn.") {
            continue;
        }
        let Some(layer) = parse_blk_layer(&lower) else {
            continue;
        };
        layers.insert(layer);
        if lower.contains(".ffn_gate_inp.") {
            moe_layers.insert(layer);
        }
    }
    layers
        .iter()
        .take_while(|layer| !moe_layers.contains(layer))
        .count() as u32
}

/// True if any `blk.*` layer routes through experts (MoE).
pub fn has_moe_layers(names: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    names.into_iter().any(|name| {
        name.as_ref()
            .to_ascii_lowercase()
            .contains(".ffn_gate_inp.")
    })
}

fn count_nextn_layers(tensors: &[(TensorEntry, Vec<u8>)]) -> u32 {
    let mut layers = std::collections::BTreeSet::new();
    for (tensor, _) in tensors {
        if !tensor.name.contains(".nextn.") {
            continue;
        }
        if let Some(layer) = parse_blk_layer(&tensor.name) {
            layers.insert(layer);
        }
    }
    layers.len() as u32
}

fn shard_index_for_layer(plan: &SplitPlan, layer: u32) -> Option<usize> {
    plan.shards
        .iter()
        .position(|s| layer >= s.layer_start && layer <= s.layer_end)
}

pub fn parse_blk_layer(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("blk.")?;
    let layer_str = rest.split('.').next()?;
    layer_str.parse().ok()
}

pub fn renumber_blk_tensor(name: &str, layer_start: u32) -> String {
    let Some(layer) = parse_blk_layer(name) else {
        return name.to_string();
    };
    let new_layer = layer.saturating_sub(layer_start);
    name.replacen(&format!("blk.{layer}."), &format!("blk.{new_layer}."), 1)
}

/// True if this tensor name is the model's token embedding (llama.cpp requires it on every shard).
pub fn is_embedding_tensor_name(name: &str) -> bool {
    is_embedding_tensor(&name.to_ascii_lowercase())
}

/// True if this tensor is the final output norm (llama.cpp requires it on every shard).
pub fn is_output_norm_tensor_name(name: &str) -> bool {
    is_output_norm_tensor(&name.to_ascii_lowercase())
}

/// True if this tensor is the lm_head / output projection (last shard only on split).
pub fn is_lm_head_tensor_name(name: &str) -> bool {
    is_lm_head_tensor(&name.to_ascii_lowercase())
}

/// True if this tensor is a hyper-connection output mixer (`output_hc_*`).
pub fn is_hc_head_tensor_name(name: &str) -> bool {
    is_hc_head_tensor(&name.to_ascii_lowercase())
}

fn is_embedding_tensor(lower: &str) -> bool {
    // Do not match `per_layer_token_embd` — that table is routed separately.
    lower.starts_with("token_embd")
        || lower.contains("tok_embd")
        || lower.contains("model.embed_tokens")
}

fn is_per_layer_token_embd(lower: &str) -> bool {
    lower.starts_with("per_layer_token_embd")
}

fn is_hc_head_tensor(lower: &str) -> bool {
    lower.starts_with("output_hc_")
}

fn is_output_norm_tensor(lower: &str) -> bool {
    lower.contains("output_norm") || lower.contains("model.norm")
}

fn is_lm_head_tensor(lower: &str) -> bool {
    lower.contains("lm_head") || lower.starts_with("output.") || lower == "output.weight"
}

/// Inkling's final residual mixer. It is not `output.weight`, and the coda shard needs it beside the head.
fn is_output_res_query_tensor(lower: &str) -> bool {
    lower.contains("output_res_query")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_io::MetaKv;
    use aqd_model_package::{plan_midpoint_shards, ModelPackageManifest};
    use gguf_rs_lib::format::types::GGUFValueType;

    #[test]
    fn output_res_query_is_not_an_lm_head() {
        assert!(is_output_res_query_tensor("output_res_query.weight"));
        assert!(!is_lm_head_tensor("output_res_query.weight"));
        assert!(!is_output_norm_tensor("output_res_query.weight"));
        assert!(!is_embedding_tensor("output_res_query.weight"));
    }

    #[test]
    fn parse_blk_layer_index() {
        assert_eq!(parse_blk_layer("blk.0.attn_q.weight"), Some(0));
        assert_eq!(parse_blk_layer("blk.32.ffn_gate.weight"), Some(32));
        assert_eq!(parse_blk_layer("token_embd.weight"), None);
    }

    #[test]
    fn renumber_blk_tensors() {
        assert_eq!(
            renumber_blk_tensor("blk.32.attn_q.weight", 32),
            "blk.0.attn_q.weight"
        );
        assert_eq!(
            renumber_blk_tensor("blk.63.ffn_down.weight", 32),
            "blk.31.ffn_down.weight"
        );
    }

    #[test]
    fn leading_dense_count_from_shard_tensors() {
        // GLM/DeepSeek shape: layer 0 dense, layers 1+ routed through experts.
        let names = [
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.1.ffn_gate_inp.weight",
            "blk.1.ffn_gate_exps.weight",
            "blk.2.ffn_gate_inp.weight",
        ];
        assert_eq!(leading_dense_block_count(names), 1);
        assert!(has_moe_layers(names));
    }

    #[test]
    fn leading_dense_count_zero_for_all_moe_shard() {
        let names = ["blk.0.ffn_gate_inp.weight", "blk.1.ffn_gate_inp.weight"];
        assert_eq!(leading_dense_block_count(names), 0);
    }

    #[test]
    fn leading_dense_count_ignores_nextn_heads() {
        let names = [
            "blk.0.ffn_gate.weight",
            "blk.1.nextn.ffn_gate_inp.weight",
            "blk.1.ffn_gate.weight",
            "blk.2.ffn_gate_inp.weight",
        ];
        assert_eq!(leading_dense_block_count(names), 2);
    }

    #[test]
    fn downstream_shard_drops_leading_dense_layers() {
        // Source: leading_dense_block_count = 1, shard starts at global layer 24.
        let mut metadata = vec![MetaKv {
            key: "deepseek2.leading_dense_block_count".into(),
            value_type: GGUFValueType::U32 as u32,
            value_bytes: 1u32.to_le_bytes().to_vec(),
        }];
        GgufFile::patch_leading_dense_block_count(&mut metadata, 24, 24);
        assert_eq!(u32_value(&metadata[0]), 0);
    }

    #[test]
    fn first_shard_keeps_leading_dense_layers() {
        let mut metadata = vec![MetaKv {
            key: "glm4moe.leading_dense_block_count".into(),
            value_type: GGUFValueType::U32 as u32,
            value_bytes: 3u32.to_le_bytes().to_vec(),
        }];
        GgufFile::patch_leading_dense_block_count(&mut metadata, 0, 24);
        assert_eq!(u32_value(&metadata[0]), 3);
    }

    #[test]
    fn leading_dense_clamped_to_shard_block_count() {
        let mut metadata = vec![MetaKv {
            key: "deepseek2.leading_dense_block_count".into(),
            value_type: GGUFValueType::U32 as u32,
            value_bytes: 4u32.to_le_bytes().to_vec(),
        }];
        GgufFile::patch_leading_dense_block_count(&mut metadata, 1, 2);
        assert_eq!(u32_value(&metadata[0]), 2);
    }

    /// Dense archs (qwen*, llama, ...) omit the key, so splitting them is unaffected.
    /// `block_count` must not be caught by the suffix match.
    #[test]
    fn shards_without_the_key_are_untouched() {
        let mut metadata = vec![
            MetaKv {
                key: "qwen3.block_count".into(),
                value_type: GGUFValueType::U32 as u32,
                value_bytes: 20u32.to_le_bytes().to_vec(),
            },
            MetaKv {
                key: "qwen3.expert_count".into(),
                value_type: GGUFValueType::U32 as u32,
                value_bytes: 0u32.to_le_bytes().to_vec(),
            },
        ];
        let before = metadata.clone();
        GgufFile::patch_leading_dense_block_count(&mut metadata, 20, 20);
        for (patched, original) in metadata.iter().zip(before.iter()) {
            assert_eq!(patched.key, original.key);
            assert_eq!(patched.value_bytes, original.value_bytes);
        }
    }

    fn arch_meta(arch: &str) -> MetaKv {
        let mut value_bytes = (arch.len() as u64).to_le_bytes().to_vec();
        value_bytes.extend_from_slice(arch.as_bytes());
        MetaKv {
            key: "general.architecture".into(),
            value_type: GGUFValueType::String as u32,
            value_bytes,
        }
    }

    fn i32_array(key: &str, values: &[i32]) -> MetaKv {
        let mut value_bytes = (GGUFValueType::I32 as u32).to_le_bytes().to_vec();
        value_bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            value_bytes.extend_from_slice(&value.to_le_bytes());
        }
        MetaKv {
            key: key.into(),
            value_type: GGUFValueType::Array as u32,
            value_bytes,
        }
    }

    fn bool_array(key: &str, values: &[bool]) -> MetaKv {
        let mut value_bytes = (GGUFValueType::Bool as u32).to_le_bytes().to_vec();
        value_bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        value_bytes.extend(values.iter().map(|v| u8::from(*v)));
        MetaKv {
            key: key.into(),
            value_type: GGUFValueType::Array as u32,
            value_bytes,
        }
    }

    fn read_i32_array(entry: &MetaKv) -> Vec<i32> {
        let len = u64::from_le_bytes(entry.value_bytes[4..12].try_into().unwrap()) as usize;
        entry.value_bytes[12..]
            .chunks_exact(4)
            .take(len)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Gemma-4-26B: 30 layers, every 6th using 2 KV heads instead of 8.
    const GEMMA_HEAD_COUNT_KV: [i32; 30] = [
        8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2,
    ];

    #[test]
    fn slices_per_layer_array_for_first_shard() {
        let mut metadata = vec![
            arch_meta("gemma4"),
            i32_array("gemma4.attention.head_count_kv", &GEMMA_HEAD_COUNT_KV),
        ];
        let sliced = GgufFile::patch_per_layer_arrays(&mut metadata, 0, 15, 30, 0, 0);
        assert_eq!(sliced, vec!["gemma4.attention.head_count_kv".to_string()]);
        assert_eq!(read_i32_array(&metadata[1]), &GEMMA_HEAD_COUNT_KV[..15]);
    }

    /// The KV-head pattern is phase-sensitive, so the downstream shard must get
    /// its own window rather than a copy of the leading one.
    #[test]
    fn slices_per_layer_array_for_downstream_shard() {
        let mut metadata = vec![
            arch_meta("gemma4"),
            i32_array("gemma4.attention.head_count_kv", &GEMMA_HEAD_COUNT_KV),
        ];
        GgufFile::patch_per_layer_arrays(&mut metadata, 15, 15, 30, 0, 0);
        let got = read_i32_array(&metadata[1]);
        assert_eq!(got, &GEMMA_HEAD_COUNT_KV[15..]);
        assert_eq!(got, vec![8, 8, 2, 8, 8, 8, 8, 8, 2, 8, 8, 8, 8, 8, 2]);
        assert_ne!(got, GEMMA_HEAD_COUNT_KV[..15].to_vec());
    }

    #[test]
    fn slices_bool_per_layer_array() {
        let pattern: Vec<bool> = (0..30).map(|i| i % 6 != 5).collect();
        let mut metadata = vec![
            arch_meta("gemma4"),
            bool_array("gemma4.attention.sliding_window_pattern", &pattern),
        ];
        GgufFile::patch_per_layer_arrays(&mut metadata, 15, 15, 30, 0, 0);
        assert_eq!(GgufFile::scalar_array_len(&metadata[1]), Some(15));
        assert_eq!(
            &metadata[1].value_bytes[12..],
            &pattern[15..]
                .iter()
                .map(|v| u8::from(*v))
                .collect::<Vec<_>>()[..]
        );
    }

    /// qwen4exp: `attention.compress_ratios` covers the MTP block too (block_count = n_layer + nextn).
    #[test]
    fn slices_per_layer_array_that_covers_the_mtp_block() {
        // 8 trunk layers (attention every 4th: ratio 4) + 1 MTP block (ratio 7 to tell it apart).
        let ratios = [0, 0, 0, 4, 0, 0, 0, 4, 7];
        let upstream = || {
            vec![
                arch_meta("qwen4exp"),
                i32_array("qwen4exp.attention.compress_ratios", &ratios),
            ]
        };
        let mut up = upstream();
        let sliced = GgufFile::patch_per_layer_arrays(&mut up, 0, 6, 8, 1, 0);
        assert_eq!(
            sliced,
            vec!["qwen4exp.attention.compress_ratios".to_string()]
        );
        assert_eq!(read_i32_array(&up[1]), vec![0, 0, 0, 4, 0, 0]);
        // The last stage carries the MTP block: its trunk slice, then the MTP entry.
        let mut down = upstream();
        GgufFile::patch_per_layer_arrays(&mut down, 6, 2, 8, 1, 1);
        assert_eq!(read_i32_array(&down[1]), vec![0, 4, 7]);
    }

    /// `rope.dimension_sections` is arch-prefixed but fixed at 4, not per-layer.
    #[test]
    fn leaves_non_per_layer_arch_arrays_alone() {
        let mut metadata = vec![
            arch_meta("qwen35"),
            i32_array("qwen35.rope.dimension_sections", &[16, 24, 24, 0]),
        ];
        let before = metadata[1].value_bytes.clone();
        let sliced = GgufFile::patch_per_layer_arrays(&mut metadata, 16, 16, 32, 0, 0);
        assert!(sliced.is_empty());
        assert_eq!(metadata[1].value_bytes, before);
    }

    /// Tokenizer arrays are never arch-prefixed, so vocab-sized data is safe.
    #[test]
    fn leaves_non_arch_arrays_alone() {
        let mut metadata = vec![
            arch_meta("gemma4"),
            i32_array("tokenizer.ggml.token_type", &[1; 30]),
        ];
        let before = metadata[1].value_bytes.clone();
        assert!(GgufFile::patch_per_layer_arrays(&mut metadata, 15, 15, 30, 0, 0).is_empty());
        assert_eq!(metadata[1].value_bytes, before);
    }

    /// Gemma-4-26B: sliding window everywhere except every 6th layer.
    fn gemma_swa_pattern() -> Vec<bool> {
        (0..30).map(|i| i % 6 != 5).collect()
    }

    /// Both halves of the midpoint split hold full-attention layers (5/11 and
    /// 17/23/29), so both need the shared rope table.
    #[test]
    fn both_gemma_shards_want_rope() {
        let pattern = gemma_swa_pattern();
        let wants = shards_wanting_rope(&[(0, 14), (15, 29)], Some(&pattern));
        assert_eq!(wants, vec![true, true]);
    }

    /// A shard covering only sliding-window layers never creates `rope_freqs`,
    /// so shipping it there would trip llama.cpp's tensor count check.
    #[test]
    fn all_sliding_window_shard_does_not_want_rope() {
        let pattern = gemma_swa_pattern();
        let wants = shards_wanting_rope(&[(0, 4), (5, 29)], Some(&pattern));
        assert_eq!(wants, vec![false, true]);
    }

    #[test]
    fn all_shards_want_rope_without_a_pattern() {
        assert_eq!(
            shards_wanting_rope(&[(0, 19), (20, 39)], None),
            vec![true, true]
        );
    }

    #[test]
    fn layer_shards_drop_llama_cpp_storage_split_keys() {
        let mut metadata = vec![
            MetaKv {
                key: "general.architecture".into(),
                value_type: GGUFValueType::String as u32,
                value_bytes: {
                    let mut bytes = 8u64.to_le_bytes().to_vec();
                    bytes.extend_from_slice(b"qwen4exp");
                    bytes
                },
            },
            MetaKv {
                key: "split.no".into(),
                value_type: GGUFValueType::U16 as u32,
                value_bytes: 0u16.to_le_bytes().to_vec(),
            },
            MetaKv {
                key: "split.count".into(),
                value_type: GGUFValueType::U16 as u32,
                value_bytes: 3u16.to_le_bytes().to_vec(),
            },
            MetaKv {
                key: "split.tensors.count".into(),
                value_type: GGUFValueType::I32 as u32,
                value_bytes: 100i32.to_le_bytes().to_vec(),
            },
        ];
        assert_eq!(GgufFile::strip_llama_cpp_split_keys(&mut metadata), 3);
        assert_eq!(metadata.len(), 1);
        assert_eq!(metadata[0].key, "general.architecture");
    }

    #[test]
    fn token_embd_is_embedding_but_ple_table_is_not() {
        assert!(is_embedding_tensor_name("token_embd.weight"));
        assert!(!is_embedding_tensor_name("per_layer_token_embd.weight"));
        assert!(is_hc_head_tensor_name("output_hc_norm.weight"));
        assert!(!is_lm_head_tensor_name("output_hc_down.weight"));
        // HC mixer is the final head (last shard only), not a per-layer tensor.
    }

    #[test]
    fn ple_table_only_on_shards_that_own_ple_layers() {
        assert_eq!(
            shards_wanting_ple(&[(0, 23), (24, 47)], Some(&[1])),
            vec![true, false]
        );
        assert_eq!(
            shards_wanting_ple(&[(0, 23), (24, 47)], None),
            vec![true, true]
        );
    }

    #[test]
    fn patch_ple_layers_rebases_or_clears() {
        let mut first = vec![i32_array("qwen4exp.ple.layers", &[1])];
        GgufFile::patch_ple_layers(&mut first, 0, 23);
        assert_eq!(GgufFile::ple_layers(&first), Some(vec![1]));

        let mut second = vec![i32_array("qwen4exp.ple.layers", &[1])];
        GgufFile::patch_ple_layers(&mut second, 24, 47);
        assert_eq!(GgufFile::ple_layers(&second), Some(Vec::<u32>::new()));

        let mut late = vec![i32_array("qwen4exp.ple.layers", &[30])];
        GgufFile::patch_ple_layers(&mut late, 24, 47);
        assert_eq!(GgufFile::ple_layers(&late), Some(vec![6]));
    }

    #[test]
    fn reads_per_layer_bool_array() {
        let pattern = gemma_swa_pattern();
        let metadata = vec![bool_array(
            "gemma4.attention.sliding_window_pattern",
            &pattern,
        )];
        assert_eq!(
            GgufFile::per_layer_bool_array(&metadata, ".attention.sliding_window_pattern"),
            Some(pattern)
        );
    }

    #[test]
    fn n_layer_subtracts_nextn_layers() {
        let metadata = vec![
            MetaKv {
                key: "glm4moe.block_count".into(),
                value_type: GGUFValueType::U32 as u32,
                value_bytes: 47u32.to_le_bytes().to_vec(),
            },
            MetaKv {
                key: "glm4moe.nextn_predict_layers".into(),
                value_type: GGUFValueType::U32 as u32,
                value_bytes: 1u32.to_le_bytes().to_vec(),
            },
        ];
        assert_eq!(GgufFile::n_layer(&metadata), Some(46));
    }

    fn u32_value(entry: &MetaKv) -> u32 {
        let mut buf = [0u8; 4];
        buf.copy_from_slice(&entry.value_bytes);
        u32::from_le_bytes(buf)
    }

    #[test]
    fn shard_index_for_midpoint_plan() {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        let mut m = ModelPackageManifest::from_json_str(json).unwrap();
        m.n_layers = 16;
        let plan = plan_midpoint_shards(&m, "m.gguf");
        assert_eq!(shard_index_for_layer(&plan, 0), Some(0));
        assert_eq!(shard_index_for_layer(&plan, 7), Some(0));
        assert_eq!(shard_index_for_layer(&plan, 8), Some(1));
        assert_eq!(shard_index_for_layer(&plan, 15), Some(1));
    }
}
