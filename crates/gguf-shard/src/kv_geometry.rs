//! KV-cache geometry from GGUF metadata and tensor names.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{Context, Result};
use gguf_rs_lib::format::types::GGUFValueType;

use crate::gguf_io::{GgufFile, MetaKv};
use crate::layer_slice::parse_blk_layer;
use crate::split_files::gguf_split_parts_on_disk;

/// Planner fields derived from a GGUF without loading llama.cpp.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufKvGeometry {
    pub head_dim: Option<u32>,
    pub head_dim_v: Option<u32>,
    pub full_attention_interval: Option<u32>,
    /// Global layer indices with a full-attention K/V cache.
    /// Empty means every transformer layer (dense attention).
    pub kv_layers: Vec<u32>,
    /// KV elements (K + V) per token for each global layer, from head geometry
    /// alone.
    ///
    /// Captures what the scalar fields cannot: architectures like gemma4 vary
    /// `head_count_kv` per layer and give sliding-window layers their own head
    /// size. This is the cost *if* a layer caches KV — GGUF tensor names cannot
    /// tell whether it does (qwen35's linear-attention layers still have
    /// `attn_k`), so callers must apply [`mask_kv_elems`] with the layer set
    /// they trust. Empty when the source is a shard, since a partial array
    /// would be misread as a whole-model one.
    pub kv_elems_per_layer: Vec<u32>,
}

impl GgufFile {
    pub fn kv_cache_geometry(&self) -> GgufKvGeometry {
        kv_geometry_from_parts(&self.metadata, &self.tensors)
    }
}

/// Architecture fields from GGUF metadata (no llama.cpp weight load).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufHeaderProbe {
    pub architecture: Option<String>,
    pub n_layers: u32,
    pub hidden_dim: u32,
    pub n_attn_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: Option<u32>,
    pub head_dim_v: Option<u32>,
    pub kv_layers: Vec<u32>,
    pub kv_elems_per_layer: Vec<u32>,
}

/// Read planner fields from GGUF headers. For llama.cpp split sets, only the
/// first part is opened — it holds the full metadata even when it has no tensors.
pub fn probe_gguf_headers(path: &Path) -> Result<GgufHeaderProbe> {
    let parts = gguf_split_parts_on_disk(path)
        .with_context(|| format!("discover GGUF split parts for {}", path.display()))?;
    let first = parts.first().context("GGUF split set is empty")?;
    let gguf = GgufFile::open(first).with_context(|| format!("open {}", first.display()))?;
    header_probe_from_parts(&gguf.metadata, &gguf.tensors)
}

fn header_probe_from_parts(
    metadata: &[MetaKv],
    tensors: &[crate::gguf_io::TensorEntry],
) -> Result<GgufHeaderProbe> {
    let n_layers = GgufFile::n_layer(metadata).context("GGUF missing *.block_count")?;
    let hidden_dim = meta_u32(metadata, |key| key.ends_with(".embedding_length"))
        .context("GGUF missing *.embedding_length")?;
    let n_attn_heads = scalar_or_max_per_layer(metadata, ".attention.head_count", n_layers)
        .unwrap_or(1)
        .max(1);
    let n_kv_heads = scalar_or_max_per_layer(metadata, ".attention.head_count_kv", n_layers)
        .unwrap_or(n_attn_heads)
        .max(1);

    let mut geom = kv_geometry_from_parts(metadata, tensors);
    if geom.head_dim.is_none() {
        geom.head_dim = Some((hidden_dim / n_attn_heads).max(1));
    }
    if geom.head_dim_v.is_none() {
        geom.head_dim_v = geom.head_dim;
    }
    if geom.kv_layers.is_empty() {
        if let Some(interval) = geom.full_attention_interval {
            geom.kv_layers = (0..n_layers)
                .filter(|layer| (*layer + 1) % interval == 0)
                .collect();
        }
    }
    if geom.kv_elems_per_layer.is_empty() {
        geom.kv_elems_per_layer = kv_elems_for_n_layer(metadata, n_layers as usize);
    }
    let kv_elems_per_layer = mask_kv_elems(geom.kv_elems_per_layer, &geom.kv_layers);

    Ok(GgufHeaderProbe {
        architecture: GgufFile::architecture(metadata),
        n_layers,
        hidden_dim,
        n_attn_heads,
        n_kv_heads,
        head_dim: geom.head_dim,
        head_dim_v: geom.head_dim_v,
        kv_layers: geom.kv_layers,
        kv_elems_per_layer,
    })
}

fn scalar_or_max_per_layer(metadata: &[MetaKv], suffix: &str, n_layers: u32) -> Option<u32> {
    GgufFile::per_layer_u32(metadata, suffix, n_layers as usize)?
        .into_iter()
        .max()
        .filter(|n| *n > 0)
}

pub fn kv_geometry_from_gguf(path: &Path) -> Result<GgufKvGeometry> {
    let part_paths = gguf_split_parts_on_disk(path)
        .with_context(|| format!("discover GGUF split parts for {}", path.display()))?;
    let parts: Vec<GgufFile> = part_paths
        .iter()
        .map(|part| GgufFile::open(part).with_context(|| format!("open {}", part.display())))
        .collect::<Result<_>>()?;
    let Some(first) = parts.first() else {
        anyhow::bail!("GGUF split set is empty");
    };
    if parts.len() == 1 {
        return Ok(first.kv_cache_geometry());
    }
    let metadata = first.metadata.clone();
    let tensors: Vec<_> = parts
        .iter()
        .flat_map(|part| part.tensors.iter().cloned())
        .collect();
    Ok(kv_geometry_from_parts(&metadata, &tensors))
}

fn kv_geometry_from_parts(
    metadata: &[MetaKv],
    tensors: &[crate::gguf_io::TensorEntry],
) -> GgufKvGeometry {
    let layer_offset = meta_u32(metadata, |key| key == "aqd.layer_global_start").unwrap_or(0);
    let head_dim = meta_u32(metadata, |key| key.ends_with(".attention.key_length"));
    let head_dim_v = meta_u32(metadata, |key| key.ends_with(".attention.value_length"));
    let full_attention_interval =
        meta_u32(metadata, |key| key.ends_with(".full_attention_interval")).filter(|n| *n > 1);

    // MTP blocks come after the trunk (`blk.<n_layer>`). Some converters name their attention tensors like a trunk
    // layer's (qwen4exp: `blk.40.attn_k.weight` beside `blk.40.nextn.*`), so skip whole blocks past the trunk.
    let trunk_layers = meta_u32(metadata, |key| key.ends_with(".nextn_predict_layers"))
        .filter(|n| *n > 0)
        .and_then(|_| GgufFile::n_layer(metadata));

    let mut blk_layers = BTreeSet::new();
    let mut kv_layers = BTreeSet::new();
    for tensor in tensors {
        if tensor.name.to_ascii_lowercase().contains(".nextn.") {
            continue;
        }
        let Some(local) = parse_blk_layer(&tensor.name) else {
            continue;
        };
        if trunk_layers.is_some_and(|n| local >= n) {
            continue;
        }
        let global = local.saturating_add(layer_offset);
        blk_layers.insert(global);
        if is_full_attn_kv_tensor(&tensor.name) {
            kv_layers.insert(global);
        }
    }

    let kv_layers = if kv_layers.is_empty() || kv_layers == blk_layers {
        Vec::new()
    } else {
        kv_layers.into_iter().collect()
    };

    GgufKvGeometry {
        head_dim,
        head_dim_v,
        full_attention_interval,
        kv_elems_per_layer: kv_elems_per_layer(metadata, &blk_layers, layer_offset),
        kv_layers,
    }
}

/// Zero out layers that keep no KV cache, leaving the rest at their head cost.
///
/// `kv_layers` empty means every layer caches KV, so the shape array stands.
pub fn mask_kv_elems(kv_elems_per_layer: Vec<u32>, kv_layers: &[u32]) -> Vec<u32> {
    if kv_layers.is_empty() {
        return kv_elems_per_layer;
    }
    kv_elems_per_layer
        .into_iter()
        .enumerate()
        .map(|(layer, elems)| {
            if kv_layers.contains(&(layer as u32)) {
                elems
            } else {
                0
            }
        })
        .collect()
}

/// Per-token KV elements for every global layer, or empty when undeterminable.
///
/// llama.cpp sizes each layer independently as
/// `n_head_kv(il) * (n_embd_head_k(il) + n_embd_head_v(il))`, where the head
/// sizes switch to the `*_swa` variants on sliding-window layers. Summing that
/// per layer is what makes sliding-window models come out right.
fn kv_elems_per_layer(
    metadata: &[MetaKv],
    blk_layers: &BTreeSet<u32>,
    layer_offset: u32,
) -> Vec<u32> {
    // A shard only sees its own slice, so a global array cannot be filled in.
    if layer_offset > 0 || blk_layers.is_empty() {
        return Vec::new();
    }
    let n_layer = match blk_layers.iter().next_back() {
        Some(last) if blk_layers.len() as u32 == last + 1 => (last + 1) as usize,
        _ => return Vec::new(),
    };
    kv_elems_for_n_layer(metadata, n_layer)
}

fn kv_elems_for_n_layer(metadata: &[MetaKv], n_layer: usize) -> Vec<u32> {
    if n_layer == 0 {
        return Vec::new();
    }
    let Some(n_head_kv) = GgufFile::per_layer_u32(metadata, ".attention.head_count_kv", n_layer)
    else {
        return Vec::new();
    };
    let Some(head_k) = meta_u32(metadata, |key| key.ends_with(".attention.key_length")) else {
        return Vec::new();
    };
    let head_v =
        meta_u32(metadata, |key| key.ends_with(".attention.value_length")).unwrap_or(head_k);
    let head_k_swa =
        meta_u32(metadata, |key| key.ends_with(".attention.key_length_swa")).unwrap_or(head_k);
    let head_v_swa =
        meta_u32(metadata, |key| key.ends_with(".attention.value_length_swa")).unwrap_or(head_v);
    let swa = GgufFile::per_layer_bool_array(metadata, ".attention.sliding_window_pattern");

    (0..n_layer)
        .map(|layer| {
            let is_swa = swa
                .as_ref()
                .is_some_and(|p| *p.get(layer).unwrap_or(&false));
            let (k, v) = if is_swa {
                (head_k_swa, head_v_swa)
            } else {
                (head_k, head_v)
            };
            n_head_kv.get(layer).copied().unwrap_or(0) * (k + v)
        })
        .collect()
}

fn is_full_attn_kv_tensor(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains(".attn_k.")
        || lower.contains(".attn_v.")
        || lower.contains(".attn_qkv.")
        || lower.contains(".attn_kv.")
}

fn meta_u32(metadata: &[MetaKv], matches: impl Fn(&str) -> bool) -> Option<u32> {
    metadata.iter().find_map(|entry| {
        if !matches(&entry.key) {
            return None;
        }
        match entry.value_type {
            t if t == GGUFValueType::U32 as u32 && entry.value_bytes.len() == 4 => {
                let mut buf = [0u8; 4];
                buf.copy_from_slice(&entry.value_bytes);
                Some(u32::from_le_bytes(buf))
            }
            t if t == GGUFValueType::U64 as u32 && entry.value_bytes.len() == 8 => {
                let mut buf = [0u8; 8];
                buf.copy_from_slice(&entry.value_bytes);
                u64::from_le_bytes(buf).try_into().ok()
            }
            _ => None,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_io::TensorEntry;

    fn tensor(name: &str) -> TensorEntry {
        TensorEntry {
            name: name.into(),
            dimensions: vec![1],
            tensor_type: 0,
            offset: 0,
            data_size: 0,
        }
    }

    #[test]
    fn dense_attn_omits_kv_layers() {
        let tensors = vec![
            tensor("blk.0.attn_k.weight"),
            tensor("blk.1.attn_k.weight"),
            tensor("token_embd.weight"),
        ];
        let geom = kv_geometry_from_parts(&[], &tensors);
        assert!(geom.kv_layers.is_empty());
    }

    #[test]
    fn hybrid_records_only_attn_k_layers() {
        let tensors = vec![
            tensor("blk.0.ssm_in.weight"),
            tensor("blk.1.ssm_in.weight"),
            tensor("blk.2.ssm_in.weight"),
            tensor("blk.3.attn_k.weight"),
            tensor("blk.3.attn_v.weight"),
            tensor("blk.3.nextn.attn_k.weight"),
        ];
        let geom = kv_geometry_from_parts(&[], &tensors);
        assert_eq!(geom.kv_layers, vec![3]);
    }

    #[test]
    fn mtp_block_past_the_trunk_is_not_a_kv_layer() {
        // qwen4exp GGUFs: the MTP block's attention tensors carry plain names next to its `nextn.*` ones.
        let metadata = vec![
            u32_meta("qwen4exp.block_count", 5),
            u32_meta("qwen4exp.nextn_predict_layers", 1),
        ];
        let tensors = vec![
            tensor("blk.0.ssm_in.weight"),
            tensor("blk.1.ssm_in.weight"),
            tensor("blk.2.ssm_in.weight"),
            tensor("blk.3.attn_k.weight"),
            tensor("blk.4.attn_k.weight"),
            tensor("blk.4.nextn.eh_proj.weight"),
        ];
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        assert_eq!(geom.kv_layers, vec![3]);
    }

    fn u32_meta(key: &str, value: u32) -> MetaKv {
        MetaKv {
            key: key.into(),
            value_type: GGUFValueType::U32 as u32,
            value_bytes: value.to_le_bytes().to_vec(),
        }
    }

    fn string_meta(key: &str, value: &str) -> MetaKv {
        let bytes = value.as_bytes();
        let mut value_bytes = Vec::new();
        value_bytes.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        value_bytes.extend_from_slice(bytes);
        MetaKv {
            key: key.into(),
            value_type: GGUFValueType::String as u32,
            value_bytes,
        }
    }

    /// Split GGUF part 1 has metadata and no tensors (qwen4exp / llama.cpp PR 27742).
    #[test]
    fn header_probe_reads_split_part_without_tensors() {
        let metadata = vec![
            string_meta("general.architecture", "qwen4exp"),
            u32_meta("qwen4exp.block_count", 48),
            u32_meta("qwen4exp.embedding_length", 2560),
            u32_meta("qwen4exp.attention.head_count", 24),
            u32_meta("qwen4exp.attention.head_count_kv", 2),
            u32_meta("qwen4exp.attention.key_length", 256),
            u32_meta("qwen4exp.attention.value_length", 256),
            u32_meta("qwen4exp.full_attention_interval", 4),
        ];
        let probe = header_probe_from_parts(&metadata, &[]).unwrap();
        assert_eq!(probe.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(probe.n_layers, 48);
        assert_eq!(probe.hidden_dim, 2560);
        assert_eq!(probe.n_attn_heads, 24);
        assert_eq!(probe.n_kv_heads, 2);
        assert_eq!(probe.head_dim, Some(256));
        assert_eq!(probe.head_dim_v, Some(256));
        assert_eq!(
            probe.kv_layers,
            vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
        );
        let expected: Vec<u32> = (0..48)
            .map(|layer| if (layer + 1) % 4 == 0 { 1024 } else { 0 })
            .collect();
        assert_eq!(probe.kv_elems_per_layer, expected);
    }

    fn i32_array_meta(key: &str, values: &[i32]) -> MetaKv {
        let mut value_bytes = Vec::new();
        value_bytes.extend_from_slice(&(GGUFValueType::I32 as u32).to_le_bytes());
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

    fn bool_array_meta(key: &str, values: &[bool]) -> MetaKv {
        let mut value_bytes = Vec::new();
        value_bytes.extend_from_slice(&(GGUFValueType::Bool as u32).to_le_bytes());
        value_bytes.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for value in values {
            value_bytes.push(u8::from(*value));
        }
        MetaKv {
            key: key.into(),
            value_type: GGUFValueType::Array as u32,
            value_bytes,
        }
    }

    /// gemma4: per-layer KV head counts plus a distinct sliding-window head size.
    #[test]
    fn sliding_window_layers_use_swa_head_size() {
        let metadata = vec![
            u32_meta("gemma4.attention.key_length", 512),
            u32_meta("gemma4.attention.value_length", 512),
            u32_meta("gemma4.attention.key_length_swa", 256),
            u32_meta("gemma4.attention.value_length_swa", 256),
            i32_array_meta("gemma4.attention.head_count_kv", &[8, 8, 2, 8]),
            bool_array_meta(
                "gemma4.attention.sliding_window_pattern",
                &[true, true, false, true],
            ),
        ];
        let tensors: Vec<_> = (0..4)
            .map(|l| tensor(&format!("blk.{l}.attn_k.weight")))
            .collect();
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        // SWA layers: 8 heads x (256+256). Full-attention layer 2: 2 x (512+512).
        assert_eq!(geom.kv_elems_per_layer, vec![4096, 4096, 2048, 4096]);
    }

    /// Uniform GQA (qwen3, llama): one repeated value, so nothing changes.
    #[test]
    fn uniform_geometry_repeats_one_value() {
        let metadata = vec![
            u32_meta("qwen3.attention.key_length", 128),
            u32_meta("qwen3.attention.value_length", 128),
            u32_meta("qwen3.attention.head_count_kv", 8),
        ];
        let tensors: Vec<_> = (0..3)
            .map(|l| tensor(&format!("blk.{l}.attn_k.weight")))
            .collect();
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        assert_eq!(geom.kv_elems_per_layer, vec![2048, 2048, 2048]);
    }

    /// MLA (deepseek2/glm4): asymmetric K and V head sizes.
    #[test]
    fn mla_uses_asymmetric_head_sizes() {
        let metadata = vec![
            u32_meta("deepseek2.attention.key_length", 576),
            u32_meta("deepseek2.attention.value_length", 512),
            u32_meta("deepseek2.attention.head_count_kv", 1),
        ];
        let tensors = vec![tensor("blk.0.attn_kv_b.weight")];
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        assert_eq!(geom.kv_elems_per_layer, vec![1088]);
    }

    /// A shard cannot fill a global array, so it must report nothing.
    #[test]
    fn shard_reports_no_per_layer_array() {
        let metadata = vec![
            u32_meta("aqd.layer_global_start", 15),
            u32_meta("gemma4.attention.key_length", 512),
            u32_meta("gemma4.attention.head_count_kv", 8),
        ];
        let tensors = vec![tensor("blk.0.attn_k.weight")];
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        assert!(geom.kv_elems_per_layer.is_empty());
    }

    /// Hybrids (qwen35) keep `attn_k` on linear layers, so the caller masks.
    #[test]
    fn mask_zeroes_layers_without_kv_cache() {
        let masked = mask_kv_elems(vec![2048; 8], &[3, 7]);
        assert_eq!(masked, vec![0, 0, 0, 2048, 0, 0, 0, 2048]);
    }

    #[test]
    fn mask_keeps_all_layers_when_kv_layers_empty() {
        let masked = mask_kv_elems(vec![2048; 4], &[]);
        assert_eq!(masked, vec![2048; 4]);
    }

    #[test]
    fn missing_head_count_yields_no_array() {
        let metadata = vec![u32_meta("qwen3.attention.key_length", 128)];
        let tensors = vec![tensor("blk.0.attn_k.weight")];
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        assert!(geom.kv_elems_per_layer.is_empty());
    }

    #[test]
    fn shard_applies_layer_global_start() {
        let metadata = [MetaKv {
            key: "aqd.layer_global_start".into(),
            value_type: GGUFValueType::U32 as u32,
            value_bytes: 32u32.to_le_bytes().to_vec(),
        }];
        let tensors = vec![tensor("blk.0.ssm_in.weight"), tensor("blk.3.attn_k.weight")];
        let geom = kv_geometry_from_parts(&metadata, &tensors);
        assert_eq!(geom.kv_layers, vec![35]);
    }
}
