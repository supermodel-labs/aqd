//! Physical GGUF splitting into layer-aligned standalone shards.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use aqd_model_package::{
    enrich_hybrid_manifest, plan_midpoint_shards, plan_shards_at_layer, sha256_file,
    ModelPackageManifest, ShardRef, SplitPlan,
};

use crate::gguf_io::GgufFile;
use crate::layer_slice::{
    has_moe_layers, is_embedding_tensor_name, is_hc_head_tensor_name, is_lm_head_tensor_name,
    is_output_norm_tensor_name, leading_dense_block_count, split_layer_gguf,
};

/// Split a GGUF into layer-aligned shard files and return manifest entries with real paths/bytes.
pub fn split_gguf(
    source: &Path,
    plan: &SplitPlan,
    out_dir: &Path,
    force: bool,
) -> Result<Vec<ShardRef>> {
    std::fs::create_dir_all(out_dir).with_context(|| format!("create {}", out_dir.display()))?;

    let expected = plan.shards.len();
    if expected < 2 {
        anyhow::bail!("layer_slice split requires at least 2 shards, got {expected}");
    }

    let existing: Vec<PathBuf> = plan
        .shards
        .iter()
        .map(|s| out_dir.join(&s.path))
        .filter(|p| p.is_file())
        .collect();
    if existing.len() == expected && !force && existing_shards_loadable(&existing)? {
        println!(
            "shard files already exist and look valid; use --force to re-split from {}",
            source.display()
        );
        return shard_refs_from_existing(&plan.shards, &existing);
    }
    for path in &existing {
        if path.is_file() {
            std::fs::remove_file(path)
                .with_context(|| format!("remove stale shard {}", path.display()))?;
        }
    }

    remove_legacy_storage_splits(out_dir, source)?;
    remove_unplanned_layer_shards(out_dir, plan)?;

    split_layer_gguf(source, plan, out_dir)
}

fn existing_shards_loadable(paths: &[PathBuf]) -> Result<bool> {
    let last = paths.len().saturating_sub(1);
    for (idx, path) in paths.iter().enumerate() {
        let gguf = GgufFile::open(path)?;
        let has_emb = gguf
            .tensors
            .iter()
            .any(|t| is_embedding_tensor_name(&t.name));
        let has_norm = gguf
            .tensors
            .iter()
            .any(|t| is_output_norm_tensor_name(&t.name));
        let has_tail = has_norm
            || gguf
                .tensors
                .iter()
                .any(|t| is_lm_head_tensor_name(&t.name) || is_hc_head_tensor_name(&t.name));
        let has_blk = gguf.tensors.iter().any(|t| t.name.starts_with("blk."));
        if !has_emb && !has_blk {
            tracing::warn!(
                path = %path.display(),
                "shard missing transformer blocks or embeddings; needs re-split"
            );
            return Ok(false);
        }
        if idx == last && !has_tail {
            tracing::warn!(
                path = %path.display(),
                "final shard missing output head; needs re-split"
            );
            return Ok(false);
        }
        if idx != last && has_norm {
            tracing::warn!(
                path = %path.display(),
                "non-final shard still has output_norm; re-split for pre-norm boundary export"
            );
            return Ok(false);
        }
        if gguf
            .metadata
            .iter()
            .any(|entry| {
                entry.key == "split.no"
                    || entry.key == "split.count"
                    || entry.key == "split.tensors.count"
            })
        {
            tracing::warn!(
                path = %path.display(),
                "shard still has llama.cpp split.* keys; re-split so load is not treated as a storage split"
            );
            return Ok(false);
        }
        if idx > 0 && !gguf_has_layer_global_start(&gguf.metadata) {
            tracing::warn!(
                path = %path.display(),
                "downstream shard missing aqd.layer_global_start; re-split with patched gguf-shard"
            );
            return Ok(false);
        }
        if let Some((key, len, n_layer)) = gguf_unsliced_per_layer_array(&gguf) {
            tracing::warn!(
                path = %path.display(),
                key = %key,
                array_len = len,
                n_layer,
                "shard carries a full-model per-layer array; re-split with patched gguf-shard"
            );
            return Ok(false);
        }
        if let Some((declared, observed)) = gguf_dense_lead_mismatch(&gguf) {
            tracing::warn!(
                path = %path.display(),
                declared,
                observed,
                "shard leading_dense_block_count not rebased onto local blk.0; re-split with patched gguf-shard"
            );
            return Ok(false);
        }
        let nextn_layers = gguf_nextn_predict_layers(&gguf.metadata);
        if idx != last && nextn_layers != 0 {
            tracing::warn!(
                path = %path.display(),
                nextn_layers,
                "non-final shard still advertises nextn_predict_layers; re-split with patched gguf-shard"
            );
            return Ok(false);
        }
    }
    Ok(true)
}

fn gguf_has_layer_global_start(metadata: &[crate::gguf_io::MetaKv]) -> bool {
    metadata
        .iter()
        .any(|entry| entry.key == "aqd.layer_global_start")
}

/// `Some((key, len, n_layer))` when a shard still carries an unsliced per-layer
/// array, which llama.cpp rejects outright.
///
/// A per-layer array can never be longer than `n_layer()`, and no other
/// `<arch>.*` array is either (`*.rope.dimension_sections` is 4), so "longer
/// than `n_layer()`" identifies a stale full-model array without needing the
/// source GGUF.
fn gguf_unsliced_per_layer_array(gguf: &GgufFile) -> Option<(String, u64, u32)> {
    let n_layer = GgufFile::n_layer(&gguf.metadata)?;
    let prefix = format!("{}.", GgufFile::architecture(&gguf.metadata)?);
    gguf.metadata.iter().find_map(|entry| {
        if !entry.key.starts_with(&prefix) {
            return None;
        }
        let len = GgufFile::scalar_array_len(entry)?;
        (len > u64::from(n_layer)).then(|| (entry.key.clone(), len, n_layer))
    })
}

/// `Some((declared, observed))` when a MoE shard's `.leading_dense_block_count`
/// disagrees with the layers it actually contains.
fn gguf_dense_lead_mismatch(gguf: &GgufFile) -> Option<(u32, u32)> {
    let names: Vec<&str> = gguf.tensors.iter().map(|t| t.name.as_str()).collect();
    if !has_moe_layers(&names) {
        return None;
    }
    let declared = gguf_leading_dense_block_count(&gguf.metadata)?;
    let observed = leading_dense_block_count(&names);
    (declared != observed).then_some((declared, observed))
}

fn gguf_leading_dense_block_count(metadata: &[crate::gguf_io::MetaKv]) -> Option<u32> {
    metadata
        .iter()
        .find(|entry| {
            entry.key.ends_with(".leading_dense_block_count")
                && entry.value_type == gguf_rs_lib::format::types::GGUFValueType::U32 as u32
                && entry.value_bytes.len() == 4
        })
        .map(|entry| {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&entry.value_bytes);
            u32::from_le_bytes(buf)
        })
}

fn gguf_nextn_predict_layers(metadata: &[crate::gguf_io::MetaKv]) -> u32 {
    metadata
        .iter()
        .find(|entry| {
            entry.key.ends_with(".nextn_predict_layers")
                && entry.value_type == gguf_rs_lib::format::types::GGUFValueType::U32 as u32
                && entry.value_bytes.len() == 4
        })
        .map(|entry| {
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&entry.value_bytes);
            u32::from_le_bytes(buf)
        })
        .unwrap_or(0)
}

fn shard_refs_from_existing(plan_shards: &[ShardRef], paths: &[PathBuf]) -> Result<Vec<ShardRef>> {
    let mut out = Vec::with_capacity(paths.len());
    for (path, plan_shard) in paths.iter().zip(plan_shards.iter()) {
        let bytes = std::fs::metadata(path)
            .with_context(|| format!("stat {}", path.display()))?
            .len();
        let sha256 = sha256_file(path).with_context(|| format!("hash shard {}", path.display()))?;
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("shard path filename")?;
        out.push(ShardRef {
            path: filename.to_string(),
            layer_start: plan_shard.layer_start,
            layer_end: plan_shard.layer_end,
            bytes,
            shard_kind: plan_shard
                .shard_kind
                .clone()
                .or_else(|| Some(aqd_model_package::SHARD_KIND_LAYER_SLICE.to_string())),
            sha256: Some(sha256),
            weight_samples: Vec::new(),
        });
    }
    Ok(out)
}

/// Remove old `llama-gguf-split` storage parts so they are not confused with layer shards.
fn remove_legacy_storage_splits(out_dir: &Path, source: &Path) -> Result<()> {
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let pattern = format!("{stem}-split");
    let entries =
        std::fs::read_dir(out_dir).with_context(|| format!("read {}", out_dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_some_and(|e| e == "gguf")
            && path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with(&pattern) && n.contains("-of-"))
        {
            std::fs::remove_file(&path)
                .with_context(|| format!("remove legacy storage shard {}", path.display()))?;
        }
    }
    Ok(())
}

/// Drop leftover `*-layers-*.gguf` files that are not in the current plan
/// (for example `…-00001-of-00003-layers-0-24.gguf` after the stem was fixed).
fn remove_unplanned_layer_shards(out_dir: &Path, plan: &SplitPlan) -> Result<()> {
    let keep: std::collections::HashSet<&str> = plan
        .shards
        .iter()
        .map(|shard| shard.path.as_str())
        .collect();
    let entries =
        std::fs::read_dir(out_dir).with_context(|| format!("read {}", out_dir.display()))?;
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if !name.ends_with(".gguf") || !name.contains("-layers-") {
            continue;
        }
        if keep.contains(name) {
            continue;
        }
        std::fs::remove_file(&path)
            .with_context(|| format!("remove leftover layer shard {}", path.display()))?;
    }
    Ok(())
}

pub fn plan_and_split_midpoint(
    manifest: &ModelPackageManifest,
    source_gguf: &Path,
    out_dir: &Path,
    force: bool,
) -> Result<(SplitPlan, ModelPackageManifest)> {
    plan_and_split(manifest, source_gguf, out_dir, force, None)
}

pub fn plan_and_split(
    manifest: &ModelPackageManifest,
    source_gguf: &Path,
    out_dir: &Path,
    force: bool,
    split_layer: Option<u32>,
) -> Result<(SplitPlan, ModelPackageManifest)> {
    let name = source_gguf
        .file_name()
        .and_then(|n| n.to_str())
        .context("GGUF filename")?;
    if let Some(layer) = split_layer {
        anyhow::ensure!(
            layer >= 1 && layer < manifest.n_layers,
            "--split-layer {layer} out of range for n_layers={}",
            manifest.n_layers
        );
    }
    let plan = match split_layer {
        Some(layer) => plan_shards_at_layer(manifest, name, layer),
        None => plan_midpoint_shards(manifest, name),
    };
    let shards = split_gguf(source_gguf, &plan, out_dir, force)?;
    let mut updated = manifest.clone();
    updated.valid_split_layers = vec![plan.split_layer];
    updated.total_bytes = shards.iter().map(|s| s.bytes).sum();
    updated.shards = shards;
    enrich_hybrid_manifest(&mut updated, out_dir, Some(source_gguf))?;
    Ok((plan, updated))
}
