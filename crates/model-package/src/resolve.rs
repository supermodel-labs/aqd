//! Resolve model-package.json from explicit path, GGUF sibling, or synthesized metadata.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use aqd_proto::{ModelInventoryEntry, WorkerHeartbeat};
use tracing::info;

use crate::ModelPackageManifest;

/// Standard sidecar filename co-located with GGUF weights.
pub const MANIFEST_FILENAME: &str = "model-package.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ManifestSource {
    ExplicitPath,
    AutoDiscovered,
    SynthesizedFromGguf,
    SynthesizedFromInventory,
}

#[derive(Debug, Clone)]
pub struct ResolvedManifest {
    pub manifest: ModelPackageManifest,
    pub source: ManifestSource,
}

/// Directory that owns `model-package.json` for these weights.
///
/// Nested layer installs:
/// - GGUF: `model/chunks/*.gguf` → `model/model-package.json`
/// - MLX: `model/layers-0-14/model.safetensors` → `model/model-package.json`
pub fn package_root_for_weights(path: &Path) -> PathBuf {
    let dir = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent()
            .unwrap_or(path)
            .to_path_buf()
    };
    if dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(is_nested_shard_dir)
    {
        dir.parent().unwrap_or(&dir).to_path_buf()
    } else {
        dir
    }
}

fn is_nested_shard_dir(name: &str) -> bool {
    if name.eq_ignore_ascii_case("chunks") {
        return true;
    }
    let Some(rest) = name.strip_prefix("layers-") else {
        return false;
    };
    let mut parts = rest.split('-');
    let Some(start) = parts.next() else {
        return false;
    };
    let Some(end) = parts.next() else {
        return false;
    };
    parts.next().is_none() && start.parse::<u32>().is_ok() && end.parse::<u32>().is_ok()
}

/// Path to `model-package.json` beside package weights (or one directory up from
/// a nested shard folder).
pub fn sibling_manifest_path(weights_path: &Path) -> Option<PathBuf> {
    Some(package_root_for_weights(weights_path).join(MANIFEST_FILENAME))
}

/// Manifest path for a draft GGUF in a sibling model directory under the same `out_dir`.
///
/// Example: target `models/Qwen3-8B-Q4_K_M/target.gguf` → `../Qwen3-0.6B-Q4_K_M/Qwen3-0.6B-Q4_K_M.gguf`
pub fn speculative_draft_sibling_path(draft_filename: &str) -> String {
    let draft_id = draft_filename.trim_end_matches(".gguf");
    format!("../{draft_id}/{draft_filename}")
}

/// Resolve `speculative_draft.draft_model_path` relative to the target GGUF directory.
pub fn resolve_speculative_draft_path(target_gguf: &Path, draft_model_path: &str) -> PathBuf {
    let path = Path::new(draft_model_path);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    let joined = target_gguf
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .join(path);
    normalize_path(joined)
}

fn normalize_path(path: PathBuf) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// Whether this manifest supports layer-split planning (certified split points).
pub fn supports_layer_split(manifest: &ModelPackageManifest) -> bool {
    !manifest.valid_split_layers.is_empty()
}

/// Build a minimal manifest for single-node planning (no certified splits).
pub fn synthesize_minimal(
    model_id: impl Into<String>,
    total_bytes: u64,
    n_layers: u32,
    hidden_dim: u32,
    n_kv_heads: u32,
    n_attn_heads: Option<u32>,
    head_dim: Option<u32>,
    head_dim_v: Option<u32>,
    kv_layers: Vec<u32>,
    gguf_filename: impl Into<String>,
) -> ModelPackageManifest {
    let model_id = model_id.into();
    let gguf_filename = gguf_filename.into();
    ModelPackageManifest {
        model_id: model_id.clone(),
        family: "unknown".into(),
        total_bytes,
        n_layers,
        hidden_dim,
        n_kv_heads,
        n_attn_heads,
        head_dim,
        head_dim_v,
        kv_layers,
        kv_elems_per_layer: Vec::new(),
        vocab_size: 0,
        valid_split_layers: vec![],
        shards: vec![crate::ShardRef {
            path: gguf_filename,
            layer_start: 0,
            layer_end: n_layers.saturating_sub(1),
            bytes: total_bytes,
            shard_kind: None,
            sha256: None,
            weight_samples: Vec::new(),
        }],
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

/// Inputs for GGUF-derived synthesis (from runtime probe or worker heartbeat).
#[derive(Debug, Clone)]
pub struct GgufProbeInput {
    pub model_id: Option<String>,
    pub total_bytes: u64,
    pub n_layers: u32,
    pub hidden_dim: u32,
    pub n_kv_heads: u32,
    pub n_attn_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub head_dim_v: Option<u32>,
    pub kv_layers: Vec<u32>,
    /// Per-layer KV elements per token; empty when the GGUF could not supply it.
    pub kv_elems_per_layer: Vec<u32>,
    pub gguf_filename: String,
}

fn load_if_exists(path: &Path) -> Result<Option<ModelPackageManifest>> {
    if !path.is_file() {
        return Ok(None);
    }
    ModelPackageManifest::from_file(path)
        .map(Some)
        .with_context(|| format!("parse manifest {}", path.display()))
}

/// Gateway/worker resolution: explicit manifest path, then sibling of GGUF, then probe synthesis.
pub fn resolve_manifest(
    explicit_manifest: Option<&Path>,
    model_gguf: Option<&Path>,
    default_model_id: &str,
    gguf_probe: Option<GgufProbeInput>,
) -> Result<Option<ResolvedManifest>> {
    if let Some(path) = explicit_manifest {
        if let Some(manifest) = load_if_exists(path)? {
            info!(path = %path.display(), "loaded model manifest (explicit)");
            return Ok(Some(ResolvedManifest {
                manifest,
                source: ManifestSource::ExplicitPath,
            }));
        }
        tracing::warn!(
            path = %path.display(),
            "explicit model manifest not found; gateway will synthesize from worker heartbeats when possible"
        );
    }

    if let Some(gguf) = model_gguf {
        if let Some(sibling) = sibling_manifest_path(gguf) {
            if let Some(manifest) = load_if_exists(&sibling)? {
                info!(path = %sibling.display(), "loaded model manifest (auto-discovered)");
                return Ok(Some(ResolvedManifest {
                    manifest,
                    source: ManifestSource::AutoDiscovered,
                }));
            }
        }

        if let Some(probe) = gguf_probe {
            let model_id = probe
                .model_id
                .clone()
                .unwrap_or_else(|| default_model_id.to_string());
            info!(
                gguf = %gguf.display(),
                %model_id,
                "synthesized model manifest from GGUF metadata (single-node; no layer splits)"
            );
            let mut manifest = synthesize_minimal(
                model_id,
                probe.total_bytes,
                probe.n_layers,
                probe.hidden_dim,
                probe.n_kv_heads,
                probe.n_attn_heads,
                probe.head_dim,
                probe.head_dim_v,
                probe.kv_layers,
                probe.gguf_filename,
            );
            manifest.kv_elems_per_layer = probe.kv_elems_per_layer;
            return Ok(Some(ResolvedManifest {
                manifest,
                source: ManifestSource::SynthesizedFromGguf,
            }));
        }
    }

    Ok(None)
}

/// Synthesize a minimal manifest from worker heartbeats when gateway has no file/probe.
pub fn synthesize_from_inventory(
    workers: &HashMap<uuid::Uuid, WorkerHeartbeat>,
    model_id: &str,
) -> Option<ResolvedManifest> {
    let mut best: Option<&ModelInventoryEntry> = None;
    for worker in workers.values() {
        for entry in &worker.model_inventory {
            if entry.model_id != model_id {
                continue;
            }
            best = Some(match best {
                None => entry,
                Some(prev) if entry.bytes_loaded > prev.bytes_loaded => entry,
                Some(prev) => prev,
            });
        }
    }

    let entry = best?;
    let n_layers = entry.n_layers?;
    let hidden_dim = entry.hidden_dim?;
    let n_kv_heads = entry.n_kv_heads.unwrap_or(1);
    let gguf_filename = entry
        .gguf_path
        .as_deref()
        .and_then(|p| Path::new(p).file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf");

    Some(ResolvedManifest {
        manifest: synthesize_minimal(
            model_id,
            entry.bytes_loaded,
            n_layers,
            hidden_dim,
            n_kv_heads,
            None,
            None,
            None,
            Vec::new(),
            gguf_filename,
        ),
        source: ManifestSource::SynthesizedFromInventory,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn discovers_sibling_manifest() {
        let dir = TempDir::new().unwrap();
        let gguf = dir.path().join("model.gguf");
        std::fs::File::create(&gguf).unwrap();
        let manifest_path = dir.path().join(MANIFEST_FILENAME);
        std::fs::write(
            &manifest_path,
            include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json"),
        )
        .unwrap();

        let resolved = resolve_manifest(None, Some(&gguf), "test-model", None)
            .unwrap()
            .unwrap();
        assert_eq!(resolved.source, ManifestSource::AutoDiscovered);
        assert_eq!(resolved.manifest.model_id, "qwen2.5-0.5b-instruct-q4_k_m");
    }

    #[test]
    fn sibling_manifest_path_walks_up_from_chunks_dir() {
        let dir = TempDir::new().unwrap();
        let chunks = dir.path().join("chunks");
        std::fs::create_dir(&chunks).unwrap();
        let gguf = chunks.join("model-layers-0-4.gguf");
        std::fs::File::create(&gguf).unwrap();
        assert_eq!(
            sibling_manifest_path(&gguf).as_deref(),
            Some(dir.path().join(MANIFEST_FILENAME).as_path())
        );
    }

    #[test]
    fn sibling_manifest_path_walks_up_from_mlx_layer_shard() {
        let dir = TempDir::new().unwrap();
        let shard_dir = dir.path().join("layers-0-14");
        std::fs::create_dir(&shard_dir).unwrap();
        let weights = shard_dir.join("model.safetensors");
        std::fs::File::create(&weights).unwrap();
        let expected = dir.path().join(MANIFEST_FILENAME);
        assert_eq!(
            sibling_manifest_path(&weights).as_deref(),
            Some(expected.as_path())
        );
        assert_eq!(
            sibling_manifest_path(&shard_dir).as_deref(),
            Some(expected.as_path())
        );
    }

    #[test]
    fn resolves_relative_speculative_draft_path() {
        let dir = TempDir::new().unwrap();
        let target = dir.path().join("target.gguf");
        std::fs::File::create(&target).unwrap();
        let draft = dir.path().join("draft.gguf");
        std::fs::File::create(&draft).unwrap();

        let resolved = super::resolve_speculative_draft_path(&target, "draft.gguf");
        assert_eq!(resolved, draft);

        let nested = dir.path().join("nested");
        std::fs::create_dir(&nested).unwrap();
        let nested_draft = nested.join("small.gguf");
        std::fs::File::create(&nested_draft).unwrap();
        let resolved = super::resolve_speculative_draft_path(&target, "nested/small.gguf");
        assert_eq!(resolved, nested_draft);

        let sibling = dir.path().join("Qwen3-8B-Q4_K_M");
        std::fs::create_dir(&sibling).unwrap();
        let target = sibling.join("Qwen3-8B-Q4_K_M.gguf");
        std::fs::File::create(&target).unwrap();
        let draft_dir = dir.path().join("Qwen3-0.6B-Q4_K_M");
        std::fs::create_dir(&draft_dir).unwrap();
        let sibling_draft = draft_dir.join("Qwen3-0.6B-Q4_K_M.gguf");
        std::fs::File::create(&sibling_draft).unwrap();
        let resolved = super::resolve_speculative_draft_path(
            &target,
            &super::speculative_draft_sibling_path("Qwen3-0.6B-Q4_K_M.gguf"),
        );
        assert_eq!(resolved, sibling_draft);
    }

    #[test]
    fn synthesizes_when_no_json() {
        let dir = TempDir::new().unwrap();
        let gguf = dir.path().join("foo.gguf");
        let mut f = std::fs::File::create(&gguf).unwrap();
        f.write_all(b"fake").unwrap();

        let resolved = resolve_manifest(
            None,
            Some(&gguf),
            "my-model",
            Some(GgufProbeInput {
                model_id: None,
                total_bytes: 1024,
                n_layers: 12,
                hidden_dim: 512,
                n_kv_heads: 2,
                n_attn_heads: None,
                head_dim: None,
                head_dim_v: None,
                kv_layers: vec![],
                kv_elems_per_layer: vec![],
                gguf_filename: "foo.gguf".into(),
            }),
        )
        .unwrap()
        .unwrap();
        assert_eq!(resolved.source, ManifestSource::SynthesizedFromGguf);
        assert!(resolved.manifest.valid_split_layers.is_empty());
    }
}
