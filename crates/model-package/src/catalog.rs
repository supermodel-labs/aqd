//! Load and validate multiple `model-package.json` files into a catalog.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use tracing::warn;

use crate::digest::{inventory_looks_mlx, package_contains_digest};
use crate::weight_attestation::weight_samples_are_valid;
use crate::{
    is_valid_sha256_hex, ModelPackageManifest, SHARD_KIND_LAYER_SLICE, WEIGHT_SAMPLE_COUNT,
};
use aqd_proto::ModelInventoryEntry;

/// Serving packages keyed by calling `model_id`. GGUF and MLX may share an id.
#[derive(Debug, Clone, Default)]
pub struct ModelCatalog {
    by_id: HashMap<String, Vec<ModelPackageManifest>>,
}

impl ModelCatalog {
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    pub fn package_count(&self) -> usize {
        self.by_id.values().map(|packages| packages.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }

    pub fn contains_key(&self, model_id: &str) -> bool {
        self.by_id.contains_key(model_id)
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.by_id.keys()
    }

    pub fn values(&self) -> impl Iterator<Item = &ModelPackageManifest> {
        self.by_id.values().flatten()
    }

    pub fn packages(&self, model_id: &str) -> &[ModelPackageManifest] {
        self.by_id
            .get(model_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    pub fn primary(&self, model_id: &str) -> Option<&ModelPackageManifest> {
        primary_package(self.packages(model_id))
    }

    pub fn matching_inventory(
        &self,
        entry: &ModelInventoryEntry,
    ) -> Option<&ModelPackageManifest> {
        matching_package(self.packages(&entry.model_id), entry)
    }

    pub fn insert_package(&mut self, manifest: ModelPackageManifest) {
        let id = manifest.model_id.clone();
        let engine = package_engine(&manifest);
        let packages = self.by_id.entry(id).or_default();
        if let Some(existing) = packages
            .iter_mut()
            .find(|package| package_engine(package) == engine)
        {
            *existing = manifest;
        } else {
            packages.push(manifest);
        }
    }

    /// Keep the first package for this `model_id` + engine (runtime overlay).
    pub fn insert_keep(&mut self, manifest: ModelPackageManifest) {
        let engine = package_engine(&manifest);
        let packages = self.by_id.entry(manifest.model_id.clone()).or_default();
        if packages
            .iter()
            .any(|package| package_engine(package) == engine)
        {
            return;
        }
        packages.push(manifest);
    }
}

/// `gguf` (default llama.cpp package) or `mlx`.
pub fn package_engine(manifest: &ModelPackageManifest) -> &'static str {
    if manifest.is_mlx() {
        "mlx"
    } else {
        "gguf"
    }
}

/// Prefer the GGUF serving package when both exist; otherwise the only package.
pub fn primary_package(packages: &[ModelPackageManifest]) -> Option<&ModelPackageManifest> {
    packages
        .iter()
        .find(|package| !package.is_mlx())
        .or_else(|| packages.first())
}

/// Pick the serving package whose bytes the worker actually loaded.
pub fn matching_package<'a>(
    packages: &'a [ModelPackageManifest],
    entry: &ModelInventoryEntry,
) -> Option<&'a ModelPackageManifest> {
    if let Some(digest) = entry.weight_sha256.as_deref() {
        if let Some(package) = packages
            .iter()
            .find(|package| package_contains_digest(package, digest))
        {
            return Some(package);
        }
    }
    if inventory_looks_mlx(entry) {
        return packages
            .iter()
            .find(|package| package.is_mlx())
            .or_else(|| packages.first());
    }
    packages
        .iter()
        .find(|package| !package.is_mlx())
        .or_else(|| packages.first())
}

/// Load manifests from explicit file paths. Duplicate `model_id`+engine is an error.
pub fn load_manifest_paths(
    paths: &[impl AsRef<Path>],
) -> Result<ModelCatalog> {
    let mut catalog = ModelCatalog::default();
    for path in paths {
        let path = path.as_ref();
        let manifest = ModelPackageManifest::from_file(path)
            .with_context(|| format!("load manifest {}", path.display()))?;
        validate_manifest(&manifest)
            .with_context(|| format!("invalid manifest {}", path.display()))?;
        let engine = package_engine(&manifest);
        if catalog
            .packages(&manifest.model_id)
            .iter()
            .any(|existing| package_engine(existing) == engine)
        {
            bail!(
                "duplicate model_id {:?} ({engine}) in {}",
                manifest.model_id,
                path.display()
            );
        }
        catalog.insert_package(manifest);
    }
    Ok(catalog)
}

/// Load every `*.json` file in a directory (non-recursive). Later files win on the same engine.
pub fn load_manifest_dir(dir: impl AsRef<Path>) -> Result<ModelCatalog> {
    let dir = dir.as_ref();
    if !dir.is_dir() {
        bail!("manifest directory does not exist: {}", dir.display());
    }
    let mut catalog = ModelCatalog::default();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("read manifest dir {}", dir.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    entries.sort();
    for path in entries {
        let manifest = ModelPackageManifest::from_file(&path)
            .with_context(|| format!("load manifest {}", path.display()))?;
        validate_manifest(&manifest)
            .with_context(|| format!("invalid manifest {}", path.display()))?;
        let engine = package_engine(&manifest);
        if catalog
            .packages(&manifest.model_id)
            .iter()
            .any(|existing| package_engine(existing) == engine)
        {
            warn!(
                model_id = %manifest.model_id,
                engine,
                path = %path.display(),
                "manifest directory: duplicate model_id+engine; keeping later file"
            );
        }
        catalog.insert_package(manifest);
    }
    Ok(catalog)
}

/// Merge `extra` into `base`. Same `model_id`+engine in `extra` overwrites `base`.
pub fn merge_catalogs(mut base: ModelCatalog, extra: ModelCatalog) -> ModelCatalog {
    for manifest in extra.by_id.into_values().flatten() {
        base.insert_package(manifest);
    }
    base
}

/// Structural checks for planner-ready manifests.
pub fn validate_manifest(manifest: &ModelPackageManifest) -> Result<()> {
    if manifest.model_id.trim().is_empty() {
        bail!("model_id must not be empty");
    }
    if manifest.n_layers == 0 {
        bail!("n_layers must be > 0");
    }
    if manifest.hidden_dim == 0 {
        bail!("hidden_dim must be > 0");
    }
    if manifest.n_kv_heads == 0 {
        bail!("n_kv_heads must be > 0");
    }
    if manifest.total_bytes == 0 && manifest.shards.is_empty() {
        bail!("total_bytes or shards required");
    }
    for layer in &manifest.valid_split_layers {
        if *layer == 0 || *layer >= manifest.n_layers {
            bail!(
                "valid_split_layers entry {layer} out of range for n_layers {}",
                manifest.n_layers
            );
        }
    }
    if manifest.shards.is_empty() {
        bail!("catalog manifest requires at least one shard entry");
    }
    for shard in &manifest.shards {
        if shard
            .sha256
            .as_ref()
            .filter(|h| is_valid_sha256_hex(h))
            .is_none()
        {
            bail!("shard {} missing valid sha256 digest", shard.path);
        }
    }
    if !weight_samples_are_valid(&manifest.weight_samples) {
        let physical_shards: Vec<_> = manifest
            .shards
            .iter()
            .filter(|shard| shard.shard_kind.as_deref() == Some(SHARD_KIND_LAYER_SLICE))
            .collect();
        if physical_shards.is_empty() {
            bail!(
                "catalog manifest requires at least {WEIGHT_SAMPLE_COUNT} weight_samples, got {}",
                manifest.weight_samples.len()
            );
        }
        for shard in physical_shards {
            if !weight_samples_are_valid(&shard.weight_samples) {
                bail!(
                    "physical shard {} requires at least {WEIGHT_SAMPLE_COUNT} weight_samples",
                    shard.path
                );
            }
        }
    }
    if let Some(source) = &manifest.source_weights {
        if !is_valid_sha256_hex(&source.sha256) {
            bail!("source_weights missing valid sha256 digest");
        }
        if manifest
            .shards
            .iter()
            .any(|shard| shard.shard_kind.as_deref() == Some(SHARD_KIND_LAYER_SLICE))
            && !weight_samples_are_valid(&manifest.weight_samples)
        {
            bail!("hybrid manifest requires package-level weight_samples for single-node workers");
        }
    }
    for sample in manifest.weight_samples.iter().chain(
        manifest
            .shards
            .iter()
            .flat_map(|shard| shard.weight_samples.iter()),
    ) {
        if !is_valid_sha256_hex(&sample.sha256) || sample.len == 0 {
            bail!(
                "weight sample at offset {} has invalid sha256 or zero len",
                sample.offset
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_proto::WeightSample;
    use tempfile::TempDir;

    fn sample_at(offset: u64) -> WeightSample {
        WeightSample {
            offset,
            len: 65536,
            sha256: "a".repeat(64),
        }
    }

    #[test]
    fn validate_requires_package_samples_for_hybrid_manifest() {
        let mut manifest = ModelPackageManifest {
            model_id: "qwen/test".into(),
            family: "qwen".into(),
            total_bytes: 1,
            n_layers: 2,
            hidden_dim: 1,
            n_kv_heads: 1,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 1,
            shards: vec![crate::ShardRef {
                path: "stage0.gguf".into(),
                layer_start: 0,
                layer_end: 0,
                bytes: 1,
                shard_kind: Some(SHARD_KIND_LAYER_SLICE.into()),
                sha256: Some("a".repeat(64)),
                weight_samples: (0..WEIGHT_SAMPLE_COUNT)
                    .map(|i| sample_at(i as u64 * 1000))
                    .collect(),
            }],
            valid_split_layers: vec![1],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: None,
            engine: None,
            weight_samples: vec![],
            source_weights: Some(crate::SourceWeights {
                path: "model.gguf".into(),
                bytes: 2,
                sha256: "b".repeat(64),
            }),
        };
        assert!(validate_manifest(&manifest).is_err());
        manifest.weight_samples = (0..WEIGHT_SAMPLE_COUNT)
            .map(|i| sample_at(i as u64 * 1000))
            .collect();
        validate_manifest(&manifest).unwrap();
    }

    #[test]
    fn validate_accepts_per_shard_weight_samples() {
        let mut manifest = ModelPackageManifest {
            model_id: "qwen/test".into(),
            family: "qwen".into(),
            total_bytes: 1,
            n_layers: 2,
            hidden_dim: 1,
            n_kv_heads: 1,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 1,
            shards: vec![crate::ShardRef {
                path: "stage0.gguf".into(),
                layer_start: 0,
                layer_end: 0,
                bytes: 1,
                shard_kind: Some(SHARD_KIND_LAYER_SLICE.into()),
                sha256: Some("a".repeat(64)),
                weight_samples: (0..WEIGHT_SAMPLE_COUNT)
                    .map(|i| sample_at(i as u64 * 1000))
                    .collect(),
            }],
            valid_split_layers: vec![1],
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
        validate_manifest(&manifest).unwrap();
        manifest.shards[0].weight_samples.clear();
        assert!(validate_manifest(&manifest).is_err());
    }

    #[test]
    fn loads_manifest_directory() {
        let dir = TempDir::new().unwrap();
        let a = dir.path().join("a.json");
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json")
            .replace("qwen2.5-0.5b-instruct-q4_k_m", "model-a");
        std::fs::write(&a, json).unwrap();
        let catalog = load_manifest_dir(dir.path()).unwrap();
        assert_eq!(catalog.len(), 1);
        assert!(catalog.contains_key("model-a"));
    }

    #[test]
    fn loads_gguf_and_mlx_packages_for_same_model_id() {
        let dir = TempDir::new().unwrap();
        let samples: Vec<WeightSample> = (0..WEIGHT_SAMPLE_COUNT)
            .map(|i| sample_at(i as u64 * 1000))
            .collect();
        let gguf = serde_json::json!({
            "model_id": "meta/demo",
            "family": "meta",
            "total_bytes": 2,
            "n_layers": 2,
            "hidden_dim": 8,
            "n_kv_heads": 1,
            "vocab_size": 32,
            "shards": [{
                "path": "a.gguf",
                "layer_start": 0,
                "layer_end": 1,
                "bytes": 2,
                "shard_kind": "layer_slice",
                "sha256": "a".repeat(64),
                "weight_samples": samples,
            }],
            "valid_split_layers": [1],
        });
        let mut mlx = gguf.clone();
        mlx["engine"] = serde_json::json!("mlx");
        mlx["package_format"] = serde_json::json!("mlx-package-v1");
        mlx["shards"][0]["path"] = serde_json::json!("layers-0-2/model.safetensors");
        mlx["shards"][0]["sha256"] = serde_json::json!("b".repeat(64));
        std::fs::write(dir.path().join("demo.json"), gguf.to_string()).unwrap();
        std::fs::write(dir.path().join("demo-mlx.json"), mlx.to_string()).unwrap();
        let catalog = load_manifest_dir(dir.path()).unwrap();
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog.package_count(), 2);
        assert!(!catalog.primary("meta/demo").unwrap().is_mlx());
        let mlx_entry = ModelInventoryEntry {
            model_id: "meta/demo".into(),
            bytes_loaded: 2,
            layer_start: Some(0),
            layer_end: Some(1),
            expert_start: None,
            expert_end: None,
            n_layers: Some(2),
            hidden_dim: Some(8),
            n_kv_heads: Some(1),
            gguf_path: None,
            shard_path: Some("/tmp/layers-0-2/model.safetensors".into()),
            weight_sha256: Some("b".repeat(64)),
        };
        assert!(catalog.matching_inventory(&mlx_entry).unwrap().is_mlx());
    }

    #[test]
    fn validate_rejects_empty_model_id() {
        let m = ModelPackageManifest {
            model_id: String::new(),
            family: "t".into(),
            total_bytes: 1,
            n_layers: 1,
            hidden_dim: 1,
            n_kv_heads: 1,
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
        assert!(validate_manifest(&m).is_err());
    }
}
