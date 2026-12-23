//! Local GGUF integrity: verify catalog `weight_samples` against the file on disk.
//!
//! This is not remote attestation (no gateway challenge). It is enough to refuse
//! `--local-listen` when the loaded weights do not match `model-package.json`.

use std::path::Path;

use anyhow::{bail, Context, Result};
use aqd_model_package::{
    read_file_chunk, sha256_file, sibling_manifest_path, weight_samples_are_valid,
    weight_samples_for_stage, ModelPackageManifest, MANIFEST_FILENAME,
};
use sha2::{Digest, Sha256};
use tracing::{info, warn};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalIntegrity {
    pub samples_checked: usize,
}

/// Read every catalog sample for this stage from `load_path` and check SHA-256.
///
/// Missing samples/manifest: skip (dev GGUFs without a package). Mismatch: error.
pub fn verify_local_integrity(
    load_path: &Path,
    manifest_gguf: &Path,
    stage_index: Option<u32>,
) -> Result<LocalIntegrity> {
    let Some(manifest_path) = local_manifest_path(manifest_gguf) else {
        warn!(
            path = %manifest_gguf.display(),
            "no model-package.json beside weights; skipping local weight-sample check"
        );
        return Ok(LocalIntegrity { samples_checked: 0 });
    };
    if !manifest_path.is_file() {
        warn!(
            path = %manifest_path.display(),
            "model-package.json missing; skipping local weight-sample check"
        );
        return Ok(LocalIntegrity { samples_checked: 0 });
    }

    let manifest = ModelPackageManifest::from_file(&manifest_path)
        .with_context(|| format!("load {}", manifest_path.display()))?;
    if manifest.is_mlx() {
        return verify_mlx_source_hash(load_path, &manifest);
    }
    let samples = weight_samples_for_stage(&manifest, stage_index);
    if !weight_samples_are_valid(samples) {
        warn!(
            path = %manifest_path.display(),
            "manifest has no usable weight_samples; skipping local sample check"
        );
        return Ok(LocalIntegrity { samples_checked: 0 });
    }

    for (index, sample) in samples.iter().enumerate() {
        let chunk = read_file_chunk(load_path, sample.offset, sample.len).with_context(|| {
            format!(
                "read weight sample {index} at offset {} from {}",
                sample.offset,
                load_path.display()
            )
        })?;
        let got = hex::encode(Sha256::digest(&chunk));
        if !got.eq_ignore_ascii_case(sample.sha256.trim()) {
            bail!(
                "local weight sample {index} mismatch at offset {}: expected {}, got {got}",
                sample.offset,
                sample.sha256
            );
        }
    }

    info!(
        path = %load_path.display(),
        samples = samples.len(),
        "verified local GGUF against manifest weight_samples"
    );
    Ok(LocalIntegrity {
        samples_checked: samples.len(),
    })
}

fn local_manifest_path(path: &Path) -> Option<std::path::PathBuf> {
    if path.is_dir() {
        let nested = path.join(MANIFEST_FILENAME);
        if nested.is_file() {
            return Some(nested);
        }
    }
    sibling_manifest_path(path)
}

fn verify_mlx_source_hash(
    load_path: &Path,
    manifest: &ModelPackageManifest,
) -> Result<LocalIntegrity> {
    let Some(source) = manifest.source_weights.as_ref() else {
        warn!("MLX package has no source_weights; skipping local hash check");
        return Ok(LocalIntegrity { samples_checked: 0 });
    };
    let expected = source.sha256.trim();
    if expected.is_empty() {
        warn!("MLX source_weights missing sha256; skipping local hash check");
        return Ok(LocalIntegrity { samples_checked: 0 });
    }
    let file = if load_path.is_file() {
        load_path.to_path_buf()
    } else {
        let named = load_path.join(&source.path);
        if named.is_file() {
            named
        } else {
            load_path.join("model.safetensors")
        }
    };
    let got = sha256_file(&file).with_context(|| format!("hash {}", file.display()))?;
    digest_matches_expected(&file, expected, &got)?;
    Ok(LocalIntegrity { samples_checked: 1 })
}

/// Compare a digest already computed for this package. Does not read the weights again.
pub fn verify_mlx_known_digest(manifest_gguf: &Path, digest: &str) -> Result<LocalIntegrity> {
    let Some(manifest_path) = local_manifest_path(manifest_gguf) else {
        warn!(
            path = %manifest_gguf.display(),
            "no model-package.json beside weights; skipping local MLX hash check"
        );
        return Ok(LocalIntegrity { samples_checked: 0 });
    };
    if !manifest_path.is_file() {
        warn!(
            path = %manifest_path.display(),
            "model-package.json missing; skipping local MLX hash check"
        );
        return Ok(LocalIntegrity { samples_checked: 0 });
    }
    let manifest = ModelPackageManifest::from_file(&manifest_path)
        .with_context(|| format!("load {}", manifest_path.display()))?;
    let Some(source) = manifest.source_weights.as_ref() else {
        warn!("MLX package has no source_weights; skipping local hash check");
        return Ok(LocalIntegrity { samples_checked: 0 });
    };
    let expected = source.sha256.trim();
    if expected.is_empty() {
        warn!("MLX source_weights missing sha256; skipping local hash check");
        return Ok(LocalIntegrity { samples_checked: 0 });
    }
    let file = manifest_gguf.join(&source.path);
    digest_matches_expected(&file, expected, digest)?;
    Ok(LocalIntegrity { samples_checked: 1 })
}

fn digest_matches_expected(file: &Path, expected: &str, got: &str) -> Result<()> {
    if !got.eq_ignore_ascii_case(expected) {
        bail!(
            "local MLX weight hash mismatch for {}: expected {expected}, got {got}",
            file.display()
        );
    }
    info!(path = %file.display(), "verified local MLX weights against manifest");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_model_package::{
        generate_weight_samples, sha256_file, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN,
    };
    use std::io::Write;

    fn write_gguf_and_manifest(dir: &Path, bytes: &[u8]) -> (std::path::PathBuf, Vec<u8>) {
        let gguf = dir.join("model.gguf");
        std::fs::write(&gguf, bytes).unwrap();
        let samples =
            generate_weight_samples(&gguf, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN).unwrap();
        let manifest = serde_json::json!({
            "model_id": "test-model",
            "family": "test",
            "total_bytes": bytes.len(),
            "n_layers": 2,
            "hidden_dim": 8,
            "n_kv_heads": 2,
            "vocab_size": 32,
            "shards": [],
            "valid_split_layers": [],
            "weight_samples": samples,
        });
        std::fs::write(dir.join("model-package.json"), manifest.to_string()).unwrap();
        (gguf, bytes.to_vec())
    }

    #[test]
    fn accepts_matching_samples() {
        let dir = tempfile::tempdir().unwrap();
        let mut bytes = vec![0u8; (WEIGHT_SAMPLE_LEN as usize) * 3];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let (gguf, _) = write_gguf_and_manifest(dir.path(), &bytes);
        let result = verify_local_integrity(&gguf, &gguf, None).unwrap();
        assert_eq!(result.samples_checked, WEIGHT_SAMPLE_COUNT as usize);
    }

    #[test]
    fn rejects_tampered_file() {
        let dir = tempfile::tempdir().unwrap();
        let mut bytes = vec![0u8; (WEIGHT_SAMPLE_LEN as usize) * 3];
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let (gguf, _) = write_gguf_and_manifest(dir.path(), &bytes);
        let mut file = std::fs::OpenOptions::new().write(true).open(&gguf).unwrap();
        file.write_all(&[0xff, 0xff, 0xff, 0xff]).unwrap();
        drop(file);
        let err = verify_local_integrity(&gguf, &gguf, None).unwrap_err();
        assert!(
            err.to_string().contains("mismatch"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn skips_when_no_manifest() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("orphan.gguf");
        std::fs::write(&gguf, vec![1u8; 1024]).unwrap();
        let result = verify_local_integrity(&gguf, &gguf, None).unwrap();
        assert_eq!(result.samples_checked, 0);
    }

    #[test]
    fn verifies_mlx_source_hash_for_file_or_dir() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("model.safetensors");
        std::fs::write(&weights, b"fake-mlx-weights").unwrap();
        let digest = sha256_file(&weights).unwrap();
        let manifest = serde_json::json!({
            "model_id": "test-mlx",
            "family": "test",
            "total_bytes": 16,
            "n_layers": 2,
            "hidden_dim": 8,
            "n_kv_heads": 2,
            "vocab_size": 32,
            "shards": [],
            "valid_split_layers": [],
            "package_format": "mlx-package-v1",
            "engine": "mlx",
            "source_weights": {
                "path": "model.safetensors",
                "bytes": 16,
                "sha256": digest,
            }
        });
        std::fs::write(dir.path().join("model-package.json"), manifest.to_string()).unwrap();
        assert_eq!(
            verify_local_integrity(&weights, &weights, None)
                .unwrap()
                .samples_checked,
            1
        );
        assert_eq!(
            verify_local_integrity(dir.path(), dir.path(), None)
                .unwrap()
                .samples_checked,
            1
        );
    }
}
