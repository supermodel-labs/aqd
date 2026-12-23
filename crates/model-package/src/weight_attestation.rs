//! Weight samples for live attestation: catalogs publish them, workers answer challenges from them. Checking the
//! answers is the hub's (aqd).

use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use aqd_proto::WeightSample;
use sha2::{Digest, Sha256};

use crate::{SourceWeights, SHARD_KIND_LAYER_SLICE};

pub const WEIGHT_SAMPLE_COUNT: u32 = 12;
pub const WEIGHT_SAMPLE_LEN: u32 = 65_536;

/// Deterministic sample offsets derived from the file digest (reproducible catalog).
pub fn generate_weight_samples(
    path: &Path,
    sample_count: u32,
    sample_len: u32,
) -> Result<Vec<WeightSample>> {
    generate_weight_samples_with_digest(path, sample_count, sample_len, None)
}

/// Same as [`generate_weight_samples`], but reuses an already-computed file SHA-256.
pub fn generate_weight_samples_with_digest(
    path: &Path,
    sample_count: u32,
    sample_len: u32,
    file_sha256: Option<&str>,
) -> Result<Vec<WeightSample>> {
    let file_len = std::fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    if file_len == 0 {
        bail!("cannot sample empty file {}", path.display());
    }
    let seed = match file_sha256.map(str::trim).filter(|s| !s.is_empty()) {
        Some(digest) => digest.to_string(),
        None => sha256_file(path)?,
    };
    let seed_bytes = hex::decode(&seed).context("decode file digest seed")?;
    let mut samples = Vec::with_capacity(sample_count as usize);
    for index in 0..sample_count {
        let offset = sample_offset(&seed_bytes, index, file_len, sample_len);
        let chunk = read_file_chunk(path, offset, sample_len)?;
        samples.push(WeightSample {
            offset,
            len: u32::try_from(chunk.len()).context("sample chunk length")?,
            sha256: sha256_bytes(&chunk),
        });
    }
    Ok(samples)
}

pub fn catalog_has_weight_samples(manifest: &crate::ModelPackageManifest) -> bool {
    if weight_samples_are_valid(&manifest.weight_samples) {
        return true;
    }
    manifest.shards.iter().any(|shard| {
        shard.shard_kind.as_deref() == Some(crate::SHARD_KIND_LAYER_SLICE)
            && weight_samples_are_valid(&shard.weight_samples)
    })
}

pub fn weight_samples_are_valid(samples: &[WeightSample]) -> bool {
    samples.len() >= WEIGHT_SAMPLE_COUNT as usize
        && samples
            .iter()
            .all(|s| is_valid_sample_sha256(&s.sha256) && s.len > 0)
}

/// Weight attestation samples for a worker stage (physical shards use per-shard offsets).
///
/// When `pipeline_stage` is set, never fall back to package-level samples for a
/// `layer_slice` shard — those offsets refer to the full GGUF and will fail against a half file.
pub fn weight_samples_for_stage<'a>(
    manifest: &'a crate::ModelPackageManifest,
    pipeline_stage: Option<u32>,
) -> &'a [WeightSample] {
    if let Some(stage) = pipeline_stage {
        let Some(shard) = manifest.shards.get(stage as usize) else {
            // Staged worker but catalog has no shard at this index — do not use full-file samples.
            return &[];
        };
        if weight_samples_are_valid(&shard.weight_samples) {
            return &shard.weight_samples;
        }
        // Logical/full-GGUF catalog entries may omit per-shard samples.
        if shard.shard_kind.as_deref() != Some(crate::SHARD_KIND_LAYER_SLICE) {
            return &manifest.weight_samples;
        }
        return &shard.weight_samples;
    }
    &manifest.weight_samples
}

/// Generate `weight_samples` for each on-disk `layer_slice` shard.
pub fn enrich_layer_slice_shard_weight_samples(
    manifest: &mut crate::ModelPackageManifest,
    model_dir: &Path,
) -> Result<()> {
    for shard in &mut manifest.shards {
        if shard.shard_kind.as_deref() != Some(crate::SHARD_KIND_LAYER_SLICE) {
            continue;
        }
        if weight_samples_are_valid(&shard.weight_samples) {
            continue;
        }
        let shard_path = model_dir.join(&shard.path);
        if !shard_path.is_file() {
            tracing::warn!(
                shard = %shard.path,
                "skipping weight_samples for missing shard file"
            );
            continue;
        }
        shard.weight_samples =
            generate_weight_samples(&shard_path, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN)?;
    }
    Ok(())
}

/// Enrich physical shard samples plus full-model `source_weights` and package-level samples.
pub fn enrich_hybrid_manifest(
    manifest: &mut crate::ModelPackageManifest,
    model_dir: &Path,
    source_gguf: Option<&Path>,
) -> Result<()> {
    enrich_layer_slice_shard_weight_samples(manifest, model_dir)?;
    let Some(source_path) = discover_source_gguf(manifest, model_dir, source_gguf)? else {
        return Ok(());
    };
    let bytes = std::fs::metadata(&source_path)
        .with_context(|| format!("stat {}", source_path.display()))?
        .len();
    let sha256 = sha256_file(&source_path)?;
    let filename = source_path
        .file_name()
        .and_then(|s| s.to_str())
        .context("source GGUF filename")?;
    manifest.source_weights = Some(SourceWeights {
        path: filename.to_string(),
        bytes,
        sha256,
    });
    if !weight_samples_are_valid(&manifest.weight_samples) {
        manifest.weight_samples =
            generate_weight_samples(&source_path, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN)?;
    }
    Ok(())
}

fn discover_source_gguf(
    manifest: &crate::ModelPackageManifest,
    model_dir: &Path,
    explicit: Option<&Path>,
) -> Result<Option<PathBuf>> {
    if let Some(path) = explicit {
        if path.is_file() {
            return Ok(Some(path.to_path_buf()));
        }
        bail!("source GGUF not found: {}", path.display());
    }
    if let Some(source) = &manifest.source_weights {
        let path = model_dir.join(&source.path);
        if path.is_file() {
            return Ok(Some(path));
        }
    }
    let shard_paths: HashSet<&str> = manifest
        .shards
        .iter()
        .filter(|shard| shard.shard_kind.as_deref() == Some(SHARD_KIND_LAYER_SLICE))
        .map(|shard| shard.path.as_str())
        .collect();
    let mut candidates: Vec<(u64, PathBuf)> = Vec::new();
    for entry in
        std::fs::read_dir(model_dir).with_context(|| format!("read {}", model_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|ext| ext == "gguf")
            && path.is_file()
            && path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| !shard_paths.contains(name))
        {
            let bytes = entry.metadata()?.len();
            candidates.push((bytes, path));
        }
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(candidates.into_iter().next().map(|(_, path)| path))
}

pub fn attestation_hash(chunk: &[u8], nonce: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(chunk);
    hasher.update(nonce.as_bytes());
    hex::encode(hasher.finalize())
}

fn is_valid_sample_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn sample_offset(seed: &[u8], index: u32, file_len: u64, sample_len: u32) -> u64 {
    if file_len <= sample_len as u64 {
        return 0;
    }
    let mut hasher = Sha256::new();
    hasher.update(seed);
    hasher.update(index.to_be_bytes());
    let digest = hasher.finalize();
    let max = file_len - sample_len as u64;
    u64::from_be_bytes(digest[..8].try_into().expect("8 byte slice")) % (max + 1)
}

pub fn read_file_chunk(path: &Path, offset: u64, len: u32) -> Result<Vec<u8>> {
    let file_len = std::fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    if offset >= file_len {
        bail!(
            "read offset {} beyond file end {} for {}",
            offset,
            file_len,
            path.display()
        );
    }
    let remaining = file_len - offset;
    let read_len = (len as u64).min(remaining) as usize;
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    file.seek(SeekFrom::Start(offset))
        .with_context(|| format!("seek {}", path.display()))?;
    let mut buf = vec![0u8; read_len];
    file.read_exact(&mut buf)
        .with_context(|| format!("read {} bytes at offset {offset}", path.display()))?;
    Ok(buf)
}

fn sha256_file(path: &Path) -> Result<String> {
    crate::digest::sha256_file(path)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn samples_are_deterministic() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("model.bin");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(&vec![0xABu8; 512 * 1024])
            .unwrap();
        let a = generate_weight_samples(&path, 4, 4096).unwrap();
        let b = generate_weight_samples(&path, 4, 4096).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.len(), 4);
    }

    #[test]
    fn stage_samples_do_not_fall_back_to_package_for_layer_slice() {
        use crate::{ModelPackageManifest, ShardRef, SHARD_KIND_LAYER_SLICE};
        use aqd_proto::WeightSample;

        let stage1_samples: Vec<_> = (0..WEIGHT_SAMPLE_COUNT)
            .map(|i| WeightSample {
                offset: 100 + u64::from(i),
                len: 65536,
                sha256: format!("{:064x}", i + 1),
            })
            .collect();
        let package_samples: Vec<_> = (0..WEIGHT_SAMPLE_COUNT)
            .map(|i| WeightSample {
                offset: 9_000_000 + u64::from(i),
                len: 65536,
                sha256: format!("{:064x}", i + 100),
            })
            .collect();

        let manifest = ModelPackageManifest {
            model_id: "qwen/qwen3.5-9b".into(),
            family: "qwen".into(),
            total_bytes: 6,
            n_layers: 32,
            hidden_dim: 1,
            n_kv_heads: 1,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 0,
            shards: vec![
                ShardRef {
                    path: "a.gguf".into(),
                    layer_start: 0,
                    layer_end: 15,
                    bytes: 1,
                    shard_kind: Some(SHARD_KIND_LAYER_SLICE.into()),
                    sha256: None,
                    weight_samples: vec![],
                },
                ShardRef {
                    path: "b.gguf".into(),
                    layer_start: 16,
                    layer_end: 31,
                    bytes: 1,
                    shard_kind: Some(SHARD_KIND_LAYER_SLICE.into()),
                    sha256: None,
                    weight_samples: stage1_samples.clone(),
                },
            ],
            valid_split_layers: vec![16],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: None,
            engine: None,
            weight_samples: package_samples,
            source_weights: None,
        };

        let stage1 = weight_samples_for_stage(&manifest, Some(1));
        assert_eq!(stage1.len(), WEIGHT_SAMPLE_COUNT as usize);
        assert_eq!(stage1[0].offset, 100);
        // Missing stage index must not return full-package offsets.
        assert!(weight_samples_for_stage(&manifest, Some(2)).is_empty());
    }
}
