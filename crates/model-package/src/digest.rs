//! SHA-256 digests for GGUF weight integrity (phase 1 attestation).

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use anyhow::{Context, Result};
use aqd_proto::ModelInventoryEntry;

use crate::{resolve_shard_for_layers, ModelPackageManifest};

const SHA256_HEX_LEN: usize = 64;

/// Compute lowercase hex SHA-256 of a file.
///
/// On macOS this uses CommonCrypto, which runs the SHA-256 instructions
/// (~3 GB/s). The pure-Rust hasher is about 0.6 GB/s, so a 21 GB GGUF spends
/// half a minute here before the model is mapped.
pub fn sha256_file(path: &Path) -> Result<String> {
    #[cfg(target_os = "macos")]
    {
        return sha256_file_commoncrypto(path);
    }
    #[cfg(not(target_os = "macos"))]
    {
        sha256_file_rust(path)
    }
}

#[cfg(not(target_os = "macos"))]
fn sha256_file_rust(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 1024 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(target_os = "macos")]
fn sha256_file_commoncrypto(path: &Path) -> Result<String> {
    use std::os::raw::{c_int, c_uint, c_void};

    #[repr(C)]
    struct Ctx {
        count: [u32; 2],
        hash: [u32; 8],
        wbuf: [u32; 16],
    }

    #[link(name = "System")]
    extern "C" {
        fn CC_SHA256_Init(ctx: *mut Ctx) -> c_int;
        fn CC_SHA256_Update(ctx: *mut Ctx, data: *const c_void, len: c_uint) -> c_int;
        fn CC_SHA256_Final(md: *mut u8, ctx: *mut Ctx) -> c_int;
    }

    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut ctx = std::mem::MaybeUninit::<Ctx>::uninit();
    // SAFETY: CC_SHA256_Init writes the context before any update.
    let rc = unsafe { CC_SHA256_Init(ctx.as_mut_ptr()) };
    if rc == 0 {
        anyhow::bail!("CC_SHA256_Init failed for {}", path.display());
    }
    let mut ctx = unsafe { ctx.assume_init() };
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        let len = c_uint::try_from(n).context("SHA-256 chunk exceeds 4 GiB")?;
        let rc = unsafe { CC_SHA256_Update(&mut ctx, buf.as_ptr().cast::<c_void>(), len) };
        if rc == 0 {
            anyhow::bail!("CC_SHA256_Update failed for {}", path.display());
        }
    }
    let mut md = [0u8; 32];
    let rc = unsafe { CC_SHA256_Final(md.as_mut_ptr(), &mut ctx) };
    if rc == 0 {
        anyhow::bail!("CC_SHA256_Final failed for {}", path.display());
    }
    Ok(hex::encode(md))
}

pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == SHA256_HEX_LEN && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Expected digest for the shard covering `layer_start..=layer_end`, if declared in the manifest.
pub fn expected_weight_sha256(
    manifest: &ModelPackageManifest,
    layer_start: u32,
    layer_end: u32,
) -> Option<String> {
    let last_layer = manifest.n_layers.saturating_sub(1);
    let full_model_range = layer_start == 0 && layer_end == last_layer;

    if let Some(shard) = resolve_shard_for_layers(manifest, layer_start, layer_end) {
        return shard.sha256.clone().filter(|h| is_valid_sha256_hex(h));
    }

    if full_model_range {
        if let Some(source) = &manifest.source_weights {
            if is_valid_sha256_hex(&source.sha256) {
                return Some(source.sha256.clone());
            }
        }
    }

    // A single physical GGUF may be listed as multiple layer shards (catalog budget).
    let mut digest: Option<String> = None;
    for shard in manifest
        .shards
        .iter()
        .filter(|s| s.layer_start <= layer_end && s.layer_end >= layer_start)
    {
        let Some(hash) = shard.sha256.as_ref().filter(|h| is_valid_sha256_hex(h)) else {
            return None;
        };
        if let Some(expected) = &digest {
            if expected != hash {
                return None;
            }
        } else {
            digest = Some(hash.clone());
        }
    }
    digest
}

/// Whether the catalog manifest declares at least one shard digest for this model.
pub fn catalog_declares_weight_digest(manifest: &ModelPackageManifest) -> bool {
    manifest
        .source_weights
        .as_ref()
        .is_some_and(|source| is_valid_sha256_hex(&source.sha256))
        || manifest
            .shards
            .iter()
            .any(|s| s.sha256.as_ref().is_some_and(|h| is_valid_sha256_hex(h)))
}

/// True when `digest` matches a shard or `source_weights` hash in this package.
pub fn package_contains_digest(manifest: &ModelPackageManifest, digest: &str) -> bool {
    let digest = digest.trim();
    if digest.is_empty() || !is_valid_sha256_hex(digest) {
        return false;
    }
    if manifest
        .source_weights
        .as_ref()
        .is_some_and(|source| source.sha256.eq_ignore_ascii_case(digest))
    {
        return true;
    }
    manifest.shards.iter().any(|shard| {
        shard
            .sha256
            .as_ref()
            .is_some_and(|hash| hash.eq_ignore_ascii_case(digest))
    })
}

/// Heartbeat path looks like an MLX safetensors load (full package or layer shard).
pub fn inventory_looks_mlx(entry: &ModelInventoryEntry) -> bool {
    entry.shard_path.as_deref().is_some_and(|path| {
        let lower = path.to_ascii_lowercase();
        lower.ends_with(".safetensors") || lower.contains(".safetensors")
    })
}

/// Fill shard digests and weight samples from on-disk GGUF, then validate.
pub fn enrich_manifest_integrity(
    manifest: &mut ModelPackageManifest,
    gguf_path: &Path,
) -> Result<()> {
    use crate::{
        catalog_has_weight_samples, generate_weight_samples, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN,
    };

    let model_dir = gguf_path.parent().unwrap_or_else(|| Path::new("."));
    if manifest.shards.is_empty() {
        let bytes = std::fs::metadata(gguf_path)
            .with_context(|| format!("stat {}", gguf_path.display()))?
            .len();
        let filename = gguf_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.gguf");
        manifest.shards.push(crate::ShardRef {
            path: filename.to_string(),
            layer_start: 0,
            layer_end: manifest.n_layers.saturating_sub(1),
            bytes,
            shard_kind: None,
            sha256: None,
            weight_samples: Vec::new(),
        });
    }
    for shard in &mut manifest.shards {
        let shard_path = Path::new(&shard.path);
        let path = if shard_path.is_absolute() {
            shard_path.to_path_buf()
        } else {
            model_dir.join(shard_path)
        };
        let digest = if path.is_file() {
            sha256_file(&path)?
        } else if gguf_path.is_file() {
            sha256_file(gguf_path)?
        } else {
            anyhow::bail!(
                "cannot hash shard {} (missing file and no GGUF at {})",
                shard.path,
                gguf_path.display()
            );
        };
        shard.sha256 = Some(digest);
    }
    if !catalog_has_weight_samples(manifest) {
        manifest.weight_samples =
            generate_weight_samples(gguf_path, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN)?;
    }
    crate::validate_manifest(manifest)
}

/// Update one manifest shard entry from the on-disk GGUF (digest, bytes, attestation samples).
pub fn sync_shard_file_integrity(
    manifest: &mut ModelPackageManifest,
    shard_path: &Path,
) -> Result<()> {
    use crate::{
        generate_weight_samples, SHARD_KIND_LAYER_SLICE, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN,
    };

    let filename = shard_path
        .file_name()
        .and_then(|s| s.to_str())
        .with_context(|| format!("shard filename {}", shard_path.display()))?;
    let bytes = std::fs::metadata(shard_path)
        .with_context(|| format!("stat {}", shard_path.display()))?
        .len();
    let digest = sha256_file(shard_path)?;
    let shard = manifest
        .shards
        .iter_mut()
        .find(|shard| shard.path == filename)
        .with_context(|| format!("manifest has no shard entry for {filename}"))?;
    shard.bytes = bytes;
    shard.sha256 = Some(digest);
    if shard.shard_kind.as_deref() == Some(SHARD_KIND_LAYER_SLICE) {
        shard.weight_samples =
            generate_weight_samples(shard_path, WEIGHT_SAMPLE_COUNT, WEIGHT_SAMPLE_LEN)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn sha256_file_matches_known_vector() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("test.bin");
        std::fs::File::create(&path)
            .unwrap()
            .write_all(b"abc")
            .unwrap();
        let hash = sha256_file(&path).unwrap();
        assert_eq!(
            hash,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
