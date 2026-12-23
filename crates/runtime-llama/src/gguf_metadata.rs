//! Read selected GGUF metadata keys without loading weights.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, Context, Result};
use aqd_model_package::{
    base_model_repo_url_metadata_key, canonical_model_id_from_hf_repo, family_from_hf_repo,
};
use gguf_rs_lib::format::types::GGUFValueType;

const GGUF_MAGIC: u32 = 0x4655_4747;

/// Derive canonical `owner/name` model id from `general.base_model.0.repo_url` in GGUF metadata.
pub fn canonical_model_id_from_gguf(path: &Path) -> Result<String> {
    let repo_url = read_base_model_repo_url_from_gguf(path)?;
    canonical_model_id_from_hf_repo(&repo_url)
        .with_context(|| format!("parse canonical model id from base model repo_url {repo_url:?}"))
}

/// Catalog family id from GGUF base-model metadata, falling back to the download HF repo.
pub fn family_from_gguf_or_hf_repo(gguf_path: &Path, hf_repo_fallback: &str) -> Result<String> {
    match read_base_model_repo_url_from_gguf(gguf_path) {
        Ok(url) => family_from_hf_repo(&url).with_context(|| {
            format!("parse family from GGUF base model repo_url {url:?}")
        }),
        Err(err) => family_from_hf_repo(hf_repo_fallback).with_context(|| {
            format!(
                "GGUF missing base model repo metadata ({err}); parse family from download repo {hf_repo_fallback:?}"
            )
        }),
    }
}

fn read_base_model_repo_url_from_gguf(path: &Path) -> Result<String> {
    read_metadata_string(path, base_model_repo_url_metadata_key()).with_context(|| {
        format!(
            "read {} from {}",
            base_model_repo_url_metadata_key(),
            path.display()
        )
    })
}

/// `general.architecture` from a GGUF header (no weight load).
pub fn architecture_from_gguf(path: &Path) -> Result<String> {
    read_metadata_string(path, "general.architecture")
        .with_context(|| format!("read general.architecture from {}", path.display()))
}

fn read_metadata_string(path: &Path, key: &str) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let magic = read_u32(&mut file)?;
    let version = read_u32(&mut file)?;
    if magic != GGUF_MAGIC {
        bail!("invalid GGUF magic {magic:#x}");
    }
    if version != 3 {
        bail!("unsupported GGUF version {version}");
    }
    let _tensor_count = read_u64(&mut file)?;
    let metadata_kv_count = read_u64(&mut file)?;

    for _ in 0..metadata_kv_count {
        let key_len = read_u64(&mut file)? as usize;
        let mut key_bytes = vec![0u8; key_len];
        file.read_exact(&mut key_bytes)?;
        let entry_key = String::from_utf8(key_bytes).context("metadata key utf8")?;
        let value_type = read_u32(&mut file)?;
        if entry_key == key {
            return read_metadata_string_value(&mut file, value_type);
        }
        skip_value_payload(&mut file, value_type)?;
    }

    bail!("metadata key {key:?} not found in {}", path.display())
}

fn read_metadata_string_value(file: &mut File, value_type: u32) -> Result<String> {
    let vt = GGUFValueType::from_u32(value_type)
        .map_err(|e| anyhow::anyhow!("metadata value type: {e}"))?;
    match vt {
        GGUFValueType::String => {
            let len = read_u64(file)? as usize;
            let mut bytes = vec![0u8; len];
            file.read_exact(&mut bytes)?;
            String::from_utf8(bytes).context("metadata string utf8")
        }
        other => bail!("expected string metadata, got {other:?}"),
    }
}

fn skip_value_payload(file: &mut File, value_type: u32) -> Result<()> {
    let vt = GGUFValueType::from_u32(value_type)
        .map_err(|e| anyhow::anyhow!("metadata value type: {e}"))?;
    match vt {
        GGUFValueType::U8 | GGUFValueType::I8 | GGUFValueType::Bool => skip_bytes(file, 1),
        GGUFValueType::U16 | GGUFValueType::I16 => skip_bytes(file, 2),
        GGUFValueType::U32 | GGUFValueType::I32 | GGUFValueType::F32 => skip_bytes(file, 4),
        GGUFValueType::U64 | GGUFValueType::I64 | GGUFValueType::F64 => skip_bytes(file, 8),
        GGUFValueType::String => {
            let len = read_u64(file)?;
            skip_bytes(file, len)
        }
        GGUFValueType::Array => {
            let elem_type = read_u32(file)?;
            let len = read_u64(file)?;
            for _ in 0..len {
                skip_value_payload(file, elem_type)?;
            }
            Ok(())
        }
    }
}

fn skip_bytes(file: &mut File, n: u64) -> Result<()> {
    file.seek(SeekFrom::Current(n as i64))
        .context("seek skip")?;
    Ok(())
}

fn read_u32(file: &mut File) -> Result<u32> {
    let mut buf = [0u8; 4];
    file.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64(file: &mut File) -> Result<u64> {
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}
