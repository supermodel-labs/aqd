//! Minimal GGUF tensor read for runtime handoff fixes.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{bail, Context, Result};
use gguf_rs_lib::format::constants::GGUF_DEFAULT_ALIGNMENT;
use gguf_rs_lib::format::types::{GGUFTensorType, GGUFValueType};

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;

/// Default when GGUF metadata omits `*.attention.layer_norm_rms_epsilon`.
const DEFAULT_NORM_RMS_EPS: f32 = 1e-6;

struct TensorInfo {
    name: String,
    tensor_type: u32,
    offset: u64,
    data_size: u64,
}

/// Returns true when the GGUF contains a final output norm tensor.
pub fn gguf_has_output_norm(path: &Path) -> Result<bool> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let tensors = read_tensor_index(&mut file)?;
    Ok(tensors.iter().any(|t| t.name == "output_norm.weight"))
}

/// Returns true when the GGUF carries an MTP / NextN block (`blk.N.nextn.eh_proj.weight`).
pub fn gguf_has_nextn(path: &Path) -> Result<bool> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let tensors = read_tensor_index(&mut file)?;
    Ok(tensors
        .iter()
        .any(|t| t.name.starts_with("blk.") && t.name.ends_with(".nextn.eh_proj.weight")))
}

/// Load final RMS norm scale and epsilon used by llama.cpp for this GGUF.
pub fn read_output_norm_weights(path: &Path, n_embd: usize) -> Result<(Vec<f32>, f32)> {
    let eps = read_norm_rms_eps(path).unwrap_or(DEFAULT_NORM_RMS_EPS);
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let tensors = read_tensor_index(&mut file)?;
    let tensor = tensors
        .into_iter()
        .find(|t| t.name == "output_norm.weight")
        .with_context(|| format!("output_norm.weight not in {}", path.display()))?;

    let absolute = tensor_data_offset(&mut file)? + tensor.offset;
    file.seek(SeekFrom::Start(absolute))
        .context("seek output_norm.weight")?;
    let mut raw = vec![0u8; tensor.data_size as usize];
    file.read_exact(&mut raw)
        .context("read output_norm.weight")?;

    let out = dequantize_tensor_to_f32(&raw, tensor.tensor_type)?;

    if out.len() != n_embd {
        bail!("output_norm len {} != n_embd {}", out.len(), n_embd);
    }
    Ok((out, eps))
}

/// Read `*.attention.layer_norm_rms_epsilon` from GGUF metadata when present.
pub fn read_norm_rms_eps(path: &Path) -> Result<f32> {
    let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let magic = read_u32(&mut file)?;
    let version = read_u32(&mut file)?;
    if magic != GGUF_MAGIC {
        bail!("invalid GGUF magic {magic:#x}");
    }
    if version != GGUF_VERSION {
        bail!("unsupported GGUF version {version}");
    }
    let _tensor_count = read_u64(&mut file)?;
    let metadata_kv_count = read_u64(&mut file)?;

    for _ in 0..metadata_kv_count {
        let key_len = read_u64(&mut file)? as usize;
        let mut key_bytes = vec![0u8; key_len];
        file.read_exact(&mut key_bytes)?;
        let key = String::from_utf8(key_bytes).context("metadata key utf8")?;
        let value_type = read_u32(&mut file)?;
        if key.contains("layer_norm_rms_epsilon") || key.ends_with("norm_rms_eps") {
            let v = read_metadata_f32(&mut file, value_type)?;
            return Ok(v);
        }
        skip_value_payload(&mut file, value_type)?;
    }
    bail!("norm_rms_eps not in metadata for {}", path.display())
}

fn read_metadata_f32(file: &mut File, value_type: u32) -> Result<f32> {
    let vt = GGUFValueType::from_u32(value_type)
        .map_err(|e| anyhow::anyhow!("metadata value type: {e}"))?;
    match vt {
        GGUFValueType::F32 => {
            let mut buf = [0u8; 4];
            file.read_exact(&mut buf)?;
            Ok(f32::from_le_bytes(buf))
        }
        GGUFValueType::F64 => {
            let mut buf = [0u8; 8];
            file.read_exact(&mut buf)?;
            Ok(f64::from_le_bytes(buf) as f32)
        }
        other => bail!("metadata norm eps has unsupported type {other:?}"),
    }
}

fn dequantize_tensor_to_f32(raw: &[u8], tensor_type: u32) -> Result<Vec<f32>> {
    let gguf_type =
        GGUFTensorType::from_u32(tensor_type).map_err(|e| anyhow::anyhow!("tensor type: {e}"))?;
    match gguf_type {
        GGUFTensorType::F32 => bytes_to_f32(raw),
        GGUFTensorType::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => bail!("unsupported output_norm type {other:?}; need F32 or F16"),
    }
}

/// IEEE-754 binary16 → binary32 (sufficient for norm weight dequant).
fn f16_to_f32(h: u16) -> f32 {
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;
    let bits = if exp == 0 {
        if mant == 0 {
            (sign as u32) << 31
        } else {
            let mut e = 0u32;
            let mut m = mant as u32;
            while (m & 0x400) == 0 {
                m <<= 1;
                e += 1;
            }
            m &= 0x3ff;
            let exp32 = 127 - 15 - e;
            ((sign as u32) << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        ((sign as u32) << 31) | 0x7f80_0000 | ((mant as u32) << 13)
    } else {
        let exp32 = (exp as i32) + (127 - 15);
        ((sign as u32) << 31) | ((exp32 as u32) << 23) | ((mant as u32) << 13)
    };
    f32::from_bits(bits)
}

fn read_tensor_index(file: &mut File) -> Result<Vec<TensorInfo>> {
    let magic = read_u32(file)?;
    let version = read_u32(file)?;
    if magic != GGUF_MAGIC {
        bail!("invalid GGUF magic {magic:#x}");
    }
    if version != GGUF_VERSION {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = read_u64(file)?;
    let metadata_kv_count = read_u64(file)?;
    skip_metadata(file, metadata_kv_count)?;

    let mut tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        tensors.push(read_tensor_info(file)?);
    }
    Ok(tensors)
}

fn tensor_data_offset(file: &mut File) -> Result<u64> {
    let pos = file.stream_position()?;
    Ok(align_offset(pos, GGUF_DEFAULT_ALIGNMENT as u64))
}

fn read_tensor_info(file: &mut File) -> Result<TensorInfo> {
    let name_len = read_u64(file)? as usize;
    let mut name_bytes = vec![0u8; name_len];
    file.read_exact(&mut name_bytes)?;
    let name = String::from_utf8(name_bytes).context("tensor name utf8")?;
    let n_dimensions = read_u32(file)?;
    let mut element_count = 1u64;
    for _ in 0..n_dimensions {
        element_count = element_count.saturating_mul(read_u64(file)?);
    }
    let tensor_type = read_u32(file)?;
    let offset = read_u64(file)?;
    let gguf_type = GGUFTensorType::from_u32(tensor_type)
        .map_err(|e| anyhow::anyhow!("tensor type for {name}: {e}"))?;
    let data_size = gguf_type.calculate_size(element_count);
    Ok(TensorInfo {
        name,
        tensor_type,
        offset,
        data_size,
    })
}

fn skip_metadata(file: &mut File, count: u64) -> Result<()> {
    for _ in 0..count {
        let key_len = read_u64(file)? as usize;
        file.seek(SeekFrom::Current(key_len as i64))?;
        let value_type = read_u32(file)?;
        skip_value_payload(file, value_type)?;
    }
    Ok(())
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

fn bytes_to_f32(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() % 4 != 0 {
        bail!("f32 tensor size not aligned");
    }
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn align_offset(offset: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return offset;
    }
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + alignment - rem
    }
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

#[cfg(test)]
mod tests {
    use super::f16_to_f32;

    #[test]
    fn f16_to_f32_known_values() {
        assert!((f16_to_f32(0x3c00) - 1.0).abs() < 1e-3);
        assert!((f16_to_f32(0x4000) - 2.0).abs() < 1e-3);
    }
}
