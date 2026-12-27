//! Minimal GGUF read/write for layer splitting (handles large metadata arrays).

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{bail, Context, Result};
use gguf_rs_lib::format::constants::GGUF_DEFAULT_ALIGNMENT;
use gguf_rs_lib::format::types::GGUFValueType;

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;

#[derive(Debug, Clone)]
pub struct MetaKv {
    pub key: String,
    pub value_type: u32,
    pub value_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct TensorEntry {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub tensor_type: u32,
    pub offset: u64,
    pub data_size: u64,
}

#[derive(Debug)]
pub struct GgufFile {
    pub metadata: Vec<MetaKv>,
    pub tensors: Vec<TensorEntry>,
    tensor_data_offset: u64,
    source: File,
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self> {
        let mut source = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let magic = read_u32(&mut source)?;
        let version = read_u32(&mut source)?;
        if magic != GGUF_MAGIC {
            bail!("invalid GGUF magic {magic:#x}");
        }
        if version != GGUF_VERSION {
            bail!("unsupported GGUF version {version}");
        }
        let tensor_count = read_u64(&mut source)?;
        let metadata_kv_count = read_u64(&mut source)?;
        let metadata = read_metadata(&mut source, metadata_kv_count)?;

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            tensors.push(read_tensor_info(&mut source)?);
        }

        let pos = source.stream_position()?;
        let tensor_data_offset = align_offset(pos, GGUF_DEFAULT_ALIGNMENT as u64);
        let file_len = source.seek(SeekFrom::End(0)).context("stat gguf length")?;
        source.seek(SeekFrom::Start(pos))?;
        fill_tensor_data_sizes(&mut tensors, tensor_data_offset, file_len)?;

        Ok(Self {
            metadata,
            tensors,
            tensor_data_offset,
            source,
        })
    }

    pub fn read_tensor_bytes(&mut self, tensor: &TensorEntry) -> Result<Vec<u8>> {
        let absolute = self.tensor_data_offset + tensor.offset;
        self.source
            .seek(SeekFrom::Start(absolute))
            .with_context(|| format!("seek tensor {}", tensor.name))?;
        let mut buf = vec![0u8; tensor.data_size as usize];
        self.source
            .read_exact(&mut buf)
            .with_context(|| format!("read tensor {}", tensor.name))?;
        Ok(buf)
    }

    pub fn patch_block_count(metadata: &mut [MetaKv], block_count: u32) {
        for entry in metadata.iter_mut() {
            if entry.key.ends_with(".block_count") && entry.value_type == GGUFValueType::U32 as u32
            {
                entry.value_bytes = block_count.to_le_bytes().to_vec();
            }
        }
    }

    /// True when this GGUF stores native MTP heads (`blk.*.nextn.*`).
    pub fn has_nextn_tensors(&self) -> bool {
        self.tensors
            .iter()
            .any(|tensor| tensor.name.to_ascii_lowercase().contains(".nextn."))
    }

    pub fn patch_nextn_predict_layers(metadata: &mut [MetaKv], nextn_layers: u32) {
        for entry in metadata.iter_mut() {
            if entry.key.ends_with(".nextn_predict_layers")
                && entry.value_type == GGUFValueType::U32 as u32
            {
                entry.value_bytes = nextn_layers.to_le_bytes().to_vec();
            }
        }
    }

    /// `general.architecture`, which prefixes every per-arch hparam key.
    pub fn architecture(metadata: &[MetaKv]) -> Option<String> {
        let entry = metadata.iter().find(|entry| {
            entry.key == "general.architecture" && entry.value_type == GGUFValueType::String as u32
        })?;
        let len = u64::from_le_bytes(entry.value_bytes.get(..8)?.try_into().ok()?) as usize;
        String::from_utf8(entry.value_bytes.get(8..8 + len)?.to_vec()).ok()
    }

    /// `n_layer()` as llama.cpp derives it: `block_count - nextn_predict_layers`.
    pub fn n_layer(metadata: &[MetaKv]) -> Option<u32> {
        let block_count = meta_u32(metadata, |key| key.ends_with(".block_count"))?;
        let nextn = meta_u32(metadata, |key| key.ends_with(".nextn_predict_layers")).unwrap_or(0);
        Some(block_count.saturating_sub(nextn))
    }

    /// Read a per-layer `bool` array, e.g. `*.attention.sliding_window_pattern`.
    pub fn per_layer_bool_array(metadata: &[MetaKv], key_suffix: &str) -> Option<Vec<bool>> {
        let entry = metadata.iter().find(|entry| {
            entry.key.ends_with(key_suffix) && entry.value_type == GGUFValueType::Array as u32
        })?;
        let (elem_type, len, payload) = array_parts(&entry.value_bytes)?;
        if elem_type != GGUFValueType::Bool as u32 {
            return None;
        }
        Some(
            payload
                .get(..len as usize)?
                .iter()
                .map(|b| *b != 0)
                .collect(),
        )
    }

    /// Read a per-layer integer hparam: either an array with one entry per
    /// layer, or a scalar broadcast to every layer.
    pub fn per_layer_u32(
        metadata: &[MetaKv],
        key_suffix: &str,
        n_layer: usize,
    ) -> Option<Vec<u32>> {
        let entry = metadata
            .iter()
            .find(|entry| entry.key.ends_with(key_suffix))?;
        if entry.value_type == GGUFValueType::Array as u32 {
            let (elem_type, len, payload) = array_parts(&entry.value_bytes)?;
            if len as usize != n_layer
                || (elem_type != GGUFValueType::I32 as u32
                    && elem_type != GGUFValueType::U32 as u32)
            {
                return None;
            }
            let values: Vec<u32> = payload
                .get(..4 * n_layer)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
                .collect();
            return Some(values);
        }
        let scalar = meta_u32(metadata, |key| key.ends_with(key_suffix))?;
        Some(vec![scalar; n_layer])
    }

    /// Element count of a fixed-width scalar array, or `None` for other values.
    pub fn scalar_array_len(entry: &MetaKv) -> Option<u64> {
        if entry.value_type != GGUFValueType::Array as u32 {
            return None;
        }
        let (elem_type, len, payload) = array_parts(&entry.value_bytes)?;
        let width = scalar_width(elem_type)?;
        (payload.len() == width.checked_mul(len as usize)?).then_some(len)
    }

    /// Layer indices that use the PLE n-gram table (`*.ple.layers`).
    pub fn ple_layers(metadata: &[MetaKv]) -> Option<Vec<u32>> {
        let entry = metadata.iter().find(|entry| {
            entry.key.ends_with(".ple.layers") && entry.value_type == GGUFValueType::Array as u32
        })?;
        let (elem_type, len, payload) = array_parts(&entry.value_bytes)?;
        if elem_type != GGUFValueType::I32 as u32 && elem_type != GGUFValueType::U32 as u32 {
            return None;
        }
        let nbytes = (len as usize).checked_mul(4)?;
        let bytes = payload.get(..nbytes)?;
        Some(
            bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap_or([0; 4])))
                .collect(),
        )
    }

    /// Keep only PLE layer indices that live on this shard, rebased to local `blk.*`.
    ///
    /// An empty list makes llama.cpp skip the PLE table, so a downstream shard
    /// without PLE layers does not need the multi-GB n-gram weights.
    pub fn patch_ple_layers(metadata: &mut [MetaKv], layer_start: u32, layer_end: u32) {
        for entry in metadata.iter_mut() {
            if !entry.key.ends_with(".ple.layers")
                || entry.value_type != GGUFValueType::Array as u32
            {
                continue;
            }
            let Some((elem_type, len, payload)) = array_parts(&entry.value_bytes) else {
                continue;
            };
            if elem_type != GGUFValueType::I32 as u32 && elem_type != GGUFValueType::U32 as u32 {
                continue;
            }
            let Some(nbytes) = (len as usize).checked_mul(4) else {
                continue;
            };
            let Some(bytes) = payload.get(..nbytes) else {
                continue;
            };
            let mut local = Vec::new();
            let mut count = 0u64;
            for chunk in bytes.chunks_exact(4) {
                let layer = u32::from_le_bytes(chunk.try_into().unwrap_or([0; 4]));
                if layer >= layer_start && layer <= layer_end {
                    local.extend_from_slice(&(layer - layer_start).to_le_bytes());
                    count += 1;
                }
            }
            let mut value_bytes = Vec::with_capacity(12 + local.len());
            value_bytes.extend_from_slice(&elem_type.to_le_bytes());
            value_bytes.extend_from_slice(&count.to_le_bytes());
            value_bytes.extend_from_slice(&local);
            entry.value_bytes = value_bytes;
        }
    }

    /// MTP blocks after the trunk (`*.nextn_predict_layers`, 0 when absent).
    pub fn nextn_predict_layers(metadata: &[MetaKv]) -> u32 {
        meta_u32(metadata, |key| key.ends_with(".nextn_predict_layers")).unwrap_or(0)
    }

    /// Slice per-layer hparam arrays down to the layers a shard actually holds.
    ///
    /// llama.cpp checks these against `n_layer()` and indexes them by local layer,
    /// so a shard needs its own sub-range: keeping the full array both fails the
    /// length check and would assign the wrong per-layer geometry. Only
    /// `<arch>.*` arrays whose length equals the source `n_layer()` are touched,
    /// which leaves fixed-size ones like `*.rope.dimension_sections` alone.
    ///
    /// Arrays can also cover the MTP blocks (length `n_layer() + nextn`, e.g. qwen4exp's
    /// `attention.compress_ratios`): those keep the trunk slice plus the MTP entries
    /// when the shard carries the MTP blocks (`shard_nextn`), so they match its block_count.
    ///
    /// Returns the keys that were sliced.
    pub fn patch_per_layer_arrays(
        metadata: &mut [MetaKv],
        layer_start: u32,
        shard_n_layer: u32,
        source_n_layer: u32,
        source_nextn: u32,
        shard_nextn: u32,
    ) -> Vec<String> {
        let mut sliced = Vec::new();
        if shard_n_layer == 0 || shard_n_layer > source_n_layer {
            return sliced;
        }
        let Some(arch) = Self::architecture(metadata) else {
            return sliced;
        };
        let prefix = format!("{arch}.");
        for entry in metadata.iter_mut() {
            if !entry.key.starts_with(&prefix) || entry.value_type != GGUFValueType::Array as u32 {
                continue;
            }
            let Some((elem_type, len, payload)) = array_parts(&entry.value_bytes) else {
                continue;
            };
            let covers_nextn = source_nextn > 0 && len == u64::from(source_n_layer + source_nextn);
            if len != u64::from(source_n_layer) && !covers_nextn {
                continue;
            }
            let Some(width) = scalar_width(elem_type) else {
                continue;
            };
            if payload.len() != width * len as usize {
                continue;
            }
            let start = width * layer_start as usize;
            let end = start + width * shard_n_layer as usize;
            if end > width * source_n_layer as usize {
                continue;
            }
            let mut local = payload[start..end].to_vec();
            let mut local_len = shard_n_layer;
            if covers_nextn && shard_nextn > 0 {
                let nextn = shard_nextn.min(source_nextn);
                let tail = width * source_n_layer as usize;
                local.extend_from_slice(&payload[tail..tail + width * nextn as usize]);
                local_len += nextn;
            }
            let mut value_bytes = Vec::with_capacity(12 + local.len());
            value_bytes.extend_from_slice(&elem_type.to_le_bytes());
            value_bytes.extend_from_slice(&u64::from(local_len).to_le_bytes());
            value_bytes.extend_from_slice(&local);
            entry.value_bytes = value_bytes;
            sliced.push(entry.key.clone());
        }
        sliced
    }

    /// Re-base the leading-dense-FFN layer count onto a shard's local `blk.0`.
    ///
    /// llama.cpp compares this against local layer indices to pick dense vs MoE
    /// FFN tensors, so a downstream shard must subtract its own `layer_start` or
    /// it will look for `ffn_gate` on layers that were exported as MoE.
    pub fn patch_leading_dense_block_count(
        metadata: &mut [MetaKv],
        layer_start: u32,
        block_count: u32,
    ) {
        for entry in metadata.iter_mut() {
            if !entry.key.ends_with(".leading_dense_block_count")
                || entry.value_type != GGUFValueType::U32 as u32
                || entry.value_bytes.len() != 4
            {
                continue;
            }
            let mut buf = [0u8; 4];
            buf.copy_from_slice(&entry.value_bytes);
            let dense_lead = u32::from_le_bytes(buf);
            let local = dense_lead.saturating_sub(layer_start).min(block_count);
            entry.value_bytes = local.to_le_bytes().to_vec();
        }
    }

    /// llama.cpp storage-split keys copied from a `*-00001-of-00003` source.
    ///
    /// Layer-slice shards are standalone files. If these keys remain, llama.cpp
    /// treats the path as a split set and rejects `*-layers-0-24.gguf`.
    const LLAMA_CPP_SPLIT_KEYS: &[&str] = &["split.no", "split.count", "split.tensors.count"];

    pub fn strip_llama_cpp_split_keys(metadata: &mut Vec<MetaKv>) -> usize {
        let before = metadata.len();
        metadata.retain(|entry| !Self::LLAMA_CPP_SPLIT_KEYS.contains(&entry.key.as_str()));
        before - metadata.len()
    }

    /// Global layer index of local `blk.0` (physical layer_slice shards).
    pub fn patch_layer_global_start(metadata: &mut Vec<MetaKv>, layer_start: u32) {
        const KEY: &str = "aqd.layer_global_start";
        for entry in metadata.iter_mut() {
            if entry.key == KEY {
                entry.value_type = GGUFValueType::U32 as u32;
                entry.value_bytes = layer_start.to_le_bytes().to_vec();
                return;
            }
        }
        metadata.push(MetaKv {
            key: KEY.to_string(),
            value_type: GGUFValueType::U32 as u32,
            value_bytes: layer_start.to_le_bytes().to_vec(),
        });
    }

    pub fn write(
        path: &Path,
        metadata: &[MetaKv],
        tensors: &[(TensorEntry, Vec<u8>)],
    ) -> Result<()> {
        let mut out = File::create(path).with_context(|| format!("create {}", path.display()))?;
        write_u32(&mut out, GGUF_MAGIC)?;
        write_u32(&mut out, GGUF_VERSION)?;
        write_u64(&mut out, tensors.len() as u64)?;
        write_u64(&mut out, metadata.len() as u64)?;
        write_metadata(&mut out, metadata)?;

        let align = GGUF_DEFAULT_ALIGNMENT as u64;
        let mut header_entries = Vec::with_capacity(tensors.len());
        let mut offset = 0u64;
        for (info, data) in tensors {
            header_entries.push(TensorEntry {
                name: info.name.clone(),
                dimensions: info.dimensions.clone(),
                tensor_type: info.tensor_type,
                offset,
                data_size: data.len() as u64,
            });
            offset = align_offset(offset + data.len() as u64, align);
        }
        for entry in &header_entries {
            write_tensor_info(&mut out, entry)?;
        }

        let pos = out.stream_position()?;
        let pad = align_offset(pos, align) - pos;
        if pad > 0 {
            out.write_all(&vec![0u8; pad as usize])?;
        }

        for (_, data) in tensors {
            out.write_all(data)?;
            let pos = out.stream_position()?;
            let pad = align_offset(pos, align) - pos;
            if pad > 0 {
                out.write_all(&vec![0u8; pad as usize])?;
            }
        }

        Ok(())
    }

    /// Rewrite an existing shard GGUF with updated aqd metadata (no re-split from source).
    pub fn patch_shard_metadata(path: &Path, layer_global_start: u32) -> Result<()> {
        let mut gguf = Self::open(path)?;
        let tensor_list = gguf.tensors.clone();
        let mut tensors = Vec::with_capacity(tensor_list.len());
        for tensor in &tensor_list {
            let bytes = gguf
                .read_tensor_bytes(tensor)
                .with_context(|| format!("read tensor {}", tensor.name))?;
            tensors.push((tensor.clone(), bytes));
        }
        let mut metadata = gguf.metadata.clone();
        Self::strip_llama_cpp_split_keys(&mut metadata);
        Self::patch_layer_global_start(&mut metadata, layer_global_start);
        let tmp = path.with_extension("gguf.tmp");
        Self::write(&tmp, &metadata, &tensors)
            .with_context(|| format!("write patched shard {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("replace {}", path.display()))?;
        Ok(())
    }
}

/// An array value's payload is `[elem_type: u32][len: u64][elements]`.
fn array_parts(value_bytes: &[u8]) -> Option<(u32, u64, &[u8])> {
    let elem_type = u32::from_le_bytes(value_bytes.get(..4)?.try_into().ok()?);
    let len = u64::from_le_bytes(value_bytes.get(4..12)?.try_into().ok()?);
    Some((elem_type, len, value_bytes.get(12..)?))
}

/// Byte width of a fixed-size GGUF scalar; `None` for strings and nested arrays.
fn scalar_width(elem_type: u32) -> Option<usize> {
    match GGUFValueType::from_u32(elem_type).ok()? {
        GGUFValueType::U8 | GGUFValueType::I8 | GGUFValueType::Bool => Some(1),
        GGUFValueType::U16 | GGUFValueType::I16 => Some(2),
        GGUFValueType::U32 | GGUFValueType::I32 | GGUFValueType::F32 => Some(4),
        GGUFValueType::U64 | GGUFValueType::I64 | GGUFValueType::F64 => Some(8),
        GGUFValueType::String | GGUFValueType::Array => None,
    }
}

fn meta_u32(metadata: &[MetaKv], matches: impl Fn(&str) -> bool) -> Option<u32> {
    metadata.iter().find_map(|entry| {
        if !matches(&entry.key) || entry.value_type != GGUFValueType::U32 as u32 {
            return None;
        }
        Some(u32::from_le_bytes(
            entry.value_bytes.get(..4)?.try_into().ok()?,
        ))
    })
}

fn read_metadata<R: Read + Seek>(reader: &mut R, count: u64) -> Result<Vec<MetaKv>> {
    let mut out = Vec::with_capacity(count as usize);
    for _ in 0..count {
        let key_len = read_u64(reader)? as usize;
        let mut key_bytes = vec![0u8; key_len];
        reader.read_exact(&mut key_bytes)?;
        let key = String::from_utf8(key_bytes).context("metadata key utf8")?;
        let value_type = read_u32(reader)?;
        let value_start = reader.stream_position()?;
        skip_value_payload(reader, value_type)?;
        let value_end = reader.stream_position()?;
        let payload_len = value_end - value_start;
        reader.seek(SeekFrom::Start(value_start))?;
        let mut value_bytes = vec![0u8; payload_len as usize];
        reader.read_exact(&mut value_bytes)?;
        out.push(MetaKv {
            key,
            value_type,
            value_bytes,
        });
    }
    Ok(out)
}

fn skip_value_payload<R: Read + Seek>(reader: &mut R, value_type: u32) -> Result<()> {
    let vt = GGUFValueType::from_u32(value_type)
        .map_err(|e| anyhow::anyhow!("metadata value type: {e}"))?;
    match vt {
        GGUFValueType::U8 | GGUFValueType::I8 | GGUFValueType::Bool => skip_bytes(reader, 1),
        GGUFValueType::U16 | GGUFValueType::I16 => skip_bytes(reader, 2),
        GGUFValueType::U32 | GGUFValueType::I32 | GGUFValueType::F32 => skip_bytes(reader, 4),
        GGUFValueType::U64 | GGUFValueType::I64 | GGUFValueType::F64 => skip_bytes(reader, 8),
        GGUFValueType::String => {
            let len = read_u64(reader)?;
            skip_bytes(reader, len)
        }
        GGUFValueType::Array => {
            let elem_type = read_u32(reader)?;
            let len = read_u64(reader)?;
            skip_array_elements(reader, elem_type, len)
        }
    }
}

fn skip_array_elements<R: Read + Seek>(reader: &mut R, elem_type: u32, len: u64) -> Result<()> {
    for _ in 0..len {
        skip_value_payload(reader, elem_type)?;
    }
    Ok(())
}

fn skip_bytes<R: Read + Seek>(reader: &mut R, n: u64) -> Result<()> {
    reader
        .seek(SeekFrom::Current(n as i64))
        .context("seek skip")?;
    Ok(())
}

fn read_tensor_info<R: Read>(reader: &mut R) -> Result<TensorEntry> {
    let name_len = read_u64(reader)? as usize;
    let mut name_bytes = vec![0u8; name_len];
    reader.read_exact(&mut name_bytes)?;
    let name = String::from_utf8(name_bytes).context("tensor name utf8")?;
    let n_dimensions = read_u32(reader)?;
    let mut dimensions = Vec::with_capacity(n_dimensions as usize);
    for _ in 0..n_dimensions {
        dimensions.push(read_u64(reader)?);
    }
    let tensor_type = read_u32(reader)?;
    let offset = read_u64(reader)?;
    Ok(TensorEntry {
        name,
        dimensions,
        tensor_type,
        offset,
        // Filled after all tensor infos are read (supports MXFP4 / unknown quants).
        data_size: 0,
    })
}

/// Derive each tensor's byte span from relative offsets so we can copy types
/// that `gguf-rs-lib` does not know yet (e.g. GGML_TYPE_MXFP4 = 39 on gpt-oss).
fn fill_tensor_data_sizes(
    tensors: &mut [TensorEntry],
    tensor_data_offset: u64,
    file_len: u64,
) -> Result<()> {
    if tensors.is_empty() {
        return Ok(());
    }
    let data_end = file_len.saturating_sub(tensor_data_offset);
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by_key(|&i| tensors[i].offset);
    for (pos, &idx) in order.iter().enumerate() {
        let start = tensors[idx].offset;
        let end = if pos + 1 < order.len() {
            tensors[order[pos + 1]].offset
        } else {
            data_end
        };
        if end < start {
            bail!(
                "tensor {} offset {} past next boundary {}",
                tensors[idx].name,
                start,
                end
            );
        }
        // Span includes alignment padding to the next tensor; write() only pads when
        // needed, so already-aligned spans do not grow.
        tensors[idx].data_size = end - start;
    }
    Ok(())
}

fn write_metadata<W: Write>(writer: &mut W, metadata: &[MetaKv]) -> Result<()> {
    for entry in metadata {
        write_u64(writer, entry.key.len() as u64)?;
        writer.write_all(entry.key.as_bytes())?;
        write_u32(writer, entry.value_type)?;
        writer.write_all(&entry.value_bytes)?;
    }
    Ok(())
}

fn write_tensor_info<W: Write>(writer: &mut W, tensor: &TensorEntry) -> Result<()> {
    write_u64(writer, tensor.name.len() as u64)?;
    writer.write_all(tensor.name.as_bytes())?;
    write_u32(writer, tensor.dimensions.len() as u32)?;
    for dim in &tensor.dimensions {
        write_u64(writer, *dim)?;
    }
    write_u32(writer, tensor.tensor_type)?;
    write_u64(writer, tensor.offset)?;
    Ok(())
}

fn align_offset(offset: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return offset;
    }
    offset.div_ceil(alignment) * alignment
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn write_u32<W: Write>(writer: &mut W, v: u32) -> Result<()> {
    writer.write_all(&v.to_le_bytes())?;
    Ok(())
}

fn write_u64<W: Write>(writer: &mut W, v: u64) -> Result<()> {
    writer.write_all(&v.to_le_bytes())?;
    Ok(())
}
