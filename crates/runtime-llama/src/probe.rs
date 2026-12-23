//! Probe GGUF files for planner metadata without requiring model-package.json.

use std::path::Path;

use anyhow::{Context, Result};
use aqd_gguf_shard::{gguf_split_parts_on_disk, probe_gguf_headers};
use aqd_model_package::GgufProbeInput;

/// Read GGUF headers (no llama.cpp weight load) and extract architecture fields.
///
/// Loading through llama.cpp fails for split storage parts (the first file is
/// metadata-only) and for architectures the vendored llama.cpp does not know.
pub fn probe_gguf(path: &Path, model_id: Option<&str>) -> Result<GgufProbeInput> {
    let header =
        probe_gguf_headers(path).with_context(|| format!("probe load {}", path.display()))?;

    let part_paths = gguf_split_parts_on_disk(path)
        .with_context(|| format!("discover GGUF split parts for {}", path.display()))?;
    let total_bytes = part_paths
        .iter()
        .map(|part| {
            std::fs::metadata(part)
                .with_context(|| format!("stat {}", part.display()))
                .map(|meta| meta.len())
        })
        .sum::<Result<u64>>()?;

    let gguf_filename = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.gguf")
        .to_string();

    Ok(GgufProbeInput {
        model_id: model_id.map(str::to_string),
        total_bytes,
        n_layers: header.n_layers,
        hidden_dim: header.hidden_dim,
        n_kv_heads: header.n_kv_heads,
        n_attn_heads: Some(header.n_attn_heads),
        head_dim: header.head_dim,
        head_dim_v: header.head_dim_v,
        kv_layers: header.kv_layers,
        kv_elems_per_layer: header.kv_elems_per_layer,
        gguf_filename,
    })
}
