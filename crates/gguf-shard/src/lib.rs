//! Layer-aligned GGUF half-splitting library.

mod gguf_io;
mod kv_geometry;
mod layer_slice;
mod split;
mod split_files;

pub use gguf_io::GgufFile;
pub use kv_geometry::{
    kv_geometry_from_gguf, mask_kv_elems, probe_gguf_headers, GgufHeaderProbe, GgufKvGeometry,
};
pub use layer_slice::{
    is_embedding_tensor_name, is_lm_head_tensor_name, is_output_norm_tensor_name,
    leading_dense_block_count,
};
pub use split::{plan_and_split, plan_and_split_midpoint, split_gguf};
pub use split_files::{
    gguf_split_filename, gguf_split_parts_on_disk, hf_split_set_for, parse_gguf_split_name,
    resolve_logical_gguf_files, strip_gguf_split_suffix, GgufSplitName,
};
