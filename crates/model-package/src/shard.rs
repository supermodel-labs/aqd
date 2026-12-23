//! Shard path resolution for partial model loading.

use std::path::{Path, PathBuf};

use crate::{ModelPackageManifest, ShardRef};

/// Pick the shard file covering `layer_start..=layer_end`.
pub fn resolve_shard_for_layers(
    manifest: &ModelPackageManifest,
    layer_start: u32,
    layer_end: u32,
) -> Option<&ShardRef> {
    manifest
        .shards
        .iter()
        .find(|s| s.layer_start <= layer_start && s.layer_end >= layer_end)
}

/// Resolve absolute or sibling path for a stage's layer range.
pub fn resolve_shard_path(
    manifest: &ModelPackageManifest,
    model_dir: &Path,
    layer_start: u32,
    layer_end: u32,
) -> Option<PathBuf> {
    let shard = resolve_shard_for_layers(manifest, layer_start, layer_end)?;
    let path = Path::new(&shard.path);
    if path.is_absolute() {
        Some(path.to_path_buf())
    } else {
        Some(model_dir.join(path))
    }
}
