//! CLI to plan, split, and emit model-package shard manifests.

use std::path::PathBuf;

use anyhow::{Context, Result};
use aqd_gguf_shard::{
    is_embedding_tensor_name, kv_geometry_from_gguf, mask_kv_elems, plan_and_split,
    probe_gguf_headers, GgufFile, GgufKvGeometry,
};
use aqd_model_package::{
    enrich_hybrid_manifest, plan_midpoint_shards, plan_shards_at_layer, sync_shard_file_integrity,
    ModelPackageManifest, MANIFEST_FILENAME,
};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "gguf-shard",
    about = "Plan and split GGUF into layer-aligned shards for distributed inference"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Emit an updated model-package.json with shard entries for a layer split.
    Plan {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        gguf: String,
        #[arg(long)]
        output: Option<PathBuf>,
        /// First layer of stage 1 (default: ceil(n_layers / 2)).
        #[arg(long)]
        split_layer: Option<u32>,
    },
    /// Split a GGUF into standalone layer shards and update the manifest.
    Split {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long, default_value = ".")]
        out_dir: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Re-split even if shard GGUFs already exist.
        #[arg(long)]
        force: bool,
        /// First layer of stage 1 (default: ceil(n_layers / 2)).
        #[arg(long)]
        split_layer: Option<u32>,
    },
    /// List tensor names in a GGUF (quick sanity check after split).
    Inspect {
        #[arg(long)]
        gguf: PathBuf,
    },
    /// Generate per-shard weight_samples for on-disk layer_slice GGUFs.
    Enrich {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, default_value = ".")]
        model_dir: PathBuf,
        /// Full-model GGUF for single-node digest + package-level weight_samples.
        #[arg(long)]
        source_gguf: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Patch `aqd.layer_global_start` on an existing layer_slice shard (no source GGUF needed).
    PatchMetadata {
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        layer_global_start: u32,
        /// Update sibling model-package.json sha256 + weight_samples for this shard.
        #[arg(long)]
        manifest: Option<PathBuf>,
    },
    /// Fill in `kv_elems_per_layer` on an existing manifest from the source GGUF.
    ///
    /// Corrects KV planning for models whose layers differ (gemma4's
    /// sliding-window layers are narrower than its full-attention ones) without
    /// re-running the full install probe.
    PatchKvGeometry {
        #[arg(long)]
        manifest: PathBuf,
        /// Full-model GGUF; a shard cannot supply whole-model geometry.
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Refresh manifest sha256 + weight_samples from an on-disk shard GGUF.
    RefreshShard {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        gguf: PathBuf,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    tracing_subscriber::fmt::try_init().ok();
    match Cli::parse().command {
        Commands::Plan {
            manifest,
            gguf,
            output,
            split_layer,
        } => {
            let mut m = ModelPackageManifest::from_file(&manifest)
                .with_context(|| format!("read {}", manifest.display()))?;
            if let Some(layer) = split_layer {
                anyhow::ensure!(
                    layer >= 1 && layer < m.n_layers,
                    "--split-layer {layer} out of range for n_layers={}",
                    m.n_layers
                );
            }
            let plan = match split_layer {
                Some(layer) => plan_shards_at_layer(&m, &gguf, layer),
                None => plan_midpoint_shards(&m, &gguf),
            };
            m.valid_split_layers = vec![plan.split_layer];
            m.shards = plan.shards;
            write_manifest(&m, &manifest, output)?;
        }
        Commands::Split {
            manifest,
            gguf,
            out_dir,
            output,
            force,
            split_layer,
        } => {
            let m = ModelPackageManifest::from_file(&manifest)
                .with_context(|| format!("read {}", manifest.display()))?;
            let (_plan, updated) = plan_and_split(&m, &gguf, &out_dir, force, split_layer)?;
            write_manifest(&updated, &manifest, output)?;
            println!(
                "layer_slice split complete ({} shard(s)); files in {}",
                updated.shards.len(),
                out_dir.display()
            );
        }
        Commands::Inspect { gguf } => {
            match probe_gguf_headers(&gguf) {
                Ok(probe) => {
                    println!(
                        "arch={} n_layers={} hidden_dim={} n_attn_heads={} n_kv_heads={} kv_layers={}",
                        probe.architecture.as_deref().unwrap_or("-"),
                        probe.n_layers,
                        probe.hidden_dim,
                        probe.n_attn_heads,
                        probe.n_kv_heads,
                        probe.kv_layers.len()
                    );
                }
                Err(err) => eprintln!("header probe: {err:#}"),
            }
            let file = GgufFile::open(&gguf)?;
            println!("{} ({} tensors)", gguf.display(), file.tensors.len());
            let split_keys: Vec<&str> = file
                .metadata
                .iter()
                .map(|entry| entry.key.as_str())
                .filter(|key| {
                    *key == "split.no" || *key == "split.count" || *key == "split.tensors.count"
                })
                .collect();
            if !split_keys.is_empty() {
                eprintln!(
                    "WARNING: llama.cpp storage-split keys still present ({}); \
                     layer-slice files must drop these or load fails as an invalid split name",
                    split_keys.join(", ")
                );
            }
            print_kv_geometry(&file.kv_cache_geometry());
            for t in &file.tensors {
                let tag = if is_embedding_tensor_name(&t.name) {
                    " [embed]"
                } else {
                    ""
                };
                println!("  {}{tag}", t.name);
            }
        }
        Commands::Enrich {
            manifest,
            model_dir,
            source_gguf,
            output,
        } => {
            let mut m = ModelPackageManifest::from_file(&manifest)
                .with_context(|| format!("read {}", manifest.display()))?;
            enrich_hybrid_manifest(&mut m, &model_dir, source_gguf.as_deref())?;
            write_manifest(&m, &manifest, output)?;
        }
        Commands::PatchMetadata {
            gguf,
            layer_global_start,
            manifest,
        } => {
            GgufFile::patch_shard_metadata(&gguf, layer_global_start)?;
            println!(
                "patched {} with aqd.layer_global_start={layer_global_start}",
                gguf.display()
            );
            if let Some(manifest_path) = manifest {
                refresh_shard_manifest(&manifest_path, &gguf, None)?;
            }
        }
        Commands::PatchKvGeometry {
            manifest,
            gguf,
            output,
        } => {
            let mut m = ModelPackageManifest::from_file(&manifest)
                .with_context(|| format!("read {}", manifest.display()))?;
            let geom = kv_geometry_from_gguf(&gguf)
                .with_context(|| format!("read kv geometry from {}", gguf.display()))?;
            if geom.kv_elems_per_layer.len() != m.n_layers as usize {
                anyhow::bail!(
                    "{} describes {} layers but manifest has {}; pass the full-model GGUF",
                    gguf.display(),
                    geom.kv_elems_per_layer.len(),
                    m.n_layers
                );
            }
            // The manifest's kv_layers already reflect the install-time probe,
            // which is the only place linear-attention layers can be identified.
            m.kv_elems_per_layer = mask_kv_elems(geom.kv_elems_per_layer, &m.kv_layers);
            let per_token: u64 = m.kv_elems_per_token().unwrap_or(0);
            println!(
                "{}: kv_elems_per_layer set for {} layers; KV per token {} B (F16), {} B (Q8_0)",
                manifest.display(),
                m.kv_elems_per_layer.len(),
                per_token * 2,
                per_token * 34 / 32
            );
            // Patch in place: unlike the shard commands, the input here is a
            // named catalog manifest, not a `model-package.json` in a shard dir.
            write_manifest(
                &m,
                &manifest,
                Some(output.unwrap_or_else(|| manifest.clone())),
            )?;
        }
        Commands::RefreshShard {
            manifest,
            gguf,
            output,
        } => {
            refresh_shard_manifest(&manifest, &gguf, output)?;
        }
    }
    Ok(())
}

/// Summarize KV geometry, collapsing the per-layer array into runs of equal
/// values so a 64-layer model stays readable.
fn print_kv_geometry(geom: &GgufKvGeometry) {
    println!(
        "kv geometry: head_dim={:?} head_dim_v={:?} kv_layers={}",
        geom.head_dim,
        geom.head_dim_v,
        if geom.kv_layers.is_empty() {
            "all".to_string()
        } else {
            format!("{:?}", geom.kv_layers)
        }
    );
    if geom.kv_elems_per_layer.is_empty() {
        println!("  kv_elems_per_layer: (unavailable; shard or missing hparams)");
        return;
    }
    let mut runs: Vec<(u32, usize)> = Vec::new();
    for elems in &geom.kv_elems_per_layer {
        match runs.last_mut() {
            Some((value, count)) if value == elems => *count += 1,
            _ => runs.push((*elems, 1)),
        }
    }
    let mut totals: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for elems in &geom.kv_elems_per_layer {
        *totals.entry(*elems).or_default() += 1;
    }
    let per_token: u64 = geom.kv_elems_per_layer.iter().map(|e| u64::from(*e)).sum();
    println!(
        "  kv_elems_per_layer: {} layers, {} distinct: {}",
        geom.kv_elems_per_layer.len(),
        totals.len(),
        totals
            .iter()
            .map(|(elems, count)| format!("{count}x{elems}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!("  runs: {runs:?}");
    println!(
        "  KV per token: {per_token} elems = {} B (F16), {} B (Q8_0)",
        per_token * 2,
        per_token * 34 / 32
    );
}

fn write_manifest(
    m: &ModelPackageManifest,
    manifest: &PathBuf,
    output: Option<PathBuf>,
) -> Result<()> {
    let out = output.unwrap_or_else(|| {
        manifest
            .parent()
            .map(|p| p.join(MANIFEST_FILENAME))
            .unwrap_or_else(|| PathBuf::from(MANIFEST_FILENAME))
    });
    let text = format!("{}\n", serde_json::to_string_pretty(m)?);
    std::fs::write(&out, text).with_context(|| format!("write {}", out.display()))?;
    println!("wrote shard manifest to {}", out.display());
    Ok(())
}

fn refresh_shard_manifest(
    manifest_path: &PathBuf,
    gguf: &PathBuf,
    output: Option<PathBuf>,
) -> Result<()> {
    let mut manifest = ModelPackageManifest::from_file(manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    sync_shard_file_integrity(&mut manifest, gguf)?;
    aqd_model_package::validate_manifest(&manifest)
        .with_context(|| "refreshed manifest failed validation")?;
    write_manifest(&manifest, manifest_path, output)?;
    if let Some(shard) = manifest
        .shards
        .iter()
        .find(|shard| shard.path == gguf.file_name().and_then(|s| s.to_str()).unwrap_or(""))
    {
        println!(
            "refreshed {} sha256={}",
            gguf.display(),
            shard.sha256.as_deref().unwrap_or("?")
        );
    }
    Ok(())
}
