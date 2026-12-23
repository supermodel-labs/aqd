//! `--model` takes a weights path or a model id. A model id is looked up in the models directory
//! (`~/.aqd/models`), by the `model_id` in each package's `model-package.json` or by the package folder's name.
//! On an Apple silicon Mac an id picks the MLX package, falling back to GGUF when that's the only one installed;
//! `--gguf` picks GGUF. Elsewhere only GGUF runs.

use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use aqd_model_package::{ModelPackageManifest, MANIFEST_FILENAME};
use clap::Args;

/// The model a command runs: `--model <path or id>` plus `--gguf`.
#[derive(Args, Debug, Clone)]
pub struct ModelArg {
    /// Supply the model ID or path to the model file or model file folder
    #[arg(long, env = "AQD_MODEL", value_name = "ID_OR_PATH")]
    pub model: String,
    /// Force serving GGUF when MLX is on disk
    #[arg(long)]
    pub gguf: bool,
}

impl ModelArg {
    pub fn resolve(&self) -> Result<ResolvedModel> {
        resolve(&self.model, self.gguf, &aqd_crypto::worker_models_dir())
    }
}

/// `--model` named a model id that isn't installed (`profile show` still works without weights).
#[derive(Debug)]
pub struct NotInstalled {
    pub id: String,
    message: String,
}

impl std::fmt::Display for NotInstalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for NotInstalled {}

/// The engine a model id runs on here when nothing else decides: MLX on Apple silicon unless `--gguf`.
pub fn default_engine(gguf: bool) -> Engine {
    if !gguf && mlx_runs_here() {
        Engine::Mlx
    } else {
        Engine::Gguf
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Mlx,
    Gguf,
}

impl Engine {
    pub fn as_str(self) -> &'static str {
        match self {
            Engine::Mlx => "mlx",
            Engine::Gguf => "gguf",
        }
    }
}

#[derive(Debug, Clone)]
pub struct ResolvedModel {
    /// What the worker and profile commands load: a GGUF file, or an MLX package folder (the full model; `--split`
    /// picks a half from its package).
    pub weights: PathBuf,
    /// The package's model id, when the weights have a `model-package.json`.
    pub model_id: Option<String>,
    pub engine: Engine,
}

impl ResolvedModel {
    pub fn weights_string(&self) -> String {
        self.weights.display().to_string()
    }
}

/// Whether MLX packages can run here (Apple silicon).
pub fn mlx_runs_here() -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64"))
}

pub fn resolve(input: &str, gguf: bool, models_dir: &Path) -> Result<ResolvedModel> {
    let input = input.trim();
    if input.is_empty() {
        bail!("--model is empty: pass a model id or a weights path");
    }
    let expanded = expand_home(input);
    let resolved = if expanded.exists() {
        resolve_path(&expanded)?
    } else if is_plain_name(input) && models_dir.join(input).is_dir() {
        resolve_path(&models_dir.join(input))?
    } else if looks_like_path(input) {
        bail!("no such file or folder: {input}");
    } else {
        return resolve_id(input, gguf, models_dir);
    };
    if gguf && resolved.engine == Engine::Mlx {
        bail!("--gguf was passed, but {} is an MLX package", resolved.weights.display());
    }
    Ok(resolved)
}

fn resolve_id(id: &str, gguf: bool, models_dir: &Path) -> Result<ResolvedModel> {
    let installed = scan(models_dir)?;
    let matches: Vec<&Installed> = installed
        .iter()
        .filter(|m| m.manifest.model_id.eq_ignore_ascii_case(id))
        .collect();
    if matches.is_empty() {
        let mut ids: Vec<&str> = installed.iter().map(|m| m.manifest.model_id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        let hint = if ids.is_empty() {
            format!("No models are installed in {}.", models_dir.display())
        } else {
            format!("Installed in {}: {}.", models_dir.display(), ids.join(", "))
        };
        return Err(NotInstalled {
            id: id.to_string(),
            message: format!(
                "no installed model with id `{id}`. {hint} Download one with `aqd models download`, or pass a weights path."
            ),
        }
        .into());
    }

    let (mlx, ggufs): (Vec<&Installed>, Vec<&Installed>) =
        matches.into_iter().partition(|m| m.manifest.is_mlx());
    let picked = if gguf {
        if ggufs.is_empty() {
            bail!("`{id}` is installed only as MLX; leave out --gguf to use it");
        }
        ggufs
    } else if !mlx_runs_here() {
        if ggufs.is_empty() {
            bail!("`{id}` is installed only as MLX, which runs only on Apple silicon Macs; download the GGUF");
        }
        ggufs
    } else if !mlx.is_empty() {
        mlx
    } else {
        tracing::info!(model = id, "no MLX package installed for this model; using its GGUF");
        ggufs
    };

    if let [one] = picked.as_slice() {
        return Ok(from_package(&one.dir, &one.manifest));
    }
    let dirs: Vec<String> = picked.iter().map(|m| format!("  {}", m.dir.display())).collect();
    bail!(
        "more than one installed package has id `{id}`:\n{}\nPass the folder you want as --model.",
        dirs.join("\n")
    )
}

fn resolve_path(path: &Path) -> Result<ResolvedModel> {
    if path.is_dir() {
        let manifest_path = path.join(MANIFEST_FILENAME);
        if manifest_path.is_file() {
            let manifest = ModelPackageManifest::from_file(&manifest_path)
                .with_context(|| format!("read {}", manifest_path.display()))?;
            return Ok(from_package(path, &manifest));
        }
        if aqd_runtime_mlx::is_mlx_package(path) {
            return Ok(ResolvedModel { weights: path.to_path_buf(), model_id: None, engine: Engine::Mlx });
        }
        let ggufs = gguf_files(path);
        if let [one] = ggufs.as_slice() {
            return Ok(ResolvedModel { weights: one.clone(), model_id: None, engine: Engine::Gguf });
        }
        bail!(
            "{} has no {MANIFEST_FILENAME} and {} GGUF files; pass the weights file itself",
            path.display(),
            ggufs.len()
        );
    }

    let manifest = aqd_model_package::sibling_manifest_path(path)
        .filter(|p| p.is_file())
        .and_then(|p| ModelPackageManifest::from_file(&p).ok());
    let engine = match &manifest {
        Some(m) if m.is_mlx() => Engine::Mlx,
        Some(_) => Engine::Gguf,
        None if aqd_runtime_mlx::is_mlx_package(path) => Engine::Mlx,
        None => Engine::Gguf,
    };
    Ok(ResolvedModel { weights: path.to_path_buf(), model_id: manifest.map(|m| m.model_id), engine })
}

fn from_package(dir: &Path, manifest: &ModelPackageManifest) -> ResolvedModel {
    // MLX loads a package folder (the worker joins file names onto it); GGUF loads one file.
    let weights =
        if manifest.is_mlx() { dir.to_path_buf() } else { crate::preferred_installed_gguf_path(dir, manifest) };
    ResolvedModel {
        weights,
        model_id: Some(manifest.model_id.clone()),
        engine: if manifest.is_mlx() { Engine::Mlx } else { Engine::Gguf },
    }
}

struct Installed {
    dir: PathBuf,
    manifest: ModelPackageManifest,
}

fn scan(models_dir: &Path) -> Result<Vec<Installed>> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(models_dir) else {
        return Ok(out);
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        let manifest_path = dir.join(MANIFEST_FILENAME);
        if !manifest_path.is_file() {
            continue;
        }
        match ModelPackageManifest::from_file(&manifest_path) {
            Ok(manifest) => out.push(Installed { dir, manifest }),
            Err(e) => tracing::warn!(path = %manifest_path.display(), error = %e, "skipping unreadable package"),
        }
    }
    out.sort_by(|a, b| a.dir.cmp(&b.dir));
    Ok(out)
}

fn gguf_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
        .collect();
    files.sort();
    files
}

fn expand_home(input: &str) -> PathBuf {
    if let Some(rest) = input.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(input)
}

/// A single path component, e.g. a package folder name.
fn is_plain_name(input: &str) -> bool {
    !input.contains('/') && !input.contains('\\') && input != "." && input != ".."
}

/// Text that can only be a path, never a model id (ids are `org/name`, without dots at the start or a file
/// extension at the end).
fn looks_like_path(input: &str) -> bool {
    input.starts_with('/')
        || input.starts_with('.')
        || input.starts_with('~')
        || input.ends_with(".gguf")
        || input.ends_with(".safetensors")
        || input.matches('/').count() > 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_pkg(root: &Path, folder: &str, id: &str, mlx: bool) -> PathBuf {
        let dir = root.join(folder);
        std::fs::create_dir_all(&dir).unwrap();
        let mut manifest = serde_json::json!({
            "model_id": id, "family": "test", "total_bytes": 1, "n_layers": 2, "hidden_dim": 1,
            "n_kv_heads": 1, "n_attn_heads": 1, "head_dim": 1, "vocab_size": 0,
            "shards": [{"path": if mlx { "model.safetensors" } else { "m.gguf" }, "layer_start": 0, "layer_end": 1, "bytes": 1}],
        });
        if mlx {
            manifest["engine"] = "mlx".into();
            manifest["package_format"] = "mlx-package-v1".into();
            std::fs::write(dir.join("config.json"), "{}").unwrap();
            std::fs::write(dir.join("model.safetensors"), "x").unwrap();
        } else {
            std::fs::write(dir.join("m.gguf"), "x").unwrap();
        }
        std::fs::write(dir.join(MANIFEST_FILENAME), manifest.to_string()).unwrap();
        dir
    }

    #[test]
    fn id_prefers_mlx_on_apple_silicon_and_gguf_flag_overrides() {
        let tmp = tempfile::tempdir().unwrap();
        let gguf_dir = write_pkg(tmp.path(), "M-Q4", "org/m", false);
        let mlx_dir = write_pkg(tmp.path(), "M-MLX", "org/m", true);

        let r = resolve("org/m", false, tmp.path()).unwrap();
        if mlx_runs_here() {
            assert_eq!(r.engine, Engine::Mlx);
            assert_eq!(r.weights, mlx_dir);
        } else {
            assert_eq!(r.engine, Engine::Gguf);
        }
        assert_eq!(r.model_id.as_deref(), Some("org/m"));

        let r = resolve("ORG/M", true, tmp.path()).unwrap();
        assert_eq!(r.engine, Engine::Gguf);
        assert_eq!(r.weights, gguf_dir.join("m.gguf"));
    }

    #[test]
    fn id_falls_back_to_gguf_when_only_gguf_installed() {
        let tmp = tempfile::tempdir().unwrap();
        write_pkg(tmp.path(), "M-Q4", "org/m", false);
        assert_eq!(resolve("org/m", false, tmp.path()).unwrap().engine, Engine::Gguf);
    }

    #[test]
    fn gguf_flag_with_only_mlx_installed_errors() {
        let tmp = tempfile::tempdir().unwrap();
        write_pkg(tmp.path(), "M-MLX", "org/m", true);
        let err = resolve("org/m", true, tmp.path()).unwrap_err().to_string();
        assert!(err.contains("only as MLX"), "{err}");
    }

    #[test]
    fn folder_name_and_folder_path_resolve_to_the_weights_file() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = write_pkg(tmp.path(), "M-Q4", "org/m", false);
        assert_eq!(resolve("M-Q4", false, tmp.path()).unwrap().weights, dir.join("m.gguf"));
        let by_path = resolve(dir.to_str().unwrap(), false, tmp.path()).unwrap();
        assert_eq!(by_path.weights, dir.join("m.gguf"));
        assert_eq!(by_path.model_id.as_deref(), Some("org/m"));
    }

    #[test]
    fn unknown_id_lists_installed_ids() {
        let tmp = tempfile::tempdir().unwrap();
        write_pkg(tmp.path(), "M-Q4", "org/m", false);
        let err = resolve("org/other", false, tmp.path()).unwrap_err();
        assert!(err.downcast_ref::<NotInstalled>().is_some());
        assert!(err.to_string().contains("org/m"), "{err}");
    }

    #[test]
    fn duplicate_ids_ask_for_a_folder() {
        let tmp = tempfile::tempdir().unwrap();
        write_pkg(tmp.path(), "A", "org/m", false);
        write_pkg(tmp.path(), "B", "org/m", false);
        let err = resolve("org/m", true, tmp.path()).unwrap_err().to_string();
        assert!(err.contains("more than one"), "{err}");
    }

    #[test]
    fn missing_path_is_reported_as_a_path() {
        let tmp = tempfile::tempdir().unwrap();
        let err = resolve("/nope/x.gguf", false, tmp.path()).unwrap_err().to_string();
        assert!(err.contains("no such file"), "{err}");
    }
}
