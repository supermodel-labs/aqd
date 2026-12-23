//! Machine x model tuning profiles.
//!
//! aqd keeps one profile per model package at `~/.aqd/profiles/<package>.toml`, written only by aqd (pulled from
//! profiles or from a local tuning run) and overwritten whenever it is updated. A worker loads it once at start-up,
//! before any engine starts:
//!
//! - values reach Rust code through [`var`];
//! - values reach the MLX sidecar through [`child_env`], set in its environment at spawn;
//! - a key absent from the profile runs at its default from `defaults.toml` (compiled in; see [`defaults`]), so no
//!   profile means no change. The engines hold no defaults of their own.
//!
//! Release builds read tuning settings only from the profile or the built-in defaults: `AQD_*` tuning and
//! development variables are ignored, and stripped from the sidecar's environment. Builds with the
//! `dev-overrides` feature also honour those variables (variable first, then profile), for development and
//! benchmarking.
//!
//! A profile is ignored (engine defaults run) when the file is unreadable or malformed, names an unknown engine or
//! another package, or was measured on other hardware. An invalid setting (unknown, wrong type, out of range, other
//! engine, or output-changing without `allow_output_change`; usually a newer aqd build that renamed or narrowed it)
//! is dropped on its own: the other settings still apply, and `aqd profile verify` checks the combination that runs.
//! When it applies, dropped settings and versions that changed since it was measured (aqd build, OS, GPU driver,
//! weights) are listed so `aqd profile show` can suggest re-verifying; nothing re-verifies automatically. The machine fingerprint is
//! taken once at worker start-up (only when a profile file exists) and by the profile commands when they run.

pub mod defaults;
pub mod publish;
pub mod schema;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{bail, Context, Result};
use aqd_hardware::MachineFingerprint;
use serde::{Deserialize, Serialize};

pub use schema::{Engine, Kind, Output, Setting, KERNEL_CONSTANTS, KERNEL_SWITCHES, SETTINGS};

/// 2: cross-platform `[machine]` fingerprint and `weights_sha256` in the profile key.
pub const SCHEMA_VERSION: u32 = 2;
pub const AQD_BUILD: &str = env!("CARGO_PKG_VERSION");

/// A profile file as stored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileFile {
    pub schema: u32,
    /// Model id, e.g. "qwen/qwen3.8-27b".
    pub package: String,
    /// "gguf" or "mlx".
    pub engine: String,
    /// SHA-256 of the weights the profile was tuned with (the manifest's digest for the loaded layer range);
    /// empty when the package declares none.
    #[serde(default)]
    pub weights_sha256: String,
    pub aqd_build: String,
    /// Where the values came from: "profiles", "local-tune" or "defaults".
    pub source: String,
    /// Required for any setting whose output class is `Changes`.
    #[serde(default)]
    pub allow_output_change: bool,
    /// The machine the profile was measured on.
    pub machine: MachineFingerprint,
    #[serde(default)]
    pub settings: toml::Table,
    /// Measurements the values were verified with (free-form; not read by the engines).
    #[serde(default, skip_serializing_if = "toml::Table::is_empty")]
    pub verified: toml::Table,
    /// The latest `aqd profile verify` on this machine: result, date, build and measurements.
    #[serde(default, skip_serializing_if = "toml::Table::is_empty")]
    pub last_verify: toml::Table,
    /// The computed ceiling for this machine and package (`aqd profile ceiling`): a reference for review, not a
    /// target. Measured speed above it means the ceiling model is missing something.
    #[serde(default, skip_serializing_if = "toml::Table::is_empty")]
    pub ceiling: toml::Table,
}

impl ProfileFile {
    pub fn parse(text: &str) -> Result<Self> {
        let p: Self = toml::from_str(text).context("parse profile")?;
        if p.schema != SCHEMA_VERSION {
            bail!(
                "profile schema {} is not supported (this aqd reads {SCHEMA_VERSION})",
                p.schema
            );
        }
        Ok(p)
    }

    pub fn to_toml(&self) -> Result<String> {
        Ok(format!(
            "# Written by aqd. Do not edit: aqd overwrites this file whenever the profile is updated.\n{}",
            toml::to_string(self).context("serialize profile")?
        ))
    }

    /// Write atomically (temp file + rename) so a reader never sees a half-written profile.
    pub fn write(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, self.to_toml()?)
            .with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| format!("rename to {}", path.display()))
    }

    /// Remove every invalid setting (see [`ProfileFile::resolve`]) and return one note per removed setting,
    /// e.g. `mtp_max_depth = 99: 99 is outside 1..=7`. An unknown engine removes nothing (`resolve` reports it).
    pub fn strip_invalid(&mut self) -> Vec<String> {
        let Ok(engine) = engine_of(&self.engine) else {
            return Vec::new();
        };
        let mut notes = Vec::new();
        let allow = self.allow_output_change;
        self.settings.retain(|key, value| match resolve_one(key, value, engine, allow) {
            Ok(_) => true,
            Err(e) => {
                notes.push(format!("{key} = {value}: {e:#}"));
                false
            }
        });
        notes
    }

    /// Validate every setting against the schema and render it as the string its engine variable takes. Errors
    /// on an unknown engine or on any invalid setting (unknown, wrong type, out of range, other engine, or
    /// output-changing without `allow_output_change`); call [`ProfileFile::strip_invalid`] first to drop those.
    pub fn resolve(&self) -> Result<BTreeMap<&'static str, String>> {
        let engine = engine_of(&self.engine)?;
        let mut out = BTreeMap::new();
        for (key, value) in &self.settings {
            let (k, v) = resolve_one(key, value, engine, self.allow_output_change)
                .with_context(|| format!("setting {key:?}"))?;
            out.insert(k, v);
        }
        Ok(out)
    }
}

fn engine_of(engine: &str) -> Result<Engine> {
    match engine {
        "gguf" => Ok(Engine::Gguf),
        "mlx" => Ok(Engine::Mlx),
        other => bail!("profile engine {other:?} must be \"gguf\" or \"mlx\""),
    }
}

fn resolve_one(
    key: &str,
    value: &toml::Value,
    engine: Engine,
    allow_output_change: bool,
) -> Result<(&'static str, String)> {
    let setting = schema::by_key(key).context("unknown setting")?;
    if setting.engine != Engine::Both && setting.engine != engine {
        bail!("for {:?}, profile is for {engine:?}", setting.engine);
    }
    if setting.output == Output::Changes && !allow_output_change {
        bail!("changes output; the profile must set allow_output_change = true");
    }
    Ok((setting.key, render(setting, value)?))
}

/// Check a TOML value against a setting's kind and render it as the engine variable string.
pub fn render(setting: &Setting, value: &toml::Value) -> Result<String> {
    use toml::Value as V;
    let int_in = |v: i64, min: i64, max: i64| -> Result<String> {
        if v < min || v > max {
            bail!("{v} is outside {min}..={max}");
        }
        Ok(v.to_string())
    };
    match (setting.kind, value) {
        (Kind::Bool, V::Boolean(b)) => Ok(if *b { "1" } else { "0" }.to_string()),
        (Kind::Int { min, max }, V::Integer(v)) => int_in(*v, min, max),
        (Kind::Float { min, max }, V::Float(f)) => float_in(*f, min, max),
        (Kind::Float { min, max }, V::Integer(v)) => float_in(*v as f64, min, max),
        (Kind::FloatList { min_len, max_len }, V::Array(items)) => {
            if items.len() < min_len || items.len() > max_len {
                bail!("{} values; expected {min_len}..={max_len}", items.len());
            }
            let parts = items
                .iter()
                .map(|item| match item {
                    V::Float(f) => float_in(*f, 0.0, f64::MAX),
                    V::Integer(v) => float_in(*v as f64, 0.0, f64::MAX),
                    other => bail!("list entry {other} is not a number"),
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(parts.join(","))
        }
        (Kind::Choice(options), V::String(s)) if options.contains(&s.as_str()) => Ok(s.clone()),
        (Kind::Choice(options), V::String(s)) => bail!("{s:?} is not one of {options:?}"),
        (Kind::AutoOrInt { .. }, V::String(s)) if s == "auto" => Ok("auto".into()),
        (Kind::AutoOrInt { min, max }, V::Integer(v)) => int_in(*v, min, max),
        (kind, other) => bail!("{other} does not fit {kind:?}"),
    }
}

fn float_in(f: f64, min: f64, max: f64) -> Result<String> {
    if !f.is_finite() || f < min || f > max {
        bail!("{f} is outside {min}..={max}");
    }
    // Display prints integral floats without a decimal point ("3"), which both Rust and Python parse.
    Ok(f.to_string())
}

/// Profile file name for a package: the catalog manifest's name with `.toml`, e.g.
/// "qwen/qwen3.8-27b" + mlx -> `qwen-qwen3.8-27b-mlx.toml`.
pub fn file_name(model_id: &str, engine: &str) -> String {
    let slug: String = model_id
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .collect();
    if engine == "mlx" {
        format!("{slug}-mlx.toml")
    } else {
        format!("{slug}.toml")
    }
}

pub fn profiles_dir() -> PathBuf {
    aqd_crypto::paths::worker_data_dir().join("profiles")
}

pub fn profile_path(model_id: &str, engine: &str) -> PathBuf {
    profiles_dir().join(file_name(model_id, engine))
}

/// Outcome of loading the profile at start-up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    /// No profile file: engine defaults.
    Missing,
    /// Applied. Lists what differs from what was measured: dropped invalid settings, and versions that changed
    /// (aqd build, OS, GPU driver, weights); empty when nothing did. Non-empty means `aqd profile show` suggests
    /// re-verifying.
    Applied(Vec<String>),
    /// Not applied (engine defaults run); needs `aqd profile verify` or re-tuning.
    Ignored(String),
}

#[derive(Debug)]
struct Active {
    status: Status,
    /// Profile key -> rendered value.
    values: BTreeMap<&'static str, String>,
    /// Model family for defaults (GGUF `general.architecture`, MLX `model_type`).
    family: Option<String>,
}

static ACTIVE: OnceLock<Active> = OnceLock::new();

/// Load the profile for this package once per process. Later calls return the first result. `family` picks the
/// model's defaults (defaults.toml): the GGUF's `general.architecture`, or the MLX config.json's `model_type`.
pub fn init(model_id: &str, engine: &str, weights_sha256: Option<&str>, family: Option<&str>) -> Status {
    ACTIVE
        .get_or_init(|| {
            let path = profile_path(model_id, engine);
            // Describing the machine runs OS queries: only do it when there is a profile to check.
            let (status, values) = if path.exists() {
                let fingerprint = aqd_hardware::machine_fingerprint();
                load(&path, model_id, engine, weights_sha256, &fingerprint)
            } else {
                (Status::Missing, BTreeMap::new())
            };
            log_status(&path, &status, &values);
            Active {
                status,
                values,
                family: family.map(str::to_string),
            }
        })
        .status
        .clone()
}

/// Load and check a profile without installing it. `weights_sha256` is the digest of the weights about to load
/// (`None` when the package declares none: not compared). `here` is this machine's fingerprint.
pub fn load(
    path: &Path,
    model_id: &str,
    engine: &str,
    weights_sha256: Option<&str>,
    here: &MachineFingerprint,
) -> (Status, BTreeMap<&'static str, String>) {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return (Status::Missing, BTreeMap::new())
        }
        Err(e) => {
            return (
                Status::Ignored(format!("read failed: {e}")),
                BTreeMap::new(),
            )
        }
    };
    let mut profile = match ProfileFile::parse(&text) {
        Ok(p) => p,
        Err(e) => return (Status::Ignored(format!("{e:#}")), BTreeMap::new()),
    };
    if profile.package != model_id || profile.engine != engine {
        let why = format!(
            "profile is for {} ({}), not {model_id} ({engine})",
            profile.package, profile.engine
        );
        return (Status::Ignored(why), BTreeMap::new());
    }
    if !profile.machine.same_hardware(here) {
        let why = format!("measured on other hardware ({})", profile.machine.summary());
        return (Status::Ignored(why), BTreeMap::new());
    }
    let dropped = profile.strip_invalid();
    let values = match profile.resolve() {
        Ok(v) => v,
        Err(e) => return (Status::Ignored(format!("{e:#}")), BTreeMap::new()),
    };

    let mut changed: Vec<String> = dropped.iter().map(|n| format!("setting {n} (ignored)")).collect();
    if profile.aqd_build != AQD_BUILD {
        changed.push(format!("aqd {} (now {AQD_BUILD})", profile.aqd_build));
    }
    if let Some(expected) = weights_sha256 {
        if !profile.weights_sha256.is_empty() && profile.weights_sha256 != expected {
            changed.push(format!(
                "weights {} (now {})",
                short(&profile.weights_sha256),
                short(expected)
            ));
        }
    }
    changed.extend(profile.machine.version_changes(here));
    (Status::Applied(changed), values)
}

fn short(hash: &str) -> &str {
    &hash[..hash.len().min(12)]
}

/// SHA-256 the package's manifest declares for the weights covering `layer_start..=layer_end` (the full model
/// when `None`), found from any file inside the package. `None` when there is no manifest or no digest.
pub fn manifest_weights_sha256(weights_path: &Path, layers: Option<(u32, u32)>) -> Option<String> {
    let manifest_path = aqd_model_package::sibling_manifest_path(weights_path)?;
    let manifest = aqd_model_package::ModelPackageManifest::from_file(&manifest_path).ok()?;
    let (start, end) = layers.unwrap_or((0, manifest.n_layers.saturating_sub(1)));
    aqd_model_package::expected_weight_sha256(&manifest, start, end)
}

fn log_status(path: &Path, status: &Status, values: &BTreeMap<&'static str, String>) {
    match status {
        Status::Missing => {
            tracing::info!(path = %path.display(), "no tuning profile; engine defaults")
        }
        Status::Applied(changed) if changed.is_empty() => {
            tracing::info!(path = %path.display(), settings = values.len(), "tuning profile applied")
        }
        Status::Applied(changed) => tracing::warn!(
            path = %path.display(), settings = values.len(), changed = %changed.join(", "),
            "tuning profile applied; differs from what was measured, consider `aqd profile verify`"
        ),
        Status::Ignored(why) => {
            tracing::warn!(path = %path.display(), why = %why, "tuning profile ignored; engine defaults")
        }
    }
    for key in values.keys() {
        if let Some(env) = schema::by_key(key).and_then(|s| s.env) {
            if DEV_OVERRIDES && std::env::var_os(env).is_some() {
                tracing::info!(
                    setting = key,
                    env,
                    "profile value overridden by environment"
                );
            }
        }
    }
}

/// The active profile's status, or `None` before [`init`].
pub fn status() -> Option<Status> {
    ACTIVE.get().map(|a| a.status.clone())
}

/// Profile values as rendered (profile key -> value), empty before [`init`] or without a profile.
pub fn values() -> BTreeMap<&'static str, String> {
    ACTIVE.get().map(|a| a.values.clone()).unwrap_or_default()
}

fn profile_value_for_env(env: &str) -> Option<String> {
    let setting = schema::by_env(env)?;
    ACTIVE.get()?.values.get(setting.key).cloned()
}

/// True in builds with the `dev-overrides` feature: `AQD_*` tuning and development variables are honoured.
pub const DEV_OVERRIDES: bool = cfg!(feature = "dev-overrides");

/// Development and A/B variables that are not profile settings: test hooks, traces, and switches kept only as
/// escape hatches for features that are always on. Read only in `dev-overrides` builds (through [`dev_var`]),
/// and stripped from the MLX sidecar's environment otherwise.
pub const DEV_ONLY: &[&str] = &[
    // read by Rust
    "AQD_NETSIM",
    "AQD_SPLIT_STUB",
    "AQD_SPLIT_TRACE",
    "AQD_SPLIT_PREFILL_BATCH",
    "AQD_SPLIT_PREFILL_CHECK",
    "AQD_MTP_TRACE",
    "AQD_MTP_LOOP",
    "AQD_MTP_PREFILL_LOGITS",
    // read by the MLX sidecar
    "AQD_EARLY_FIRST",
    "AQD_FAST_PREFILL",
    "AQD_INKLING_FAST",
    "AQD_POOL_HEADER_ANCHOR",
    "AQD_SPEC_TRACE",
    "AQD_TIMING",
];

/// Value of a setting for Rust engine code, read by its `AQD_*` name: the profile value, else its default
/// (`defaults.toml`; for a setting both engines read, the GGUF value). `NotPresent` for a computed default the
/// caller works out, or an unknown name. In `dev-overrides` builds the variable, when set, wins.
pub fn var(env: &str) -> Result<String, std::env::VarError> {
    if DEV_OVERRIDES {
        if let Ok(v) = std::env::var(env) {
            return Ok(v);
        }
    }
    if let Some(v) = profile_value_for_env(env) {
        return Ok(v);
    }
    let setting = schema::by_env(env).ok_or(std::env::VarError::NotPresent)?;
    defaults::rendered(setting.key, rust_engine(setting), active_family()).ok_or(std::env::VarError::NotPresent)
}

/// The model family given to [`init`], if any.
fn active_family() -> Option<&'static str> {
    ACTIVE.get()?.family.as_deref()
}

/// The engine whose default Rust code reads: MLX settings are read by the sidecar, the rest by GGUF code.
fn rust_engine(setting: &Setting) -> Engine {
    if setting.engine == Engine::Mlx {
        Engine::Mlx
    } else {
        Engine::Gguf
    }
}

/// [`var`] parsed: `None` for a computed default the caller works out. A development override that does not
/// parse is reported and the default used.
pub fn value<T: std::str::FromStr>(key: &str) -> Option<T> {
    let setting = schema::by_key(key)?;
    let Some(env) = setting.env else {
        return ACTIVE.get()?.values.get(key)?.parse().ok();
    };
    let raw = var(env).ok()?;
    match raw.trim().parse() {
        Ok(v) => Some(v),
        Err(_) => {
            tracing::warn!(env, value = %raw, "unparseable value; using the default");
            defaults::rendered(key, rust_engine(setting), active_family())?.parse().ok()
        }
    }
}

/// A switch setting: off for "0", "false", "no", "off" or empty.
pub fn flag(key: &str) -> bool {
    value::<String>(key).is_some_and(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off" | ""))
}

/// A development-only variable ([`DEV_ONLY`]): its value in `dev-overrides` builds, else `NotPresent`.
pub fn dev_var(env: &str) -> Result<String, std::env::VarError> {
    debug_assert!(DEV_ONLY.contains(&env), "{env} is not in DEV_ONLY");
    if DEV_OVERRIDES {
        std::env::var(env)
    } else {
        Err(std::env::VarError::NotPresent)
    }
}

/// Environment changes for a child engine process (the MLX sidecar).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ChildEnv {
    /// Variables to remove from the inherited environment.
    pub remove: Vec<&'static str>,
    /// Variables to set: every MLX setting's value (the profile's, else the default for the model).
    pub set: Vec<(&'static str, String)>,
}

/// What to change in the MLX sidecar's environment so it runs with exactly the profile and, for everything the
/// profile leaves out, the defaults for a model whose config.json has `model_type` (plus, in `dev-overrides`
/// builds, any variables the developer set). Computed defaults are not passed: the engine works them out.
pub fn child_env(model_type: Option<&str>) -> ChildEnv {
    let values = ACTIVE.get().map(|a| &a.values);
    child_env_for(values.unwrap_or(&BTreeMap::new()), model_type, DEV_OVERRIDES, |e| std::env::var_os(e).is_some())
}

fn child_env_for(
    values: &BTreeMap<&'static str, String>,
    model_type: Option<&str>,
    dev: bool,
    is_set: impl Fn(&str) -> bool,
) -> ChildEnv {
    let remove = if dev {
        Vec::new()
    } else {
        SETTINGS.iter().filter_map(|s| s.env).chain(DEV_ONLY.iter().copied()).collect()
    };
    let set = SETTINGS
        .iter()
        .filter(|s| s.engine != Engine::Gguf)
        .filter_map(|s| {
            let env = s.env?;
            if dev && is_set(env) {
                return None;
            }
            let value = match values.get(s.key) {
                Some(v) => v.clone(),
                None => defaults::rendered(s.key, Engine::Mlx, model_type)?,
            };
            Some((env, value))
        })
        .collect();
    ChildEnv { remove, set }
}

/// Where a setting's effective value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Profile,
    Default,
    /// Worked out by the engine at run time.
    Computed,
}

/// Every setting `engine` reads, with the value it runs at for a model of `family` (see [`init`]): the profile's
/// (`values`, as rendered), else the default. `None` value = computed by the engine.
pub fn effective(
    engine: Engine,
    family: Option<&str>,
    values: &BTreeMap<&'static str, String>,
) -> Vec<(&'static Setting, Option<String>, Source)> {
    SETTINGS
        .iter()
        .filter(|s| s.engine == Engine::Both || s.engine == engine)
        .map(|s| match values.get(s.key) {
            Some(v) => (s, Some(v.clone()), Source::Profile),
            None => match defaults::rendered(s.key, engine, family) {
                Some(v) => (s, Some(v), Source::Default),
                None => (s, None, Source::Computed),
            },
        })
        .collect()
}

/// `model_type` from an MLX package's config.json (`dir` or the directory of a file in it).
pub fn model_type(path: &Path) -> Option<String> {
    let dir = if path.is_file() { path.parent()? } else { path };
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get("model_type")?.as_str().map(str::to_string)
}

/// GGUF MTP draft depth from the profile (overrides the model package's `mtp.n_max`).
pub fn mtp_n_max() -> Option<u32> {
    ACTIVE.get()?.values.get("mtp_n_max")?.parse().ok()
}

#[cfg(test)]
mod tests;
