//! Published profiles from the machine's side: `aqd profile pull`, and publishing after every verify and tune
//! (skipped with `--disable-publish`).
//!
//! Profiles use the `aqd login` session: the current login, or `--web-url` / `AQD_WEB_URL` and `--token` / `AQD_TOKEN`.
//! Not logged in, verify and tune keep their results local and say so; pull needs a login.
//!
//! Flow for a new machine: `pull` writes the closest winner as this machine's profile, `verify` checks it, and
//! on a failure `tune` climbs from the pulled settings. Every verify and tune is published unless run with
//! `--disable-publish`; profiles keeps the fastest passing run per machine fingerprint as the winner.
//!
//! Profiles only checks a published run's shape. aqd drops settings this build doesn't accept before publishing,
//! and again after pulling, so what profiles holds and hands out is valid for the build that uses it.

use std::path::Path;

use anyhow::{bail, Context, Result};
use aqd_profile::publish::{MatchRequest, MatchResponse, RunRequest, RunResponse};
use aqd_profile::ProfileFile;
use reqwest::StatusCode;

use crate::credentials;
use crate::platform::{PlatformClient, PlatformError};
use crate::profile_verify::log;

/// A client for the logged-in web host, or `None` when there is no login (nor `AQD_TOKEN`).
fn profiles_client(token: Option<&str>, web_url: Option<&str>) -> Result<Option<PlatformClient>> {
    let env_url = std::env::var("AQD_WEB_URL").ok();
    let web_url = web_url.or(env_url.as_deref());
    let path = credentials::default_credentials_path();
    match credentials::resolve_token(token, web_url, &path)? {
        Some(resolved) => Ok(Some(PlatformClient::new(resolved)?)),
        None => Ok(None),
    }
}

fn platform_error(e: PlatformError) -> anyhow::Error {
    anyhow::anyhow!("{e}")
}

/// The error message profiles sent, or the raw body.
fn error_message(status: StatusCode, body: &str) -> String {
    let msg = serde_json::from_str::<serde_json::Value>(body)
        .ok()
        .and_then(|v| v["error"]["message"].as_str().or(v["error"].as_str()).map(str::to_string))
        .unwrap_or_else(|| body.trim().to_string());
    format!("{status}: {msg}")
}

/// Share a verify or tune result unless `disabled` (`--disable-publish`). Never fails the command: problems are
/// logged.
pub async fn publish(kind: &str, profile: &ProfileFile, disabled: bool) {
    if disabled {
        log("not published (--disable-publish)");
        return;
    }
    let client = match profiles_client(None, None) {
        Ok(Some(c)) => c,
        Ok(None) => {
            log("not published: run `aqd login` to publish results");
            return;
        }
        Err(e) => {
            log(format!("not published: {e:#}"));
            return;
        }
    };
    // Settings this build doesn't accept never leave the machine.
    let mut clean = profile.clone();
    for note in clean.strip_invalid() {
        log(format!("dropped an invalid setting during publishing: {note}"));
    }
    match send(&client, kind, &clean).await {
        Ok(r) => log(format!("published (run {})", r.run_id)),
        Err(e) => log(format!("publish failed (result kept locally): {e:#}")),
    }
}

async fn send(client: &PlatformClient, kind: &str, profile: &ProfileFile) -> Result<RunResponse> {
    let req = RunRequest {
        kind: kind.to_string(),
        profile: profile.to_toml()?,
    };
    let (status, body) = client.post_json("/api/v1/profiles/runs", &req).await.map_err(platform_error)?;
    if !status.is_success() {
        bail!("{}", error_message(status, &body));
    }
    serde_json::from_str(&body).context("invalid JSON from profiles")
}

pub struct PullArgs {
    pub model: String,
    pub web_url: Option<String>,
    pub token: Option<String>,
    pub force: bool,
}

/// `aqd profile pull`: write the closest published profile as this machine's profile, to be verified.
pub async fn pull(args: PullArgs) -> Result<i32> {
    let client = profiles_client(args.token.as_deref(), args.web_url.as_deref())?
        .ok_or_else(|| anyhow::anyhow!(credentials::not_logged_in(args.web_url.as_deref())))?;
    let weights = Path::new(&args.model);
    let manifest_path = aqd_model_package::sibling_manifest_path(weights).context("no package for --model")?;
    let manifest = aqd_model_package::ModelPackageManifest::from_file(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let engine = if manifest.is_mlx() { "mlx" } else { "gguf" };
    let model_id = manifest.model_id.clone();
    let path = aqd_profile::profile_path(&model_id, engine);
    let here = aqd_hardware::machine_fingerprint();
    let weights_sha = aqd_profile::manifest_weights_sha256(weights, None);
    log(format!("package {model_id} ({engine}); profile {}", path.display()));
    log(format!("machine {}", here.summary()));
    let local = std::fs::read_to_string(&path).ok().and_then(|t| ProfileFile::parse(&t).ok());
    if path.exists() && !args.force {
        bail!(
            "this machine already has a profile ({}); it is the machine's own best. Pass --force to replace it",
            path.display()
        );
    }

    let req = MatchRequest {
        package: model_id.clone(),
        engine: engine.to_string(),
        weights_sha256: weights_sha.clone().unwrap_or_default(),
        aqd_build: aqd_profile::AQD_BUILD.to_string(),
        machine: here.clone(),
    };
    let (status, body) = client.post_json("/api/v1/profiles/match", &req).await.map_err(platform_error)?;
    if status == StatusCode::NO_CONTENT {
        log("nothing to pull: run `aqd profile tune`");
        return Ok(3);
    }
    if status == StatusCode::NOT_FOUND {
        bail!("{} has no profiles", client.web_url());
    }
    if !status.is_success() {
        bail!("profiles: {}", error_message(status, &body));
    }
    let m: MatchResponse = serde_json::from_str(&body).context("invalid JSON from profiles")?;
    let mut p = ProfileFile::parse(&m.profile).context("profiles")?;
    if p.package != model_id || p.engine != engine {
        bail!("returned a profile for {} ({})", p.package, p.engine);
    }
    let from = p.machine.summary();
    adapt(&mut p, &here, &m.level, local.map(|l| l.ceiling).unwrap_or_default(), &manifest_path, engine);
    for note in p.strip_invalid() {
        log(format!("dropped a setting this build does not accept: {note}"));
    }
    p.resolve().context("the profile is not usable")?;
    p.write(&path)?;
    log(format!(
        "pulled profile (match: {}; {:.2} tok/s single-request on {from})",
        m.level, m.c1_tok_s
    ));
    log(format!("next: aqd profile verify --model {}", args.model));
    Ok(0)
}

/// Make a winner from another machine this machine's profile: its fingerprint, memory-sized settings clamped to
/// this machine, no verify record, this machine's own [ceiling]. Speed targets stay (verify checks them); the
/// greedy hash is only comparable on identical hardware, so it is dropped unless the match is exact.
fn adapt(
    p: &mut ProfileFile,
    here: &aqd_hardware::MachineFingerprint,
    level: &str,
    local_ceiling: toml::Table,
    manifest_path: &Path,
    engine: &str,
) {
    p.machine = here.clone();
    p.source = "profiles".into();
    p.last_verify.clear();
    p.ceiling = local_ceiling;
    if level != "exact" {
        p.verified.remove("greedy_sha256");
    }
    if engine == "mlx" {
        if let Some(v) = p.settings.get("prefix_cache_gb").and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64))) {
            let root = manifest_path.parent().unwrap_or(Path::new("."));
            let cap = crate::profile_tune::prefix_cache_gb(here.memory_bytes, crate::profile_tune::dir_bytes(root));
            if v > cap {
                log(format!("prefix_cache_gb {v} -> {cap} (this machine's memory)"));
                p.settings.insert("prefix_cache_gb".into(), toml::Value::Float(cap));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapt_makes_the_winner_this_machines() {
        let mut here = aqd_hardware::MachineFingerprint {
            os: "macos".into(),
            memory_bytes: 16 << 30,
            ..Default::default()
        };
        here.chassis = "Mac17,1".into();
        let mut p = ProfileFile {
            schema: aqd_profile::SCHEMA_VERSION,
            package: "qwen/qwen3.6-35b-a3b".into(),
            engine: "mlx".into(),
            weights_sha256: String::new(),
            aqd_build: aqd_profile::AQD_BUILD.into(),
            source: "tune".into(),
            allow_output_change: false,
            machine: aqd_hardware::MachineFingerprint {
                os: "macos".into(),
                memory_bytes: 64 << 30,
                chassis: "Mac17,9".into(),
                ..Default::default()
            },
            settings: toml::from_str("prefix_cache_gb = 11.3\nmtp_depth = 2").unwrap(),
            verified: toml::from_str("c1_tok_s = 143.9\ngreedy_sha256 = \"61de\"").unwrap(),
            last_verify: toml::from_str("result = \"tuned\"").unwrap(),
            ceiling: toml::from_str("c1_floor_tok_s = 175.4").unwrap(),
        };
        let dir = std::env::temp_dir().join(format!("aqd-adapt-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("w.safetensors"), vec![0u8; 1 << 20]).unwrap();
        adapt(&mut p, &here, "memory", toml::Table::new(), &dir.join("model-package.json"), "mlx");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(p.machine, here);
        assert_eq!(p.source, "profiles");
        assert!(p.last_verify.is_empty() && p.ceiling.is_empty());
        assert!(p.verified.get("greedy_sha256").is_none());
        assert_eq!(p.verified["c1_tok_s"].as_float(), Some(143.9));
        // 16 GB machine, ~1 MB of weights: a quarter of the free memory is just under 4 GB.
        assert_eq!(p.settings["prefix_cache_gb"].as_float(), Some(3.9));
        assert_eq!(p.settings["mtp_depth"].as_integer(), Some(2));
    }
}
