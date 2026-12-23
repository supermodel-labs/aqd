//! `aqd profile verify`: measure this machine with its tuning profile and keep or reject the profile.
//!
//! Runs the model as `aqd join` would (production defaults, the profile applied, `AQD_*` tuning variables
//! cleared so only the profile counts), on private local ports with a throwaway identity, then measures with
//! a fixed prompt panel (the inference-optimisation skill's bench panel):
//!
//! - `ttft_ms`: median of 8 short requests (single samples mislead);
//! - `c1_tok_s`: median single-request decode over 6 prompts x 512 tokens;
//! - `c4_tok_s`: aggregate of 4 concurrent requests x 512 tokens, median of 2 rounds;
//! - `prefill_tok_s`: ~2.8k-token document, median of 3 (unique header defeats prefix caching);
//! - `greedy_sha256`: hash of one greedy completion, a correctness check on identical hardware.
//!
//! The profile's `[verified]` table holds the targets. Pass = every target met within tolerance: the profile
//! is kept, its build/OS stamp updated, and the result written to `[last_verify]`. Fail = the profile is
//! renamed `<name>.toml.rejected` so engine defaults run. No profile or no targets = measure and report
//! (`--record` writes the measurements as targets).
//!
//! Exit codes: 0 pass, 2 fail (rejected), 3 nothing to compare against.

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use aqd_profile::{ProfileFile, Status};
use futures::StreamExt;
use sha2::{Digest, Sha256};

/// Bump when the prompts or measurement procedure change: targets from another panel are not comparable.
pub const PANEL_VERSION: i64 = 1;

const PROMPTS: [&str; 6] = [
    "Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
    "Explain, step by step, how TCP congestion control works, including slow start and fast recovery.",
    "Write a short story (about 600 words) about a lighthouse keeper who finds a message in a bottle.",
    "Compare B-trees and LSM-trees for a write-heavy database workload. Use a table and give a recommendation.",
    "Write a bash script that backs up a directory to a timestamped tar.gz and keeps only the last 7 backups.",
    "Summarise the causes and consequences of the 1929 stock market crash in five paragraphs.",
];
const SHORT_PROMPTS: [&str; 8] = [
    "Say hello.",
    "Reply with the single word: ready",
    "Name a colour.",
    "What is 2+2?",
    "Reply with the single word: ok",
    "Name a fruit.",
    "Say goodbye.",
    "Name an animal.",
];
const GREEDY_PROMPT: &str = "Explain how a hash map handles collisions, in detail.";
const WORDS: [&str; 20] = [
    "river", "stone", "paper", "cloud", "engine", "garden", "silver", "market", "winter", "orange", "signal",
    "harbor", "violet", "candle", "forest", "mirror", "thunder", "copper", "meadow", "lantern",
];

pub struct VerifyArgs {
    pub model: String,
    pub cooldown_s: u64,
    /// Allowed shortfall on throughput targets (0.10 = 10% below target still passes).
    pub tp_tolerance: f64,
    /// Allowed excess on the TTFT target (0.25 = 25% above target still passes).
    pub ttft_tolerance: f64,
    pub allow_battery: bool,
    pub force: bool,
    pub record: bool,
    /// Keep the result local (don't publish it to profiles).
    pub disable_publish: bool,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Measured {
    pub ttft_ms: f64,
    pub c1_tok_s: f64,
    pub c4_tok_s: f64,
    pub prefill_tok_s: f64,
    pub prefill_tokens: u64,
    pub greedy_sha256: String,
}

pub(crate) fn log(msg: impl AsRef<str>) {
    let t = chrono::Local::now().format("%H:%M:%S");
    println!("{t} {}", msg.as_ref());
}

pub async fn run(args: VerifyArgs) -> Result<i32> {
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

    // ---- preconditions ----
    if !args.allow_battery && !on_ac_power() {
        bail!("not on AC power; measurements on battery run 8-10% slow (pass --allow-battery to override)");
    }
    let busy = other_gpu_engines();
    if !busy.is_empty() {
        if !args.force {
            bail!("other inference engines are running (measurements would be contended):\n  {}\npass --force to measure anyway", busy.join("\n  "));
        }
        log(format!("warning: measuring with other engines running: {}", busy.join("; ")));
    }

    // ---- the profile as it stands ----
    let (status, _) = aqd_profile::load(&path, &model_id, engine, weights_sha.as_deref(), &here);
    let profile = match &status {
        Status::Missing => None,
        Status::Ignored(why) => {
            log(format!("profile is not usable on this machine: {why}"));
            reject(&path)?;
            return Ok(2);
        }
        Status::Applied(_) => {
            // Invalid settings were not applied: drop them so the file written below matches what ran.
            let mut p = ProfileFile::parse(&std::fs::read_to_string(&path)?)?;
            p.strip_invalid();
            Some(p)
        }
    };
    if let Status::Applied(changed) = &status {
        if !changed.is_empty() {
            log(format!("profile differs from what was measured: {}", changed.join(", ")));
        }
    }
    let targets = profile.as_ref().map(targets_of).unwrap_or_default();

    // ---- measure ----
    if args.cooldown_s > 0 {
        log(format!("cooling down {} s (machine idle, no engine loaded)", args.cooldown_s));
        tokio::time::sleep(Duration::from_secs(args.cooldown_s)).await;
    }
    let measured = measure(weights, &path, profile.is_some()).await?;
    log(format!(
        "measured: ttft {:.0} ms | c1 {:.2} tok/s | c4 {:.2} tok/s | prefill {:.0} tok/s ({} tokens) | greedy {}",
        measured.ttft_ms, measured.c1_tok_s, measured.c4_tok_s, measured.prefill_tok_s, measured.prefill_tokens,
        &measured.greedy_sha256[..12]
    ));

    // ---- decide ----
    if targets.is_empty() {
        if args.record {
            let mut p = profile.unwrap_or_else(|| new_profile(&model_id, engine, weights_sha.as_deref(), &here));
            p.verified = measured_table(&measured);
            stamp(&mut p, &here, weights_sha.as_deref(), &measured, "recorded");
            p.write(&path)?;
            crate::profile_publish::publish("verify", &p, args.disable_publish).await;
            log(format!("recorded these measurements as the profile's targets: {}", path.display()));
            return Ok(0);
        }
        log(if profile.is_none() {
            "no profile for this machine and package: engine defaults (needs tuning)"
        } else {
            "profile has no targets from this panel: nothing to compare (needs tuning or --record)"
        });
        return Ok(3);
    }
    let checks = compare(&targets, &measured, args.tp_tolerance, args.ttft_tolerance);
    for c in &checks {
        log(format!("  {} {:<14} target {:>10} measured {:>10}  limit {}", if c.ok { "ok  " } else { "FAIL" }, c.name, c.target, c.measured, c.limit));
    }
    let mut p = profile.expect("targets imply a profile");
    if checks.iter().all(|c| c.ok) {
        stamp(&mut p, &here, weights_sha.as_deref(), &measured, "pass");
        p.write(&path)?;
        crate::profile_publish::publish("verify", &p, args.disable_publish).await;
        log("PASS: profile kept");
        Ok(0)
    } else {
        stamp(&mut p, &here, weights_sha.as_deref(), &measured, "fail");
        p.write(&path)?;
        reject(&path)?;
        crate::profile_publish::publish("verify", &p, args.disable_publish).await;
        log("FAIL: profile rejected; engine defaults will run (needs re-tuning)");
        Ok(2)
    }
}

fn targets_of(p: &ProfileFile) -> toml::Table {
    let panel = p.verified.get("panel").and_then(|v| v.as_integer());
    if panel != Some(PANEL_VERSION) {
        return toml::Table::new();
    }
    p.verified.clone()
}

pub(crate) fn measured_table(m: &Measured) -> toml::Table {
    let mut t = toml::Table::new();
    t.insert("panel".into(), toml::Value::Integer(PANEL_VERSION));
    t.insert("ttft_ms".into(), toml::Value::Float(round1(m.ttft_ms)));
    t.insert("c1_tok_s".into(), toml::Value::Float(round2(m.c1_tok_s)));
    t.insert("c4_tok_s".into(), toml::Value::Float(round2(m.c4_tok_s)));
    t.insert("prefill_tok_s".into(), toml::Value::Float(round1(m.prefill_tok_s)));
    t.insert("greedy_sha256".into(), toml::Value::String(m.greedy_sha256.clone()));
    t
}

/// Record the check in `[last_verify]`. On a pass the recorded weights, build and versions (OS, drivers) are
/// brought up to date, which clears the "measured with other versions" note that prompted the check.
pub(crate) fn stamp(
    p: &mut ProfileFile,
    here: &aqd_hardware::MachineFingerprint,
    weights_sha256: Option<&str>,
    m: &Measured,
    result: &str,
) {
    let mut t = measured_table(m);
    t.insert("result".into(), toml::Value::String(result.into()));
    t.insert("date".into(), toml::Value::String(chrono::Local::now().format("%Y-%m-%d %H:%M").to_string()));
    t.insert("aqd_build".into(), toml::Value::String(aqd_profile::AQD_BUILD.into()));
    t.insert("os_version".into(), toml::Value::String(here.os_version.clone()));
    p.last_verify = t;
    if result != "fail" {
        p.aqd_build = aqd_profile::AQD_BUILD.into();
        p.machine = here.clone();
        if let Some(w) = weights_sha256 {
            p.weights_sha256 = w.into();
        }
    }
}

pub(crate) fn new_profile(
    model_id: &str,
    engine: &str,
    weights_sha256: Option<&str>,
    here: &aqd_hardware::MachineFingerprint,
) -> ProfileFile {
    ProfileFile {
        schema: aqd_profile::SCHEMA_VERSION,
        package: model_id.into(),
        engine: engine.into(),
        weights_sha256: weights_sha256.unwrap_or_default().into(),
        aqd_build: aqd_profile::AQD_BUILD.into(),
        source: "defaults".into(),
        allow_output_change: false,
        machine: here.clone(),
        settings: toml::Table::new(),
        verified: toml::Table::new(),
        last_verify: toml::Table::new(),
        ceiling: toml::Table::new(),
    }
}

fn reject(path: &Path) -> Result<()> {
    let rejected = PathBuf::from(format!("{}.rejected", path.display()));
    std::fs::rename(path, &rejected).with_context(|| format!("rename {}", path.display()))?;
    log(format!("moved to {}", rejected.display()));
    Ok(())
}

pub struct Check {
    pub name: &'static str,
    pub ok: bool,
    pub target: String,
    pub measured: String,
    pub limit: String,
}

/// Compare measurements with the targets present. Throughput must reach target x (1 - tol); TTFT must stay
/// under target x (1 + ttft_tol); the greedy hash must match exactly.
pub fn compare(targets: &toml::Table, m: &Measured, tol: f64, ttft_tol: f64) -> Vec<Check> {
    let num = |k: &str| targets.get(k).and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64)));
    let mut out = Vec::new();
    for (name, value) in [("c1_tok_s", m.c1_tok_s), ("c4_tok_s", m.c4_tok_s), ("prefill_tok_s", m.prefill_tok_s)] {
        if let Some(t) = num(name) {
            let floor = t * (1.0 - tol);
            out.push(Check { name, ok: value >= floor, target: format!("{t:.2}"), measured: format!("{value:.2}"), limit: format!(">= {floor:.2}") });
        }
    }
    if let Some(t) = num("ttft_ms") {
        let ceiling = t * (1.0 + ttft_tol);
        out.push(Check { name: "ttft_ms", ok: m.ttft_ms <= ceiling, target: format!("{t:.0}"), measured: format!("{:.0}", m.ttft_ms), limit: format!("<= {ceiling:.0}") });
    }
    if let Some(t) = targets.get("greedy_sha256").and_then(|v| v.as_str()) {
        out.push(Check { name: "greedy_sha256", ok: t == m.greedy_sha256, target: t[..t.len().min(12)].into(), measured: m.greedy_sha256[..12].into(), limit: "exact".into() });
    }
    out
}

// ---------- measuring ----------

async fn measure(weights: &Path, profile_path: &Path, expect_profile: bool) -> Result<Measured> {
    let log_path = profile_path.with_extension("verify.log");
    measure_in(weights, None, &log_path, expect_profile, Scope::Full).await
}

/// What a measurement covers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scope {
    /// Everything verify checks (TTFT, single request, 4 concurrent, prefill, greedy hash).
    Full,
    /// Single-request decode and the greedy hash only (what the tuning search scores on).
    DecodeOnly,
}

/// Start `aqd join` (with `AQD_HOME` = `aqd_home` when given, so it loads the profile there), measure, stop.
pub(crate) async fn measure_in(
    weights: &Path,
    aqd_home: Option<&Path>,
    log_path: &Path,
    expect_profile: bool,
    scope: Scope,
) -> Result<Measured> {
    let dir = std::env::temp_dir().join(format!("aqd-measure-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let port = free_port()?;
    let health = free_port()?;
    let mut server =
        Server::start(weights, &dir.join("measure.identity"), port, health, log_path, aqd_home)?;
    let result = async {
        let base = format!("http://127.0.0.1:{port}");
        let client = reqwest::Client::builder().timeout(Duration::from_secs(900)).build()?;
        let model = server.wait_ready(&client, &base).await?;
        let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
        if expect_profile && !log_text.contains("tuning profile applied") {
            bail!("the server did not apply the profile (see {})", log_path.display());
        }
        if scope == Scope::Full {
            log(format!("server ready ({model}); log {}", log_path.display()));
        }
        measure_with(&client, &base, &model, scope).await
    }
    .await;
    server.stop();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

async fn measure_with(client: &reqwest::Client, base: &str, model: &str, scope: Scope) -> Result<Measured> {
    let mut m = Measured::default();
    chat(client, base, model, "Say hello.", 16, 0.6).await?; // warm-up, not measured

    if scope == Scope::Full {
        let mut ttft = Vec::new();
        for p in SHORT_PROMPTS {
            ttft.push(chat(client, base, model, p, 8, 0.6).await?.ttft_s * 1000.0);
        }
        m.ttft_ms = median(&mut ttft);
        log(format!("ttft samples (ms) {:?}", ttft.iter().map(|v| v.round()).collect::<Vec<_>>()));
    }

    let mut c1 = Vec::new();
    for p in PROMPTS {
        if let Some(d) = chat(client, base, model, p, 512, 0.6).await?.decode_tok_s {
            c1.push(d);
        }
    }
    m.c1_tok_s = median(&mut c1);
    if scope == Scope::DecodeOnly {
        let g = chat(client, base, model, GREEDY_PROMPT, 128, 0.0).await?;
        m.greedy_sha256 = hex::encode(Sha256::digest(g.text.as_bytes()));
        return Ok(m);
    }
    log(format!("c1 samples (tok/s) {:?}", c1.iter().map(|v| round2(*v)).collect::<Vec<_>>()));

    let mut c4 = Vec::new();
    for round in 0..2 {
        let t0 = Instant::now();
        let futs = (0..4).map(|i| chat(client, base, model, PROMPTS[(i + round * 4) % PROMPTS.len()], 512, 0.6));
        let rs = futures::future::try_join_all(futs).await?;
        let toks: u64 = rs.iter().map(|r| r.completion_tokens).sum();
        c4.push(toks as f64 / t0.elapsed().as_secs_f64());
    }
    m.c4_tok_s = median(&mut c4);
    log(format!("c4 rounds (tok/s) {:?}", c4.iter().map(|v| round2(*v)).collect::<Vec<_>>()));

    let mut pre = Vec::new();
    for rep in 0..3 {
        let r = chat(client, base, model, &document(4096, 4096 + rep), 1, 0.0).await?;
        if r.prompt_tokens > 0 {
            m.prefill_tokens = r.prompt_tokens;
            pre.push(r.prompt_tokens as f64 / r.ttft_s);
        }
    }
    m.prefill_tok_s = median(&mut pre);

    let g = chat(client, base, model, GREEDY_PROMPT, 128, 0.0).await?;
    m.greedy_sha256 = hex::encode(Sha256::digest(g.text.as_bytes()));
    Ok(m)
}

struct Sample {
    ttft_s: f64,
    decode_tok_s: Option<f64>,
    completion_tokens: u64,
    prompt_tokens: u64,
    text: String,
}

/// One streamed chat completion; the first content or reasoning token marks TTFT.
async fn chat(client: &reqwest::Client, base: &str, model: &str, prompt: &str, max_tokens: u32, temperature: f64) -> Result<Sample> {
    let body = serde_json::json!({
        "model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
        "stream": true, "stream_options": {"include_usage": true}, "temperature": temperature,
    });
    let t0 = Instant::now();
    let resp = client.post(format!("{base}/v1/chat/completions")).json(&body).send().await?.error_for_status()?;
    let mut stream = resp.bytes_stream();
    let (mut buf, mut first, mut text) = (String::new(), None::<Instant>, String::new());
    let (mut completion_tokens, mut prompt_tokens) = (0u64, 0u64);
    'outer: while let Some(chunk) = stream.next().await {
        buf.push_str(&String::from_utf8_lossy(&chunk?));
        while let Some(nl) = buf.find('\n') {
            let line: String = buf.drain(..=nl).collect();
            let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
            if data == "[DONE]" {
                break 'outer;
            }
            let ev: serde_json::Value = match serde_json::from_str(data) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if let Some(u) = ev.get("usage").filter(|u| !u.is_null()) {
                completion_tokens = u["completion_tokens"].as_u64().unwrap_or(0);
                prompt_tokens = u["prompt_tokens"].as_u64().unwrap_or(0);
            }
            for ch in ev["choices"].as_array().into_iter().flatten() {
                let d = &ch["delta"];
                let piece = [&d["content"], &d["reasoning_content"], &d["reasoning"]]
                    .iter()
                    .filter_map(|v| v.as_str())
                    .collect::<String>();
                if !piece.is_empty() {
                    first.get_or_insert_with(Instant::now);
                    text.push_str(&piece);
                }
            }
        }
    }
    let end = Instant::now();
    let first = first.unwrap_or(end);
    let gen_s = (end - first).as_secs_f64();
    let decode_tok_s = (completion_tokens > 1 && gen_s > 0.0).then(|| (completion_tokens - 1) as f64 / gen_s);
    Ok(Sample { ttft_s: (first - t0).as_secs_f64(), decode_tok_s, completion_tokens, prompt_tokens, text })
}

/// ~`tokens`-token filler document with a unique header (defeats prefix caching) and a short question.
fn document(tokens: usize, seed: u64) -> String {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let n_words = (tokens as f64 / 1.6) as usize;
    let mut words = Vec::with_capacity(n_words);
    for _ in 0..n_words {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        words.push(WORDS[((x >> 33) % WORDS.len() as u64) as usize]);
    }
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("[doc {seed}-{nanos}] {}\n\nIn one word, which word appears first in the document above?", words.join(" "))
}

fn median(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

pub(crate) fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

// ---------- the server under test ----------

struct Server {
    child: Child,
}

impl Server {
    fn start(
        weights: &Path,
        identity: &Path,
        port: u16,
        health: u16,
        log_path: &Path,
        aqd_home: Option<&Path>,
    ) -> Result<Self> {
        let exe = std::env::current_exe().context("locate aqd binary")?;
        let log = std::fs::File::create(log_path).with_context(|| format!("create {}", log_path.display()))?;
        let mut cmd = Command::new(exe);
        cmd.arg("join")
            .arg("--model")
            .arg(weights)
            .arg("--identity")
            .arg(identity)
            .arg("--local-listen")
            .arg(format!("127.0.0.1:{port}"))
            .arg("--health-listen")
            .arg(format!("127.0.0.1:{health}"))
            .stdin(Stdio::null())
            .stdout(log.try_clone()?)
            .stderr(log);
        if let Some(home) = aqd_home {
            cmd.env("AQD_HOME", home);
        }
        // Only the profile may tune the run: clear every tuning variable it covers.
        for s in aqd_profile::SETTINGS {
            if let Some(env) = s.env {
                cmd.env_remove(env);
            }
        }
        Ok(Self { child: cmd.spawn().context("start aqd join")? })
    }

    async fn wait_ready(&mut self, client: &reqwest::Client, base: &str) -> Result<String> {
        let deadline = Instant::now() + Duration::from_secs(900);
        loop {
            if let Some(status) = self.child.try_wait()? {
                bail!("server exited during start-up ({status})");
            }
            if let Ok(resp) = client.get(format!("{base}/v1/models")).send().await {
                if let Ok(v) = resp.json::<serde_json::Value>().await {
                    if let Some(id) = v["data"][0]["id"].as_str() {
                        return Ok(id.to_string());
                    }
                }
            }
            if Instant::now() > deadline {
                bail!("server not ready after 900 s");
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    /// Graceful stop (SIGINT, as Ctrl+C), then kill; also ends the engine's own children.
    fn stop(&mut self) {
        let pid = self.child.id().to_string();
        let kids = Command::new("pgrep").args(["-P", &pid]).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
        let _ = Command::new("kill").args(["-INT", &pid]).status();
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                break;
            }
            std::thread::sleep(Duration::from_millis(250));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
        for k in kids.split_whitespace() {
            // Usually already gone (the worker stops its engine); ignore "no such process".
            let _ = Command::new("kill").args(["-TERM", k]).stderr(Stdio::null()).status();
        }
    }
}

/// A measurement abandoned midway (a tune interrupted, an error) still stops its server.
impl Drop for Server {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            self.stop();
        }
    }
}

fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?.local_addr()?.port())
}

pub(crate) fn on_ac_power() -> bool {
    if cfg!(target_os = "macos") {
        return Command::new("pmset").args(["-g", "batt"]).output().map(|o| String::from_utf8_lossy(&o.stdout).contains("AC Power")).unwrap_or(true);
    }
    true
}

/// Other inference engines that would contend for the GPU: aqd workers, Ollama runners, MLX sidecars.
/// How busy the GPU is right now, in percent (macOS: IOAccelerator's "Device Utilization %"); `None` where it can't
/// be read.
pub(crate) fn gpu_busy_percent() -> Option<u32> {
    let out = Command::new("ioreg").args(["-r", "-d", "1", "-c", "IOAccelerator"]).output().ok()?;
    parse_gpu_busy(&String::from_utf8_lossy(&out.stdout))
}

fn parse_gpu_busy(ioreg: &str) -> Option<u32> {
    let key = "\"Device Utilization %\"=";
    let at = ioreg.find(key)? + key.len();
    let digits: String = ioreg[at..].chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub(crate) fn other_gpu_engines() -> Vec<String> {
    let me = std::process::id();
    let out = Command::new("ps").args(["-Ao", "pid=,args="]).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    out.lines()
        .filter_map(|l| {
            let l = l.trim();
            let (pid, args) = l.split_once(' ')?;
            let pid: u32 = pid.parse().ok()?;
            let busy = (args.contains("aqd") && args.contains(" join ")) || args.contains("ollama runner") || args.contains("mlx_engine.py") || args.contains("llama-server");
            // Program and subcommand only: flag values can hold credentials (e.g. --enroll tokens).
            let shown = args.split(" --").next().unwrap_or(args).chars().take(140).collect::<String>();
            (busy && pid != me).then(|| format!("{pid} {shown}"))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_gpu_busy_from_ioreg() {
        let out = r#"  | |   "PerformanceStatistics" = {"In use system memory"=123,"Device Utilization %"=17,"Renderer Utilization %"=4}"#;
        assert_eq!(parse_gpu_busy(out), Some(17));
        assert_eq!(parse_gpu_busy("no accelerator"), None);
    }

    fn targets(c1: f64, ttft: f64, sha: &str) -> toml::Table {
        let mut t = toml::Table::new();
        t.insert("panel".into(), toml::Value::Integer(PANEL_VERSION));
        t.insert("c1_tok_s".into(), toml::Value::Float(c1));
        t.insert("ttft_ms".into(), toml::Value::Float(ttft));
        t.insert("greedy_sha256".into(), toml::Value::String(sha.into()));
        t
    }

    fn measured(c1: f64, ttft: f64, sha: &str) -> Measured {
        Measured { c1_tok_s: c1, ttft_ms: ttft, greedy_sha256: sha.into(), ..Default::default() }
    }

    #[test]
    fn within_tolerance_passes() {
        let sha = "a".repeat(64);
        let checks = compare(&targets(30.0, 200.0, &sha), &measured(27.5, 240.0, &sha), 0.10, 0.25);
        assert!(checks.iter().all(|c| c.ok));
        assert_eq!(checks.len(), 3);
    }

    #[test]
    fn slow_decode_or_ttft_or_other_output_fails() {
        let sha = "a".repeat(64);
        let t = targets(30.0, 200.0, &sha);
        assert!(!compare(&t, &measured(26.9, 200.0, &sha), 0.10, 0.25).iter().all(|c| c.ok));
        assert!(!compare(&t, &measured(30.0, 251.0, &sha), 0.10, 0.25).iter().all(|c| c.ok));
        assert!(!compare(&t, &measured(30.0, 200.0, &"b".repeat(64)), 0.10, 0.25).iter().all(|c| c.ok));
    }

    #[test]
    fn targets_from_another_panel_are_not_used() {
        let mut p = super::new_profile("m/x", "gguf", None, &aqd_hardware::MachineFingerprint::default());
        p.verified = targets(30.0, 200.0, "x");
        assert!(!targets_of(&p).is_empty());
        p.verified.insert("panel".into(), toml::Value::Integer(PANEL_VERSION + 1));
        assert!(targets_of(&p).is_empty());
    }

    #[test]
    fn median_and_document() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        let d = document(4096, 1);
        assert!(d.split_whitespace().count() > 2000);
        assert_ne!(document(4096, 1), d); // unique header every call
    }
}
