//! `aqd profile tune`: hill-climb this machine's profile for a package, the way the inference-optimisation skill
//! does it by hand.
//!
//! - A baseline run of the starting settings (the current profile, or engine defaults).
//! - Levers in the skill's order, cheapest first: speculative decoding, concurrency, kernel variants. Prefill
//!   chunk size is left out until a long-context stability gate exists (larger chunks ran out of memory at 32K).
//! - One change per experiment, run between two controls (the current best). A change is kept when its target
//!   metric beats both controls and no other metric falls more than 3% below the worse control (TTFT: 10% above).
//!   Cost-curve settings measured by `aqd profile ceiling` are kept unless something regresses.
//! - Kernel constants (GPU kernel launch settings) are searched only with `--with-kernels` (after the other levers)
//!   or `--kernels-only`.
//! - Exact and unmeasured settings must keep the greedy output of the baseline; rounding-class settings must pass
//!   a KL check against the baseline (at most 2x the 1-row vs 4-row noise floor, minimum 1e-3). GGUF has no KL
//!   check: its rounding-class settings must keep the greedy output too.
//! - A cooldown (default 5 minutes, no engine loaded) before every timed run. Its last 30 s sample the GPU: if other
//!   apps keep it more than 15% busy on average, the run waits for it to settle (at most 1 more minute, so at most
//!   6 minutes between runs; then measured anyway, with a warning). Light use slows the controls and the candidate
//!   alike, so it doesn't wait for that.
//! - An experiment whose two controls differ by more than 3% is flagged noisy (other apps on the GPU): its decision
//!   stands but is listed in the final summary as not evidence.
//! - Every run and decision is appended to a journal; a killed tune replays its decisions and carries on.
//! - Ends with a full measurement of the winner, written as the profile with its `[verified]` targets;
//!   `[ceiling]` is kept.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use aqd_profile::{Output, ProfileFile, Status};
use serde_json::{json, Value};

use crate::profile_verify::{
    gpu_busy_percent, log, measure_in, measured_table, new_profile, on_ac_power, other_gpu_engines, stamp,
    Measured, Scope,
};

pub struct TuneArgs {
    pub model: String,
    pub cooldown_s: u64,
    pub allow_battery: bool,
    pub force: bool,
    /// Discard the journal and start again.
    pub restart: bool,
    /// Keep the result local (don't publish it to profiles).
    pub disable_publish: bool,
    /// Whether the kernel constants are searched.
    pub kernels: Kernels,
}

/// The kernel constants (`aqd_profile::KERNEL_CONSTANTS`: GPU kernel launch settings) are searched only on request.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kernels {
    /// The other levers only (the default).
    Off,
    /// The other levers, then the kernel constants (`--with-kernels`).
    With,
    /// The kernel constants only (`--kernels-only`).
    Only,
}

/// One kernel-constant climb: key, ladder, rule.
type KernelClimb = (&'static str, &'static [i64], Rule);

/// Share of a GGUF's matmul weight bytes below which a quant type's kernel setting is not searched (it cannot move
/// decode by more than run-to-run noise).
const KERNEL_MIN_SHARE: f64 = 0.05;

/// What an experiment is judged on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Metric {
    C1,
    C4,
}

/// How a candidate's target is judged.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    /// The target must beat both controls.
    Beat(Metric),
    /// A measured (not searched) value: kept unless any metric regresses.
    NoRegression,
}

const GUARD: f64 = 0.03;
/// After the cooldown, a timed run waits while the GPU averages more than this busy (percent) ...
const BUSY_GPU_PCT: f64 = 15.0;
/// ... over the last QUIET_SAMPLES samples, QUIET_SAMPLE apart (30 seconds). Light use (a browser, an editor) stays
/// below it and slows the controls and the candidate alike; heavy use (video, games, another model) waits.
const QUIET_SAMPLES: usize = 6;
const QUIET_SAMPLE: Duration = Duration::from_secs(5);
/// The check runs during the last 30 s of the cooldown; while the GPU is still busy it waits at most this much longer,
/// then measures anyway (logged and journaled as a busy run). Default cooldown 5 min: at most 6 min between runs.
const QUIET_MAX_WAIT: Duration = Duration::from_secs(60);
const TTFT_GUARD: f64 = 0.10;
const KL_MIN_LIMIT: f64 = 1e-3;

struct Tune {
    disable_publish: bool,
    weights: PathBuf,
    model_id: String,
    engine: &'static str,
    here: aqd_hardware::MachineFingerprint,
    weights_sha: Option<String>,
    dir: PathBuf,
    journal: PathBuf,
    cooldown: Duration,
    /// The starting profile (machine, ceiling, flags), written back with the winning settings.
    start: ProfileFile,
    best: toml::Table,
    /// Decisions replayed from the journal: candidate id -> kept.
    decided: HashMap<String, bool>,
    baseline_greedy: String,
    /// The last control of the current best, if it is still the run before the next candidate.
    control: Option<Measured>,
    /// KL noise floor of the baseline (mean KL, top-1 agreement), once the reference exists.
    kl_floor: Option<(f64, f64)>,
    runs: u32,
    /// Runs measured while the GPU was still busy after QUIET_MAX_WAIT.
    busy_runs: u32,
    /// Experiments whose two controls differed by more than GUARD on the target metric (noisy: not evidence).
    noisy: Vec<String>,
}

/// Run the tune; on Ctrl+C or SIGTERM stop the measuring server and keep the journal for a resume.
pub async fn run(args: TuneArgs) -> Result<()> {
    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    // The tune future (and with it any running server or KL child) is dropped when select! returns.
    let done = tokio::select! {
        r = tune(args) => Some(r),
        _ = tokio::signal::ctrl_c() => None,
        _ = term.recv() => None,
    };
    match done {
        Some(r) => r,
        None => {
            log("interrupted: server stopped, journal kept; run the same command again to resume");
            std::process::exit(130);
        }
    }
}

async fn tune(args: TuneArgs) -> Result<()> {
    let weights = PathBuf::from(&args.model);
    let manifest_path =
        aqd_model_package::sibling_manifest_path(&weights).context("no package for --model")?;
    let manifest = aqd_model_package::ModelPackageManifest::from_file(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let engine = if manifest.is_mlx() { "mlx" } else { "gguf" };
    let model_id = manifest.model_id.clone();
    let root = manifest_path
        .parent()
        .context("package root")?
        .to_path_buf();
    let path = aqd_profile::profile_path(&model_id, engine);
    let here = aqd_hardware::machine_fingerprint();
    let weights_sha = aqd_profile::manifest_weights_sha256(&weights, None);
    log(format!(
        "package {model_id} ({engine}); profile {}",
        path.display()
    ));

    if !args.allow_battery && !on_ac_power() {
        bail!("not on AC power; measurements on battery run 8-10% slow (pass --allow-battery to override)");
    }
    let busy = other_gpu_engines();
    if !busy.is_empty() && !args.force {
        bail!("other inference engines are running (measurements would be contended):\n  {}\npass --force to measure anyway", busy.join("\n  "));
    }

    // The starting profile: the current one if it applies here; else the settings of one verify rejected (e.g. a
    // pulled winner that missed its targets: climb from it); else engine defaults. Any [ceiling] is kept.
    let (status, _) = aqd_profile::load(&path, &model_id, engine, weights_sha.as_deref(), &here);
    let mut start = match &status {
        Status::Applied(_) => {
            let mut p = ProfileFile::parse(&std::fs::read_to_string(&path)?)?;
            for note in p.strip_invalid() {
                log(format!("dropped invalid setting {note}"));
            }
            p
        }
        _ => {
            let mut p = new_profile(&model_id, engine, weights_sha.as_deref(), &here);
            if let Ok(old) = std::fs::read_to_string(&path)
                .map_err(anyhow::Error::from)
                .and_then(|t| ProfileFile::parse(&t))
            {
                p.ceiling = old.ceiling;
            }
            let rejected = PathBuf::from(format!("{}.rejected", path.display()));
            if let Ok(mut old) = std::fs::read_to_string(&rejected)
                .map_err(anyhow::Error::from)
                .and_then(|t| ProfileFile::parse(&t))
            {
                for note in old.strip_invalid() {
                    log(format!("dropped invalid setting {note}"));
                }
                if old.package == model_id && old.engine == engine && old.resolve().is_ok() {
                    log(format!("starting from the settings in {}", rejected.display()));
                    p.settings = old.settings;
                    if p.ceiling.is_empty() {
                        p.ceiling = old.ceiling;
                    }
                }
            }
            p
        }
    };
    if engine == "mlx" && !start.settings.contains_key("prefix_cache_gb") {
        let gb = prefix_cache_gb(here.memory_bytes, dir_bytes(&root));
        log(format!("prefix cache set from memory: {gb} GB"));
        start
            .settings
            .insert("prefix_cache_gb".into(), toml::Value::Float(gb));
    }

    // Model family for defaults: MLX config.json's model_type, GGUF general.architecture.
    let model_type = if engine == "mlx" {
        model_type(&root)
    } else {
        aqd_runtime_llama::architecture_from_gguf(&weights).unwrap_or_default()
    };
    let kernel_climbs = if args.kernels == Kernels::Off {
        Vec::new()
    } else {
        kernel_plan(engine, &weights, manifest.mtp_n_max().is_some(), &model_type, &start.settings)?
    };
    if args.kernels == Kernels::Only && kernel_climbs.is_empty() {
        bail!("no kernel constants apply to this package (see aqd_profile::KERNEL_CONSTANTS): nothing to tune");
    }

    let dir = path.with_extension("tune");
    let journal = dir.join("journal.jsonl");
    if args.restart && dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;

    let mut t = Tune {
        disable_publish: args.disable_publish,
        weights,
        model_id,
        engine,
        here,
        weights_sha,
        dir,
        journal,
        cooldown: Duration::from_secs(args.cooldown_s),
        best: start.settings.clone(),
        start,
        decided: HashMap::new(),
        baseline_greedy: String::new(),
        control: None,
        kl_floor: None,
        runs: 0,
        busy_runs: 0,
        noisy: Vec::new(),
    };
    t.resume_or_baseline().await?;

    // ---- levers, in the skill's order ----
    let ceiling = t.start.ceiling.clone();
    if args.kernels == Kernels::Only {
        log("kernel constants only (--kernels-only)");
    } else if engine == "gguf" {
        if let Some(n) = manifest.mtp_n_max() {
            log("lever: speculative decoding (MTP draft depth)");
            t.climb(
                "mtp_n_max",
                n as i64,
                &[1, 2, 3, 4, 5, 6, 7],
                Rule::Beat(Metric::C1),
            )
            .await?;
            log("lever: concurrency (verify rows per batched round)");
            t.climb(
                "llama_batch_rows",
                default_of("llama_batch_rows", aqd_profile::Engine::Gguf, &model_type),
                &[2, 4, 6, 8, 12, 16, 24, 32],
                Rule::Beat(Metric::C4),
            )
            .await?;
        } else {
            log("no MTP in this package: no speculative settings to tune");
        }
        // The batched context's attention kernel: judged on single requests (where it costs MLA models), with
        // the usual guards keeping 4-concurrent throughput (where it helps most models) from regressing.
        log("lever: concurrency (batched attention over K/V rows)");
        let on = t
            .best
            .get("llama_kv_rows")
            .and_then(|v| v.as_bool())
            .unwrap_or(default_of("llama_kv_rows", aqd_profile::Engine::Gguf, &model_type) == 1);
        t.try_change(vec![("llama_kv_rows", toml::Value::Boolean(!on))], Rule::Beat(Metric::C1))
            .await?;
    } else {
        let facts = crate::profile_ceiling::mlx_facts(&root)?;
        if facts.mtp_bytes > 0.0 {
            log("lever: speculative decoding (MTP)");
            // Adaptive depth picks 0..mtp_max_depth drafts per round from a cost curve. Dense heads adapt by
            // default; MoE heads run a fixed depth unless mtp_adapt = "all", tested here with the measured curve.
            let curve = cost_curve(&ceiling);
            if curve.is_none() {
                log("  no [ceiling] forward costs: run `aqd profile ceiling` to set the measured cost curve");
            }
            let curve = curve.map(|c| vec![("mtp_costs", c.0), ("mtp_draft_cost", c.1)]);
            let adaptive = if facts.n_experts > 0 {
                let mut change = vec![("mtp_adapt", toml::Value::String("all".into()))];
                change.extend(curve.into_iter().flatten());
                t.try_change(change, Rule::Beat(Metric::C1)).await?
            } else {
                if let Some(c) = curve {
                    t.try_change(c, Rule::NoRegression).await?;
                }
                true
            };
            if !adaptive {
                t.climb(
                    "mtp_depth",
                    default_of("mtp_depth", aqd_profile::Engine::Mlx, &model_type),
                    &[1, 2, 3, 4, 5, 6, 7],
                    Rule::Beat(Metric::C1),
                )
                .await?;
            } else {
                t.climb(
                    "mtp_max_depth",
                    default_of("mtp_max_depth", aqd_profile::Engine::Mlx, &model_type),
                    &[1, 2, 3, 4, 5, 6, 7],
                    Rule::Beat(Metric::C1),
                )
                .await?;
            }
            let vocab = default_of("mtp_draft_vocab", aqd_profile::Engine::Mlx, &model_type);
            // 0 = the full vocabulary, the largest step.
            t.climb(
                "mtp_draft_vocab",
                vocab,
                &[8192, 16384, 32768, 65536, 131072, 0],
                Rule::Beat(Metric::C1),
            )
            .await?;
        }
        log("lever: kernel variants");
        let inkling = model_type.starts_with("inkling");
        for &key in aqd_profile::KERNEL_SWITCHES {
            if key.starts_with("inkling_") && !inkling {
                continue;
            }
            let on = t
                .best
                .get(key)
                .and_then(|v| v.as_bool())
                .unwrap_or(kernel_default(key));
            t.try_change(
                vec![(key, toml::Value::Boolean(!on))],
                Rule::Beat(Metric::C1),
            )
            .await?;
        }
        if inkling {
            t.climb(
                "inkling_stack_rows",
                default_of("inkling_stack_rows", aqd_profile::Engine::Mlx, &model_type),
                &[2, 4, 8, 12, 16],
                Rule::Beat(Metric::C1),
            )
            .await?;
        }
    }

    if !kernel_climbs.is_empty() {
        log("lever: kernel constants");
        let kernel_engine = if engine == "gguf" { aqd_profile::Engine::Gguf } else { aqd_profile::Engine::Mlx };
        for (key, ladder, rule) in kernel_climbs {
            t.climb(key, default_of(key, kernel_engine, &model_type), ladder, rule).await?;
        }
    }

    t.finish().await
}

/// The kernel constants worth searching for this package, in order.
/// - GGUF: simdgroups of the multi-row matmul (MTP verify and batched rounds of 2-8 rows), the K-quant multi-row
///   cut-off (only 2-3 row MTP verifies use it), and simdgroups of the one-row matmul for each K-quant or IQ4 type
///   that holds at least KERNEL_MIN_SHARE of the matmul weights.
/// - MLX: simdgroups of Inkling's fast MoE kernels, when they are on.
fn kernel_plan(
    engine: &str,
    weights: &Path,
    has_mtp: bool,
    model_type: &str,
    settings: &toml::Table,
) -> Result<Vec<KernelClimb>> {
    const SIMDGROUPS: &[i64] = &[1, 2, 4, 8];
    let mut plan: Vec<KernelClimb> = Vec::new();
    if engine == "gguf" {
        let shares = gguf_type_shares(weights)?;
        let share = |t: u32| shares.get(&t).copied().unwrap_or(0.0);
        // ggml types: Q2_K 10, Q3_K 11, Q4_K 12, Q5_K 13, Q6_K 14, IQ4_NL 20, IQ4_XS 23.
        let k_quants: f64 = (10..=14).map(share).sum();
        plan.push(("metal_mv_ext_nsg", SIMDGROUPS, Rule::Beat(if has_mtp { Metric::C1 } else { Metric::C4 })));
        if has_mtp && k_quants >= KERNEL_MIN_SHARE {
            plan.push(("metal_mv_ext_kq_min", &[2, 3, 4], Rule::Beat(Metric::C1)));
        }
        for (key, t) in [
            ("metal_mv_nsg_q4_k", 12),
            ("metal_mv_nsg_q5_k", 13),
            ("metal_mv_nsg_q6_k", 14),
            ("metal_mv_nsg_iq4_nl", 20),
            ("metal_mv_nsg_iq4_xs", 23),
        ] {
            if share(t) >= KERNEL_MIN_SHARE {
                plan.push((key, SIMDGROUPS, Rule::Beat(Metric::C1)));
            }
        }
    } else {
        let fast_moe = settings
            .get("inkling_fast_moe")
            .and_then(|v| v.as_bool())
            .unwrap_or(kernel_default("inkling_fast_moe"));
        if model_type.starts_with("inkling") && fast_moe {
            plan.push(("inkling_moe_sgs", SIMDGROUPS, Rule::Beat(Metric::C1)));
        }
    }
    Ok(plan)
}

/// Share of a GGUF's matmul weight bytes (tensors of 2+ dimensions named *.weight) by ggml type.
fn gguf_type_shares(weights: &Path) -> Result<HashMap<u32, f64>> {
    let file = aqd_gguf_shard::GgufFile::open(weights)?;
    let mut bytes: HashMap<u32, f64> = HashMap::new();
    for t in &file.tensors {
        if t.name.ends_with(".weight") && t.dimensions.len() >= 2 {
            *bytes.entry(t.tensor_type).or_default() += t.data_size as f64;
        }
    }
    let total: f64 = bytes.values().sum();
    Ok(bytes.into_iter().map(|(t, b)| (t, if total > 0.0 { b / total } else { 0.0 })).collect())
}

impl Tune {
    fn append(&self, entry: Value) -> Result<()> {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.journal)?;
        writeln!(f, "{entry}")?;
        Ok(())
    }

    /// Replay the journal (baseline, KL floor, decisions), or measure the baseline.
    async fn resume_or_baseline(&mut self) -> Result<()> {
        let text = std::fs::read_to_string(&self.journal).unwrap_or_default();
        let mut start_ok = false;
        for line in text.lines() {
            let Ok(e) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            match e["type"].as_str() {
                Some("start") => {
                    start_ok = serde_json::to_value(&self.best)? == e["settings"]
                        && e["aqd_build"] == aqd_profile::AQD_BUILD;
                    if !start_ok {
                        break;
                    }
                    self.baseline_greedy = e["greedy_sha256"].as_str().unwrap_or_default().into();
                }
                Some("kl_floor") => {
                    self.kl_floor = Some((
                        e["kl"].as_f64().unwrap_or(0.0),
                        e["top1"].as_f64().unwrap_or(1.0),
                    ))
                }
                Some("decision") => {
                    let id = e["id"].as_str().unwrap_or_default().to_string();
                    if e["noisy"].as_bool() == Some(true) {
                        self.noisy.push(id.clone());
                    }
                    self.decided.insert(id, e["kept"].as_bool() == Some(true));
                }
                _ => {}
            }
        }
        if start_ok {
            log(format!(
                "resuming: {} decisions in {}",
                self.decided.len(),
                self.journal.display()
            ));
            return Ok(());
        }
        if !text.is_empty() {
            let old = self.journal.with_extension(format!(
                "{}.jsonl",
                chrono::Local::now().format("%Y%m%d-%H%M%S")
            ));
            std::fs::rename(&self.journal, &old)?;
            log(format!(
                "journal was for other starting settings or another build; moved to {}",
                old.display()
            ));
            let _ = std::fs::remove_file(self.dir.join("kl-ref.npz"));
        }
        log("baseline");
        let m = self.measure(&self.best.clone(), "baseline").await?;
        self.baseline_greedy = m.greedy_sha256.clone();
        self.append(
            json!({"type": "start", "settings": self.best, "aqd_build": aqd_profile::AQD_BUILD,
            "greedy_sha256": m.greedy_sha256, "measured": measured_json(&m)}),
        )?;
        self.control = Some(m);
        Ok(())
    }

    /// Write `settings` as a profile under a scratch AQD_HOME and return that home.
    fn home_for(&self, settings: &toml::Table, name: &str) -> Result<PathBuf> {
        let home = self.dir.join("homes").join(name);
        let mut p = self.start.clone();
        p.settings = settings.clone();
        p.machine = self.here.clone();
        if let Some(w) = &self.weights_sha {
            p.weights_sha256 = w.clone();
        }
        let file = aqd_profile::profile_path(&self.model_id, self.engine);
        let name = file.file_name().context("profile file name")?;
        p.write(&home.join("profiles").join(name))?;
        Ok(home)
    }

    /// Cool down, then measure `settings` (everything verify measures).
    async fn measure(&mut self, settings: &toml::Table, role: &str) -> Result<Measured> {
        // The GPU check samples the last 30 s of the cooldown.
        let check = QUIET_SAMPLE * QUIET_SAMPLES as u32;
        if !self.cooldown.is_zero() {
            log(format!("  cooling down {} s", self.cooldown.as_secs()));
            tokio::time::sleep(self.cooldown.saturating_sub(check)).await;
        }
        let quiet = wait_for_quiet_gpu().await;
        if !quiet {
            self.busy_runs += 1;
            log(format!(
                "  GPU still above {BUSY_GPU_PCT:.0}% busy {} s after the cooldown (other apps?): measuring anyway",
                QUIET_MAX_WAIT.as_secs()
            ));
        }
        self.runs += 1;
        let home = self.home_for(settings, role)?;
        let log_path = self.dir.join("logs").join(format!(
            "{}-{role}.log",
            chrono::Local::now().format("%Y%m%d-%H%M%S")
        ));
        let m = measure_in(&self.weights, Some(&home), &log_path, true, Scope::Full).await?;
        log(format!(
            "  {role:<10} c1 {:.2} | c4 {:.2} | prefill {:.0} | ttft {:.0} ms | greedy {}",
            m.c1_tok_s,
            m.c4_tok_s,
            m.prefill_tok_s,
            m.ttft_ms,
            &m.greedy_sha256[..12.min(m.greedy_sha256.len())]
        ));
        self.append(json!({"type": "run", "role": role, "settings": settings, "gpu_quiet": quiet, "measured": measured_json(&m)}))?;
        Ok(m)
    }

    fn value_of(&self, key: &str, default: i64) -> i64 {
        self.best
            .get(key)
            .and_then(|v| v.as_integer())
            .unwrap_or(default)
    }

    /// Step `key` along `ladder` from its current value: up while each step is kept, else down.
    async fn climb(
        &mut self,
        key: &'static str,
        default: i64,
        ladder: &[i64],
        rule: Rule,
    ) -> Result<()> {
        let cur = self.value_of(key, default);
        let Some(i) = ladder.iter().position(|&v| v == cur) else {
            log(format!(
                "  {key}: current value {cur} is not on the ladder; skipped"
            ));
            return Ok(());
        };
        for dir in [1_i64, -1] {
            let mut j = i as i64;
            let mut moved = false;
            loop {
                j += dir;
                let Some(&v) = usize::try_from(j).ok().and_then(|j| ladder.get(j)) else {
                    break;
                };
                if !self
                    .try_change(vec![(key, toml::Value::Integer(v))], rule)
                    .await?
                {
                    break;
                }
                moved = true;
            }
            if moved {
                break; // kept steps upward: don't also go down
            }
        }
        Ok(())
    }

    /// One experiment: control, candidate, control. Returns whether the change was kept.
    async fn try_change(
        &mut self,
        changes: Vec<(&'static str, toml::Value)>,
        rule: Rule,
    ) -> Result<bool> {
        let id = changes
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(";");
        let mut cand = self.best.clone();
        for (k, v) in &changes {
            cand.insert((*k).into(), v.clone());
        }
        if let Some(&kept) = self.decided.get(&id) {
            if kept {
                self.best = cand;
            }
            return Ok(kept);
        }
        if cand == self.best {
            return Ok(false);
        }
        log(format!("experiment {id}"));
        let before = match self.control.take() {
            Some(c) => c,
            None => self.measure(&self.best.clone(), "control").await?,
        };
        let x = self.measure(&cand, "candidate").await?;
        let mut repeat = None;
        let mut noisy = false;

        // Output gate first: a candidate that changes the output is rejected whatever its speed.
        let output = changes
            .iter()
            .filter_map(|(k, _)| aqd_profile::schema::by_key(k).map(|s| s.output))
            .fold(Output::Exact, |a, b| {
                if b == Output::Rounding || a == Output::Rounding {
                    Output::Rounding
                } else {
                    a
                }
            });
        // The KL check runs MLX only: a rounding-class GGUF change must keep the greedy output (stricter).
        let gate = if output == Output::Rounding && self.engine == "mlx" {
            self.kl_gate(&cand).await?
        } else if x.greedy_sha256 != self.baseline_greedy {
            Some("greedy output differs from the baseline".to_string())
        } else {
            None
        };
        let (kept, reason, after) = match gate {
            Some(why) => {
                self.control = Some(before.clone());
                (false, why, None)
            }
            None => {
                let after = self.measure(&self.best.clone(), "control").await?;
                let (mut kept, mut reason) = judge(&before, &x, &after, rule);
                if let Some(note) = noisy_controls(&before, &after, rule) {
                    reason = format!("{reason} ({note})");
                    noisy = true;
                }
                if kept {
                    // The skill: repeat any win. The repeat must also beat both controls; it then serves as the
                    // control of the new best before the next experiment.
                    let again = self.measure(&cand, "repeat").await?;
                    let (ok, why) = judge(&before, &again, &after, rule);
                    if ok {
                        reason = format!("{reason}; repeat agrees");
                        repeat = Some(again);
                    } else {
                        kept = false;
                        reason = format!("first run won but the repeat did not: {why}");
                    }
                }
                (kept, reason, Some(after))
            }
        };
        log(format!(
            "  {} {id}: {reason}",
            if kept { "KEPT" } else { "rejected" }
        ));
        if noisy {
            self.noisy.push(id.clone());
        }
        self.append(json!({"type": "decision", "id": id, "kept": kept, "noisy": noisy, "reason": reason, "rule": format!("{:?}", rule_name(rule)),
            "before": measured_json(&before), "candidate": measured_json(&x), "after": after.as_ref().map(measured_json),
            "repeat": repeat.as_ref().map(measured_json)}))?;
        self.decided.insert(id, kept);
        if kept {
            self.best = cand;
            self.control = repeat;
        } else if let Some(a) = after {
            self.control = Some(a);
        }
        Ok(kept)
    }

    /// KL of `cand` against the baseline (writing the baseline reference first). `None` = passes.
    async fn kl_gate(&mut self, cand: &toml::Table) -> Result<Option<String>> {
        let reference = self.dir.join("kl-ref.npz");
        if self.kl_floor.is_none() || !reference.exists() {
            let home = self.home_for(&self.start.settings.clone(), "kl-reference")?;
            let v = self.kl_child(&home, &reference, true).await?;
            let floor = (
                v["floor_kl"].as_f64().unwrap_or(0.0),
                v["floor_top1"].as_f64().unwrap_or(1.0),
            );
            log(format!(
                "  KL reference written; noise floor {:.2e}, top-1 {:.1}%",
                floor.0,
                floor.1 * 100.0
            ));
            self.append(json!({"type": "kl_floor", "kl": floor.0, "top1": floor.1}))?;
            self.kl_floor = Some(floor);
        }
        let (floor, floor_top1) = self.kl_floor.unwrap_or((0.0, 1.0));
        let home = self.home_for(cand, "kl-candidate")?;
        let v = self.kl_child(&home, &reference, false).await?;
        let kl = v["kl1"]
            .as_f64()
            .unwrap_or(f64::MAX)
            .max(v["kl4"].as_f64().unwrap_or(f64::MAX));
        let top1 = v["top1_1"]
            .as_f64()
            .unwrap_or(0.0)
            .min(v["top1_4"].as_f64().unwrap_or(0.0));
        let limit = (2.0 * floor).max(KL_MIN_LIMIT);
        log(format!(
            "  KL {kl:.2e} (limit {limit:.2e}), top-1 {:.1}% (floor {:.1}%)",
            top1 * 100.0,
            floor_top1 * 100.0
        ));
        Ok(if kl > limit {
            Some(format!("KL {kl:.2e} above {limit:.2e}"))
        } else if top1 < floor_top1 - 0.02 {
            Some(format!(
                "top-1 agreement {:.1}% below the floor's {:.1}%",
                top1 * 100.0,
                floor_top1 * 100.0
            ))
        } else {
            None
        })
    }

    /// Run `aqd profile kl` in a child with `home` as AQD_HOME, so the profile applies exactly as a worker's would.
    async fn kl_child(&self, home: &Path, reference: &Path, write_ref: bool) -> Result<Value> {
        let exe = std::env::current_exe().context("locate aqd binary")?;
        let mut cmd = tokio::process::Command::new(exe);
        cmd.kill_on_drop(true);
        cmd.args(["profile", "kl", "--model"])
            .arg(&self.weights)
            .arg("--reference")
            .arg(reference);
        if write_ref {
            cmd.arg("--write-reference");
        }
        cmd.env("AQD_HOME", home)
            .stdin(Stdio::null())
            .stderr(Stdio::inherit());
        for s in aqd_profile::SETTINGS {
            if let Some(env) = s.env {
                cmd.env_remove(env);
            }
        }
        let out = cmd.output().await.context("run aqd profile kl")?;
        if !out.status.success() {
            bail!("aqd profile kl failed ({})", out.status);
        }
        let line = String::from_utf8_lossy(&out.stdout)
            .lines()
            .last()
            .unwrap_or_default()
            .to_string();
        serde_json::from_str(&line).with_context(|| format!("aqd profile kl output: {line}"))
    }

    /// Measure the winner like verify and write it as the profile.
    async fn finish(mut self) -> Result<()> {
        log("final measurement of profile");
        let best = self.best.clone();
        let m = self.measure(&best, "final").await?;
        let mut p = self.start.clone();
        p.settings = best.clone();
        p.source = "tune".into();
        p.verified = measured_table(&m);
        stamp(&mut p, &self.here, self.weights_sha.as_deref(), &m, "tuned");
        let path = aqd_profile::profile_path(&self.model_id, self.engine);
        p.write(&path)?;
        self.append(json!({"type": "done", "settings": best, "measured": measured_json(&m)}))?;
        crate::profile_publish::publish("tune", &p, self.disable_publish).await;
        // The KL reference (hundreds of MB) and scratch homes are only needed while tuning; the journal and logs stay.
        let _ = std::fs::remove_file(self.dir.join("kl-ref.npz"));
        let _ = std::fs::remove_dir_all(self.dir.join("homes"));
        let changed: Vec<String> = best
            .iter()
            .filter(|(k, v)| self.start.settings.get(*k) != Some(v))
            .map(|(k, v)| format!("{k} = {v}"))
            .collect();
        log(format!(
            "done after {} runs; profile written to {}\n  changed: {}\n  c1 {:.2} | c4 {:.2} | prefill {:.0} | ttft {:.0} ms",
            self.runs,
            path.display(),
            if changed.is_empty() { "nothing (the starting settings won)".into() } else { changed.join(", ") },
            m.c1_tok_s, m.c4_tok_s, m.prefill_tok_s, m.ttft_ms
        ));
        if !self.noisy.is_empty() {
            log(format!(
                "  WARNING: {} of {} experiments had controls more than {:.0}% apart (other apps on the GPU?); their \
                 results are not evidence: {}\n  re-run on a quiet machine with --restart",
                self.noisy.len(),
                self.decided.len(),
                GUARD * 100.0,
                self.noisy.join(", ")
            ));
        }
        if self.busy_runs > 0 {
            log(format!("  WARNING: {} runs were measured with the GPU still busy", self.busy_runs));
        }
        Ok(())
    }
}

/// Sample the GPU for 30 s, then wait while it averages more than BUSY_GPU_PCT busy over the last QUIET_SAMPLES
/// samples (at most QUIET_MAX_WAIT more). True when it is not busy, or when the GPU can't be read here.
async fn wait_for_quiet_gpu() -> bool {
    let start = std::time::Instant::now();
    let mut window: std::collections::VecDeque<u32> = std::collections::VecDeque::new();
    let mut announced = false;
    loop {
        let Some(busy) = gpu_busy_percent() else {
            return true;
        };
        window.push_back(busy);
        if window.len() > QUIET_SAMPLES {
            window.pop_front();
        }
        if window.len() == QUIET_SAMPLES {
            let avg = window.iter().sum::<u32>() as f64 / QUIET_SAMPLES as f64;
            if avg <= BUSY_GPU_PCT {
                return true;
            }
            if !announced {
                log(format!("  waiting for the GPU to settle ({avg:.0}% busy on average over 30 s)"));
                announced = true;
            }
            if start.elapsed() >= QUIET_SAMPLE * QUIET_SAMPLES as u32 + QUIET_MAX_WAIT {
                return false;
            }
        }
        tokio::time::sleep(QUIET_SAMPLE).await;
    }
}

/// A note when the two controls of an experiment differ by more than GUARD on its target metric (c1 for a
/// no-regression change): something outside aqd changed between them, so the decision is not evidence.
fn noisy_controls(before: &Measured, after: &Measured, rule: Rule) -> Option<String> {
    let target = match rule {
        Rule::Beat(t) => t,
        Rule::NoRegression => Metric::C1,
    };
    let (b, a) = (metric(before, target), metric(after, target));
    let spread = (b - a).abs() / b.max(a);
    (spread > GUARD).then(|| {
        format!("noisy: controls {target:?} {b:.2} / {a:.2}, {:.0}% apart", spread * 100.0)
    })
}

/// `aqd profile kl`: load the package's MLX model with the profile under AQD_HOME applied (as a worker would) and
/// score it against the reference.
pub fn kl_score(model: &str, reference: &str, write_reference: bool) -> Result<Value> {
    let weights = Path::new(model);
    let manifest_path =
        aqd_model_package::sibling_manifest_path(weights).context("no package for --model")?;
    let manifest = aqd_model_package::ModelPackageManifest::from_file(&manifest_path)?;
    if !manifest.is_mlx() {
        bail!("the KL check is for MLX packages");
    }
    let sha = aqd_profile::manifest_weights_sha256(weights, None);
    let family = aqd_profile::model_type(weights);
    match aqd_profile::init(&manifest.model_id, "mlx", sha.as_deref(), family.as_deref()) {
        Status::Applied(_) => {}
        other => bail!("profile not applied: {other:?}"),
    }
    let rt = aqd_runtime_mlx::MlxRuntime::load(aqd_runtime_mlx::MlxRuntimeConfig {
        model_path: weights.to_path_buf(),
        model_id: Some(manifest.model_id.clone()),
        layer_start: 0,
        layer_end: u32::MAX,
        draft_model_path: None,
        kv_bits: Some(8), // the production default KV cache (q8_0)
    })?;
    rt.kl_score(reference, write_reference)
}

fn rule_name(rule: Rule) -> String {
    match rule {
        Rule::Beat(m) => format!("beat controls on {m:?}"),
        Rule::NoRegression => "no regression".into(),
    }
}

fn metric(m: &Measured, which: Metric) -> f64 {
    match which {
        Metric::C1 => m.c1_tok_s,
        Metric::C4 => m.c4_tok_s,
    }
}

/// Keep or reject a candidate run between two controls.
fn judge(before: &Measured, x: &Measured, after: &Measured, rule: Rule) -> (bool, String) {
    let throughput = [("c1", Metric::C1), ("c4", Metric::C4)];
    if let Rule::Beat(target) = rule {
        let (b, a, v) = (
            metric(before, target),
            metric(after, target),
            metric(x, target),
        );
        if v <= b.max(a) {
            return (
                false,
                format!("{target:?} {v:.2} does not beat the controls ({b:.2}, {a:.2})"),
            );
        }
    }
    for (name, m) in throughput {
        let floor = metric(before, m).min(metric(after, m)) * (1.0 - GUARD);
        if metric(x, m) < floor {
            return (
                false,
                format!("{name} {:.2} regresses below {floor:.2}", metric(x, m)),
            );
        }
    }
    let pf = before.prefill_tok_s.min(after.prefill_tok_s) * (1.0 - GUARD);
    if x.prefill_tok_s < pf {
        return (
            false,
            format!("prefill {:.0} regresses below {pf:.0}", x.prefill_tok_s),
        );
    }
    let tt = before.ttft_ms.max(after.ttft_ms) * (1.0 + TTFT_GUARD);
    if x.ttft_ms > tt {
        return (
            false,
            format!("ttft {:.0} ms regresses above {tt:.0} ms", x.ttft_ms),
        );
    }
    match rule {
        Rule::Beat(t) => (
            true,
            format!(
                "{t:?} {:.2} beats the controls ({:.2}, {:.2}); no regressions",
                metric(x, t),
                metric(before, t),
                metric(after, t)
            ),
        ),
        Rule::NoRegression => (true, "measured value; no regressions".into()),
    }
}

fn measured_json(m: &Measured) -> Value {
    serde_json::to_value(measured_table(m)).unwrap_or(Value::Null)
}

/// The MLX MTP cost curve from `[ceiling]`: verify cost by rows relative to one row, and draft cost per step.
fn cost_curve(ceiling: &toml::Table) -> Option<(toml::Value, toml::Value)> {
    let fwd = ceiling.get("fwd_ms")?.as_table()?;
    let ms = |r: usize| fwd.get(&format!("1x{r}")).and_then(|v| v.as_float());
    let one = ms(1)?;
    let costs: Vec<toml::Value> = (1..=8)
        .map_while(ms)
        .map(|v| toml::Value::Float(round3(v / one)))
        .collect();
    let draft = ceiling.get("draft_ms_per_step")?.as_float()?;
    (costs.len() >= 2).then(|| {
        (
            toml::Value::Array(costs),
            toml::Value::Float(round3((draft / one).min(10.0))),
        )
    })
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Prefix cache budget: a quarter of the memory the weights leave free, at most the engine default of 12 GB.
pub(crate) fn prefix_cache_gb(memory_bytes: u64, weights_bytes: u64) -> f64 {
    let free = memory_bytes.saturating_sub(weights_bytes) as f64 / (1u64 << 30) as f64;
    ((free / 4.0).min(12.0) * 10.0).floor() / 10.0
}

pub(crate) fn dir_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|it| {
            it.filter_map(|e| e.ok()?.metadata().ok())
                .filter(|m| m.is_file())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

fn model_type(root: &Path) -> String {
    aqd_profile::model_type(root).unwrap_or_default()
}

/// A setting's default for this model (defaults.toml): where a climb starts when the profile leaves it out.
fn default_of(key: &str, engine: aqd_profile::Engine, model_type: &str) -> i64 {
    aqd_profile::defaults::rendered(key, engine, Some(model_type).filter(|t| !t.is_empty()))
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("{key} has an integer default (defaults.toml)"))
}

/// A kernel switch's default (defaults.toml).
fn kernel_default(key: &str) -> bool {
    aqd_profile::defaults::rendered(key, aqd_profile::Engine::Mlx, None).as_deref() == Some("1")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(c1: f64, c4: f64, prefill: f64, ttft: f64) -> Measured {
        Measured {
            c1_tok_s: c1,
            c4_tok_s: c4,
            prefill_tok_s: prefill,
            ttft_ms: ttft,
            ..Default::default()
        }
    }

    #[test]
    fn controls_more_than_the_guard_apart_are_noisy() {
        let rule = Rule::Beat(Metric::C1);
        assert!(noisy_controls(&m(24.1, 50.0, 330.0, 200.0), &m(19.7, 50.0, 330.0, 200.0), rule).is_some());
        assert!(noisy_controls(&m(23.0, 50.0, 330.0, 200.0), &m(22.6, 50.0, 330.0, 200.0), rule).is_none());
        // judged on the target metric: a c4 swing doesn't flag a c1 experiment
        assert!(noisy_controls(&m(23.0, 50.0, 330.0, 200.0), &m(23.0, 40.0, 330.0, 200.0), rule).is_none());
        assert!(noisy_controls(&m(23.0, 50.0, 330.0, 200.0), &m(23.0, 40.0, 330.0, 200.0), Rule::Beat(Metric::C4)).is_some());
    }

    #[test]
    fn a_change_must_beat_both_controls() {
        let (b, a) = (
            m(100.0, 200.0, 1000.0, 100.0),
            m(104.0, 200.0, 1000.0, 100.0),
        );
        assert!(
            judge(
                &b,
                &m(105.0, 200.0, 1000.0, 100.0),
                &a,
                Rule::Beat(Metric::C1)
            )
            .0
        );
        assert!(
            !judge(
                &b,
                &m(103.0, 200.0, 1000.0, 100.0),
                &a,
                Rule::Beat(Metric::C1)
            )
            .0
        );
    }

    #[test]
    fn guards_reject_regressions_elsewhere() {
        let (b, a) = (
            m(100.0, 200.0, 1000.0, 100.0),
            m(100.0, 200.0, 1000.0, 100.0),
        );
        assert!(
            !judge(
                &b,
                &m(110.0, 190.0, 1000.0, 100.0),
                &a,
                Rule::Beat(Metric::C1)
            )
            .0
        ); // c4 -5%
        assert!(
            judge(
                &b,
                &m(110.0, 195.0, 1000.0, 100.0),
                &a,
                Rule::Beat(Metric::C1)
            )
            .0
        ); // c4 -2.5%
        assert!(
            !judge(
                &b,
                &m(110.0, 200.0, 1000.0, 115.0),
                &a,
                Rule::Beat(Metric::C1)
            )
            .0
        ); // ttft +15%
        assert!(judge(&b, &m(99.0, 200.0, 1000.0, 100.0), &a, Rule::NoRegression).0);
        assert!(!judge(&b, &m(95.0, 200.0, 1000.0, 100.0), &a, Rule::NoRegression).0);
    }

    #[test]
    fn cost_curve_from_the_ceiling() {
        let t: toml::Table = toml::from_str(
            "draft_ms_per_step = 2.2\n[fwd_ms]\n\"1x1\" = 10.0\n\"1x2\" = 12.0\n\"1x3\" = 15.0\n\"4x1\" = 20.0\n",
        )
        .unwrap();
        let (costs, draft) = cost_curve(&t).unwrap();
        assert_eq!(
            costs,
            toml::Value::Array(vec![1.0.into(), 1.2.into(), 1.5.into()])
        );
        assert_eq!(draft, toml::Value::Float(0.22));
    }

    #[test]
    fn prefix_cache_from_memory() {
        let gib = 1u64 << 30;
        assert_eq!(prefix_cache_gb(64 * gib, 20 * gib), 11.0);
        assert_eq!(prefix_cache_gb(128 * gib, 20 * gib), 12.0);
        assert_eq!(prefix_cache_gb(16 * gib, 20 * gib), 0.0);
    }
}
