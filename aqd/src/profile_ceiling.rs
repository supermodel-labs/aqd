//! `aqd profile ceiling`: compute this machine's ceiling for a package (layer 1 of the inference-optimisation
//! skill's model) and store it in the profile's `[ceiling]` table.
//!
//! - **Model facts** come from the package files, no model run: bytes read per token (dense weights, routed
//!   experts, LM head, MTP head), active parameters, attention shape. Looped layers count once per pass.
//! - **Machine primitives** are measured with small GPU probes (Apple silicon, through the bundled MLX Python):
//!   streaming-read bandwidth and bf16 matmul rate.
//! - **Acceptance** is measured on this machine: the prompt panel runs through `aqd join` with the current
//!   profile, and the engine's draft counters give tokens and drafts per round.
//! - **Layer 1** (physics limit): decode = bandwidth x tokens per round / bytes per round (one token per round
//!   without speculation); prefill = 50% of peak compute / FLOPs per token.
//! - **Layer 2** (achievable with aqd's current kernels): the real model's forward is timed inside its engine
//!   for 1..8 rows (one sequence) and 1..4 rows each for four sequences. A round costs the forward for its rows
//!   plus the drafts. Draft cost per step comes from the measured run: its round time (tokens per round /
//!   measured tok/s) minus the forward for the rows it verified, over its drafts per round (so it includes the
//!   engine's sampling and host overhead). Acceptance per draft position is fitted (one constant rate) to the
//!   measured tokens per round. The best depth is the one with the most tokens per millisecond.
//!
//! The ceiling is a reference for review, recorded beside the measured numbers; gains are judged against control
//! runs (`aqd profile tune`), never against the ceiling.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use aqd_profile::{ProfileFile, Status};

use crate::profile_verify::{self as verify, log, measure_in, Scope};

pub struct CeilingArgs {
    pub model: String,
    pub cooldown_s: u64,
    pub allow_battery: bool,
    pub force: bool,
}

/// What one decode step reads, in bytes, and what prefill computes, from the package files.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ModelFacts {
    /// Weights read once per forward regardless of rows (attention, shared experts, norms, routers...).
    pub dense_bytes: f64,
    /// Routed-expert weights (a forward reads the experts its rows select).
    pub expert_bytes: f64,
    pub n_experts: u32,
    pub top_k: u32,
    pub lm_head_bytes: f64,
    /// MTP draft layer(s), read once per draft step.
    pub mtp_bytes: f64,
    /// Parameters a token passes through (dense + top_k/n_experts of the experts), for prefill FLOPs.
    pub active_params: f64,
    pub attn_layers: u32,
    pub attn_heads: u32,
    pub head_dim: u32,
}

/// The skill's decode floor: aggregate tok/s for `n` sequences at `drafts` per round and `tokens` per round.
/// A draft step reads the draft weights once for all sequences, as layer 2 assumes.
pub fn decode_floor(f: &ModelFacts, bandwidth_gbs: f64, drafts: f64, tokens: f64, n: f64) -> f64 {
    let rows = (drafts + 1.0) * n;
    let union = if f.n_experts > 0 && f.expert_bytes > 0.0 {
        1.0 - (1.0 - f64::from(f.top_k) / f64::from(f.n_experts)).powf(rows)
    } else {
        0.0
    };
    let verify = f.dense_bytes + f.lm_head_bytes + f.expert_bytes * union;
    let draft = drafts * (f.mtp_bytes + f.lm_head_bytes);
    bandwidth_gbs * 1e9 * tokens * n / (verify + draft)
}

/// The best decode floor over draft depths 0..=`max_depth` at fitted acceptance `p`, and its depth.
pub fn best_decode_floor(f: &ModelFacts, bandwidth_gbs: f64, p: f64, max_depth: usize, n: f64) -> (f64, usize) {
    (0..=max_depth)
        .map(|d| (decode_floor(f, bandwidth_gbs, d as f64, expected_tokens(p, d), n), d))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap_or((0.0, 0))
}

/// The skill's prefill floor at prompt length `len`: `mfu` of peak FLOPs over 2 x active params + attention.
pub fn prefill_floor(f: &ModelFacts, peak_tflops: f64, mfu: f64, len: f64) -> f64 {
    let linear = 2.0 * f.active_params;
    let attn = 4.0 * f64::from(f.attn_layers) * f64::from(f.attn_heads) * f64::from(f.head_dim) * (len / 2.0);
    mfu * peak_tflops * 1e12 / (linear + attn)
}

// ---------- model facts: GGUF ----------

/// A little-endian u32/u64 GGUF metadata value as u32.
fn le_uint(bytes: &[u8]) -> Option<u32> {
    match bytes.len() {
        4 => Some(u32::from_le_bytes(bytes.try_into().ok()?)),
        8 => u32::try_from(u64::from_le_bytes(bytes.try_into().ok()?)).ok(),
        _ => None,
    }
}

pub fn gguf_facts(path: &Path) -> Result<ModelFacts> {
    let file = aqd_gguf_shard::GgufFile::open(path)?;
    let gguf_u32 = |suffix: &str| {
        file.metadata.iter().find(|m| m.key.ends_with(suffix)).and_then(|m| le_uint(&m.value_bytes))
    };
    let blocks = gguf_u32(".block_count").context("GGUF block_count")?;
    let nextn = gguf_u32(".nextn_predict_layers").unwrap_or(0);
    let first_mtp_block = blocks.saturating_sub(nextn);
    let mut f = ModelFacts {
        n_experts: gguf_u32(".expert_count").unwrap_or(0),
        top_k: gguf_u32(".expert_used_count").unwrap_or(0),
        attn_heads: gguf_u32(".attention.head_count").unwrap_or(0),
        head_dim: gguf_u32(".attention.key_length").unwrap_or(0),
        ..Default::default()
    };
    let mut embed = 0.0;
    let mut expert_params = 0.0;
    let mut attn_blocks = std::collections::BTreeSet::new();
    for t in &file.tensors {
        let bytes = t.data_size as f64;
        let params = t.dimensions.iter().product::<u64>() as f64;
        let block = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|b| b.parse::<u32>().ok());
        if block.is_some_and(|b| b >= first_mtp_block && nextn > 0) {
            f.mtp_bytes += bytes;
        } else if t.name == "token_embd.weight" {
            embed = bytes;
        } else if t.name == "output.weight" {
            f.lm_head_bytes = bytes;
        } else if t.name.contains("_exps.") {
            f.expert_bytes += bytes;
            expert_params += params;
        } else {
            f.dense_bytes += bytes;
            if t.name.ends_with(".weight") && t.dimensions.len() >= 2 {
                f.active_params += params;
            }
            if t.name.contains(".attn_q.") {
                attn_blocks.extend(block);
            }
        }
    }
    if f.lm_head_bytes == 0.0 {
        f.lm_head_bytes = embed; // tied embeddings
    }
    if f.n_experts > 0 {
        f.active_params += expert_params * f64::from(f.top_k) / f64::from(f.n_experts);
    }
    f.attn_layers = attn_blocks.len() as u32;
    Ok(f)
}

// ---------- model facts: MLX ----------

fn safetensors_header(path: &Path) -> Result<serde_json::Map<String, serde_json::Value>> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let mut buf = vec![0u8; u64::from_le_bytes(len) as usize];
    file.read_exact(&mut buf)?;
    let serde_json::Value::Object(map) = serde_json::from_slice(&buf)? else { bail!("bad header {}", path.display()) };
    Ok(map)
}

fn layer_index(name: &str) -> Option<u32> {
    let at = name.find(".layers.")?;
    name[at + 8..].split('.').next()?.parse().ok()
}

/// Bytes per element of an unpacked safetensors dtype.
fn dtype_bytes(dtype: &str) -> f64 {
    match dtype {
        "F32" | "I32" | "U32" => 4.0,
        "F16" | "BF16" | "I16" => 2.0,
        "F8_E4M3" | "F8_E5M2" | "U8" | "I8" => 1.0,
        _ => 2.0,
    }
}

pub fn mlx_facts(root: &Path) -> Result<ModelFacts> {
    let config: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(root.join("config.json"))?)?;
    let text = config.get("text_config").unwrap_or(&config);
    let get = |k: &str| text.get(k).or_else(|| config.get(k)).and_then(|v| v.as_u64()).map(|v| v as u32);
    let quant = config.get("quantization").cloned().unwrap_or_default();
    let default_bits = quant.get("bits").and_then(|v| v.as_u64()).unwrap_or(4) as f64;
    let hidden = get("hidden_size").unwrap_or(0);
    let heads = get("num_attention_heads").unwrap_or(0);
    let mut f = ModelFacts {
        n_experts: get("num_experts").or_else(|| get("n_routed_experts")).or_else(|| get("num_local_experts")).unwrap_or(0),
        top_k: get("num_experts_per_tok").unwrap_or(0),
        attn_heads: heads,
        head_dim: get("head_dim").unwrap_or(if heads > 0 { hidden / heads } else { 0 }),
        ..Default::default()
    };
    // Looped layers (e.g. Inkling's loop_config) run once per pass: their weights are read that many times.
    let loops = text.get("loop_config");
    let (core_start, core_end, passes) = match loops {
        Some(l) => (
            l.get("core_start").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            l.get("core_end").and_then(|v| v.as_u64()).unwrap_or(0) as u32,
            l.get("num_passes").and_then(|v| v.as_u64()).unwrap_or(1) as f64,
        ),
        None => (0, 0, 1.0),
    };
    let mut files: Vec<PathBuf> = std::fs::read_dir(root)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("model")))
        .collect();
    files.sort();
    if files.is_empty() {
        bail!("no model*.safetensors in {}", root.display());
    }
    let (mut embed, mut expert_params) = (0.0, 0.0);
    let mut attn_layers = std::collections::BTreeSet::new();
    for file in &files {
        for (name, v) in safetensors_header(file)? {
            if name == "__metadata__" {
                continue;
            }
            let offs = v["data_offsets"].as_array().context("data_offsets")?;
            let bytes = (offs[1].as_u64().unwrap_or(0) - offs[0].as_u64().unwrap_or(0)) as f64;
            let layer = layer_index(&name);
            let repeat = if layer.is_some_and(|l| l >= core_start && l < core_end) { passes } else { 1.0 };
            let dtype = v["dtype"].as_str().unwrap_or("BF16");
            let is_weight = name.ends_with(".weight");
            let params = if is_weight && dtype == "U32" {
                let base = name.trim_end_matches(".weight");
                let bits = quant.get(base).and_then(|q| q.get("bits")).and_then(|b| b.as_u64()).map(|b| b as f64).unwrap_or(default_bits);
                bytes * 8.0 / bits
            } else if is_weight {
                bytes / dtype_bytes(dtype)
            } else {
                0.0
            };
            if name.contains("embed_tokens") {
                embed += bytes;
            } else if name.contains("lm_head") {
                f.lm_head_bytes += bytes;
            } else if name.contains("switch_mlp") || name.contains(".experts.") {
                f.expert_bytes += bytes * repeat;
                expert_params += params * repeat;
            } else {
                f.dense_bytes += bytes * repeat;
                if is_weight && v["shape"].as_array().is_some_and(|s| s.len() >= 2) {
                    f.active_params += params * repeat;
                }
                if name.contains("self_attn.") {
                    attn_layers.extend(layer);
                }
            }
        }
    }
    if f.lm_head_bytes == 0.0 {
        f.lm_head_bytes = embed;
    }
    if f.n_experts > 0 {
        f.active_params += expert_params * f64::from(f.top_k) / f64::from(f.n_experts);
    }
    f.attn_layers = attn_layers.len() as u32;
    let mtp = root.join(aqd_model_package::MLX_MTP_HEAD_FILE);
    if let Ok(meta) = std::fs::metadata(&mtp) {
        f.mtp_bytes = meta.len() as f64;
    }
    Ok(f)
}

// ---------- machine primitives ----------

const PROBE_PY: &str = r#"
import json, time
import mlx.core as mx
def best(fn, n):
    fn()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)
a = mx.ones((512 * 1024 * 1024,), dtype=mx.float32)  # 2 GiB, far beyond any cache
mx.eval(a)
bw = a.nbytes / best(lambda: mx.eval(mx.sum(a)), 10) / 1e9
del a
n = 8192
x = mx.random.normal((n, n)).astype(mx.bfloat16); y = mx.random.normal((n, n)).astype(mx.bfloat16)
mx.eval(x, y)
tf = 2 * n ** 3 / best(lambda: mx.eval(x @ y), 5) / 1e12
print(json.dumps({"bandwidth_gbs": bw, "bf16_tflops": tf}))
"#;

/// Streaming-read bandwidth (GB/s) and bf16 matmul rate (TFLOPS) of this machine's GPU.
fn machine_primitives() -> Result<(f64, f64)> {
    if std::env::consts::OS != "macos" {
        bail!("machine probes run on Apple silicon only for now (Linux and Windows probes are a follow-up)");
    }
    let python = aqd_runtime_mlx::mlx_python().context("bundled MLX Python for the machine probes")?;
    let out = Command::new(python).args(["-c", PROBE_PY]).output().context("run machine probes")?;
    if !out.status.success() {
        bail!("machine probes failed: {}", String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or(""));
    }
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).context("probe output")?;
    Ok((v["bandwidth_gbs"].as_f64().unwrap_or(0.0), v["bf16_tflops"].as_f64().unwrap_or(0.0)))
}

// ---------- acceptance ----------

/// Rounds, drafts and accepted drafts from a server log: GGUF logs them per request (`rounds=.. proposed=..
/// accepted=..`), the MLX engine as a running total (`mtp: accepted A/D drafts (..) in R rounds`).
pub fn acceptance_from_log(log: &str) -> Option<(f64, f64, f64)> {
    let clean: String = strip_ansi(log);
    let mut mlx = None;
    let (mut rounds, mut drafts, mut accepted) = (0.0, 0.0, 0.0);
    for line in clean.lines() {
        if let Some(rest) = line.split("mtp: accepted ").nth(1) {
            let (acc, rest) = rest.split_once('/')?;
            let drafts_s = rest.split_whitespace().next()?;
            let rounds_s = rest.split(" in ").nth(1).and_then(|r| r.split_whitespace().next());
            if let (Ok(a), Ok(d), Some(Ok(r))) = (acc.trim().parse::<f64>(), drafts_s.parse::<f64>(), rounds_s.map(str::parse::<f64>)) {
                mlx = Some((r, d, a));
            }
        } else if line.contains("rounds=") && line.contains("proposed=") && line.contains("accepted=") {
            let field = |k: &str| line.split(&format!("{k}=")).nth(1).and_then(|r| r.split_whitespace().next()).and_then(|v| v.parse::<f64>().ok());
            if let (Some(r), Some(p), Some(a)) = (field("rounds"), field("proposed"), field("accepted")) {
                rounds += r;
                drafts += p;
                accepted += a;
            }
        }
    }
    mlx.or((rounds > 0.0).then_some((rounds, drafts, accepted)))
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for d in chars.by_ref() {
                if d.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

// ---------- layer 2 ----------

/// Constant per-position acceptance `p` with 1 + p + ... + p^d = `tokens` at `drafts` (= d) per round.
pub fn fit_acceptance(tokens: f64, drafts: f64) -> f64 {
    if drafts <= 0.0 || tokens <= 1.0 {
        return 0.0;
    }
    let sum = |p: f64| (0..=drafts.round() as i32).map(|i| p.powi(i)).sum::<f64>();
    let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if sum(mid) < tokens {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo + hi) / 2.0
}

/// Expected tokens per round at depth `d` with per-position acceptance `p` (the skill's `expected_tokens`).
pub fn expected_tokens(p: f64, d: usize) -> f64 {
    (0..=d).map(|i| p.powi(i as i32)).sum()
}

/// Achievable aggregate tok/s and best depth for `seqs` sequences, from the forward costs (`(seqs, rows) -> ms`),
/// acceptance `p`, and draft cost per step (drafts for all sequences read the draft weights once per step).
pub fn achievable(costs: &[(usize, usize, f64)], seqs: usize, p: f64, draft_ms: f64, max_depth: usize) -> Option<(f64, usize)> {
    let fwd = |rows: usize| costs.iter().find(|(s, r, _)| *s == seqs && *r == rows).map(|c| c.2);
    (0..=max_depth)
        .filter_map(|d| {
            let round = fwd(d + 1)? + draft_ms * d as f64;
            Some((seqs as f64 * expected_tokens(p, d) / round * 1000.0, d))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
}

const C1_ROWS: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
const C4_ROWS: [usize; 4] = [1, 2, 3, 4];

/// Time the real model's forward inside its engine for the layer-2 shapes (model loaded in-process).
fn probe_forward_costs(engine: &str, weights: &Path, model_id: &str) -> Result<Vec<(usize, usize, f64)>> {
    let shapes: Vec<(usize, usize)> =
        C1_ROWS.iter().map(|&r| (1, r)).chain(C4_ROWS.iter().map(|&r| (4, r))).collect();
    if engine == "mlx" {
        let rt = aqd_runtime_mlx::MlxRuntime::load(aqd_runtime_mlx::MlxRuntimeConfig {
            model_path: weights.to_path_buf(),
            model_id: Some(model_id.to_string()),
            layer_start: 0,
            layer_end: u32::MAX,
            draft_model_path: None,
            kv_bits: Some(8), // the production default KV cache (q8_0)
        })?;
        let s32: Vec<(u32, u32)> = shapes.iter().map(|&(a, b)| (a as u32, b as u32)).collect();
        Ok(rt.probe_costs(&s32, 512, 10)?.into_iter().map(|(a, b, ms)| (a as usize, b as usize, ms)).collect())
    } else {
        let eng = aqd_runtime_llama::LlamaEngine::load(aqd_runtime_llama::LlamaEngineConfig {
            model_path: weights.to_path_buf(),
            model_id: model_id.to_string(),
            n_ctx: 4096,
            n_gpu_layers: 999,
            n_threads: None,
            layer_start: 0,
            layer_end: u32::MAX,
            kv_cache_dtype: aqd_model_package::DEFAULT_KV_CACHE_DTYPE,
            mtp_n_max: None,
        })?;
        eng.probe_forward_ms(&shapes, 512, 5)
    }
}

// ---------- the command ----------

fn r1(v: f64) -> toml::Value {
    toml::Value::Float((v * 10.0).round() / 10.0)
}

fn r3(v: f64) -> toml::Value {
    toml::Value::Float((v * 1000.0).round() / 1000.0)
}

pub async fn run(args: CeilingArgs) -> Result<i32> {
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

    if !args.allow_battery && !verify::on_ac_power() {
        bail!("not on AC power; measurements on battery run 8-10% slow (pass --allow-battery to override)");
    }
    let busy = verify::other_gpu_engines();
    if !busy.is_empty() {
        if !args.force {
            bail!("other inference engines are running (measurements would be contended):\n  {}\npass --force to measure anyway", busy.join("\n  "));
        }
        log(format!("warning: measuring with other engines running: {}", busy.join("; ")));
    }

    let root = manifest_path.parent().context("package root")?;
    let facts = if engine == "mlx" { mlx_facts(root)? } else { gguf_facts(weights)? };
    let gb = |b: f64| b / 1e9;
    log(format!(
        "model: dense {:.2} GB, experts {:.2} GB ({}/{}), LM head {:.2} GB, MTP {:.2} GB, active {:.2} B params, {} attention layers",
        gb(facts.dense_bytes), gb(facts.expert_bytes), facts.top_k, facts.n_experts, gb(facts.lm_head_bytes),
        gb(facts.mtp_bytes), facts.active_params / 1e9, facts.attn_layers
    ));

    if args.cooldown_s > 0 {
        log(format!("cooling down {} s (machine idle, no engine loaded)", args.cooldown_s));
        tokio::time::sleep(Duration::from_secs(args.cooldown_s)).await;
    }
    let (bandwidth, tflops) = machine_primitives()?;
    log(format!("machine: {bandwidth:.0} GB/s streaming read, {tflops:.1} TFLOPS bf16"));

    // Acceptance (and a measured single-request decode) from the prompt panel with the current profile.
    let (status, _) = aqd_profile::load(&path, &model_id, engine, weights_sha.as_deref(), &here);
    let applied = matches!(status, Status::Applied(_));
    let log_path = path.with_extension("ceiling.log");
    let measured = measure_in(weights, None, &log_path, applied, Scope::DecodeOnly).await?;
    let acceptance = acceptance_from_log(&std::fs::read_to_string(&log_path).unwrap_or_default());
    let (tokens_per_round, drafts_per_round) = match acceptance {
        Some((rounds, drafts, accepted)) if rounds > 0.0 => (1.0 + accepted / rounds, drafts / rounds),
        _ => (1.0, 0.0),
    };
    log(format!(
        "measured: {:.2} tok/s single request; {tokens_per_round:.2} tokens and {drafts_per_round:.2} drafts per round",
        measured.c1_tok_s
    ));

    let c1_plain = decode_floor(&facts, bandwidth, 0.0, 1.0, 1.0);
    let p = fit_acceptance(tokens_per_round, drafts_per_round);
    let speculates = drafts_per_round > 0.0;
    let (c1_depth_max, c4_depth_max) = if speculates { (C1_ROWS.len() - 1, C4_ROWS.len() - 1) } else { (0, 0) };
    let (c1, c1_floor_depth) = best_decode_floor(&facts, bandwidth, p, c1_depth_max, 1.0);
    let (c4, c4_floor_depth) = best_decode_floor(&facts, bandwidth, p, c4_depth_max, 4.0);
    let prefill = prefill_floor(&facts, tflops, 0.5, 4096.0);
    let gap = (c1 - measured.c1_tok_s) / c1;

    log("timing the model's forward inside its engine (layer 2)");
    let weights_buf = weights.to_path_buf();
    let (engine_s, model_s) = (engine.to_string(), model_id.clone());
    let costs = tokio::task::spawn_blocking(move || probe_forward_costs(&engine_s, &weights_buf, &model_s))
        .await
        .context("forward-cost probe")??;
    let fwd1 = costs.iter().find(|c| c.0 == 1 && c.1 == 1).map(|c| c.2).context("no one-row forward timing")?;
    let plain_bytes = facts.dense_bytes + facts.lm_head_bytes
        + if facts.n_experts > 0 { facts.expert_bytes * f64::from(facts.top_k) / f64::from(facts.n_experts) } else { 0.0 };
    // Draft cost per step from the measured run; the byte estimate only if that can't be derived.
    let served_rows = drafts_per_round.round() as usize + 1;
    let fwd_served = costs.iter().find(|c| c.0 == 1 && c.1 == served_rows).map(|c| c.2);
    let measured_round_ms = if measured.c1_tok_s > 0.0 { tokens_per_round / measured.c1_tok_s * 1000.0 } else { 0.0 };
    let (draft_ms, draft_source) = match fwd_served {
        Some(f) if drafts_per_round > 0.0 && measured_round_ms > f => ((measured_round_ms - f) / drafts_per_round, "measured"),
        _ if drafts_per_round > 0.0 => ((facts.mtp_bytes + facts.lm_head_bytes) / (plain_bytes / fwd1), "estimated"),
        _ => (0.0, "none"),
    };
    let c1_l2 = achievable(&costs, 1, p, draft_ms, c1_depth_max);
    let c4_l2 = achievable(&costs, 4, p, draft_ms, c4_depth_max);

    let mut t = toml::Table::new();
    let mut put = |k: &str, v: toml::Value| {
        t.insert(k.into(), v);
    };
    put("date", toml::Value::String(chrono::Local::now().format("%Y-%m-%d %H:%M").to_string()));
    put("aqd_build", toml::Value::String(aqd_profile::AQD_BUILD.into()));
    put("bandwidth_gbs", r1(bandwidth));
    put("bf16_tflops", r1(tflops));
    put("dense_gb", r3(gb(facts.dense_bytes)));
    put("experts_gb", r3(gb(facts.expert_bytes)));
    put("lm_head_gb", r3(gb(facts.lm_head_bytes)));
    put("mtp_gb", r3(gb(facts.mtp_bytes)));
    put("active_params_b", r3(facts.active_params / 1e9));
    put("tokens_per_round", r3(tokens_per_round));
    put("drafts_per_round", r3(drafts_per_round));
    put("c1_floor_plain_tok_s", r1(c1_plain));
    put("c1_floor_tok_s", r1(c1));
    put("c1_floor_depth", toml::Value::Integer(c1_floor_depth as i64));
    put("c4_floor_tok_s", r1(c4));
    put("c4_floor_depth", toml::Value::Integer(c4_floor_depth as i64));
    put("prefill_4k_floor_tok_s", r1(prefill));
    put("measured_c1_tok_s", r1(measured.c1_tok_s));
    put("c1_gap", r3(gap));
    put("acceptance_fit", r3(p));
    put("draft_ms_per_step", r3(draft_ms));
    put("draft_ms_source", toml::Value::String(draft_source.into()));
    if let Some((v, d)) = c1_l2 {
        put("c1_achievable_tok_s", r1(v));
        put("c1_best_depth", toml::Value::Integer(d as i64));
    }
    if let Some((v, d)) = c4_l2 {
        put("c4_achievable_tok_s", r1(v));
        put("c4_best_depth", toml::Value::Integer(d as i64));
    }
    let fwd: toml::Table = costs
        .iter()
        .map(|(s, r, ms)| (format!("{s}x{r}"), r3(*ms)))
        .collect();
    put("fwd_ms", toml::Value::Table(fwd));

    let staircase = costs
        .iter()
        .filter(|c| c.0 == 1)
        .map(|c| format!("{}:{:.1}", c.1, c.2))
        .collect::<Vec<_>>()
        .join(" ");
    let show = |x: Option<(f64, usize)>| x.map(|(v, d)| format!("{v:.1} tok/s (depth {d})")).unwrap_or_else(|| "-".into());
    let summary = [
        format!("layer 1: c1 {c1:.1} tok/s (depth {c1_floor_depth}; no speculation {c1_plain:.1}), c4 {c4:.1} tok/s (depth {c4_floor_depth}), prefill ~4K {prefill:.0} tok/s"),
        format!("forward ms by rows (1 sequence): {staircase}; draft {draft_ms:.1} ms/step ({draft_source}); acceptance {p:.2}/position (fitted)"),
        format!("layer 2: c1 {}, c4 {}", show(c1_l2), show(c4_l2)),
        format!("measured: c1 {:.1} tok/s", measured.c1_tok_s),
    ];

    let mut profile = match status {
        Status::Applied(_) => ProfileFile::parse(&std::fs::read_to_string(&path)?)?,
        _ => ProfileFile {
            schema: aqd_profile::SCHEMA_VERSION,
            package: model_id.clone(),
            engine: engine.into(),
            weights_sha256: weights_sha.unwrap_or_default(),
            aqd_build: aqd_profile::AQD_BUILD.into(),
            source: "defaults".into(),
            allow_output_change: false,
            machine: here.clone(),
            settings: toml::Table::new(),
            verified: toml::Table::new(),
            last_verify: toml::Table::new(),
            ceiling: toml::Table::new(),
        },
    };
    if matches!(status, Status::Ignored(_)) {
        log("the existing profile is not usable here; writing a defaults profile with the ceiling");
    }
    profile.ceiling = t;
    profile.write(&path)?;
    for line in summary {
        log(line);
    }
    log(format!("written to [ceiling] in {}", path.display()));
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_27b() -> ModelFacts {
        ModelFacts { dense_bytes: 13.7e9, lm_head_bytes: 0.72e9, mtp_bytes: 0.24e9, ..Default::default() }
    }

    #[test]
    fn decode_floor_matches_the_skill_formula() {
        let f = dense_27b();
        // no speculation: bandwidth / bytes per token
        assert!((decode_floor(&f, 288.0, 0.0, 1.0, 1.0) - 288e9 / 14.42e9).abs() < 0.01);
        // speculation: more tokens per round over a bit more bytes beats the one-token bound
        assert!(decode_floor(&f, 288.0, 2.2, 2.6, 1.0) > decode_floor(&f, 288.0, 0.0, 1.0, 1.0));
    }

    #[test]
    fn experts_count_by_the_union_of_rows() {
        let f = ModelFacts { dense_bytes: 1e9, expert_bytes: 16e9, n_experts: 256, top_k: 8, ..Default::default() };
        let one = decode_floor(&f, 100.0, 0.0, 1.0, 1.0);
        assert!((one - 100e9 / (1e9 + 16e9 * 8.0 / 256.0)).abs() < 0.01);
        // four sequences touch more experts, so the aggregate grows less than 4x
        let four = decode_floor(&f, 100.0, 0.0, 1.0, 4.0);
        assert!(four > one && four < 4.0 * one);
    }

    #[test]
    fn draft_weights_are_read_once_per_step_for_all_sequences() {
        let f = dense_27b();
        let one = decode_floor(&f, 288.0, 2.0, 2.5, 1.0);
        let four = decode_floor(&f, 288.0, 2.0, 2.5, 4.0);
        // dense: verify and draft bytes are the same for 1 or 4 sequences, so 4x the tokens
        assert!((four - 4.0 * one).abs() < 1e-6);
    }

    #[test]
    fn best_floor_never_falls_below_no_speculation() {
        let f = dense_27b();
        let plain = decode_floor(&f, 288.0, 0.0, 1.0, 1.0);
        let (v, d) = best_decode_floor(&f, 288.0, 0.0, 7, 1.0);
        assert_eq!(d, 0);
        assert!((v - plain).abs() < 1e-9);
        let (v, d) = best_decode_floor(&f, 288.0, 0.8, 7, 1.0);
        assert!(d > 0 && v > plain);
    }

    #[test]
    fn prefill_floor_counts_linear_and_attention_flops() {
        let f = ModelFacts { active_params: 3e9, attn_layers: 10, attn_heads: 16, head_dim: 256, ..Default::default() };
        let v = prefill_floor(&f, 10.0, 0.5, 4096.0);
        let flops = 2.0 * 3e9 + 4.0 * 10.0 * 16.0 * 256.0 * 2048.0;
        assert!((v - 0.5 * 10e12 / flops).abs() < 0.01);
    }

    #[test]
    fn acceptance_fit_reproduces_tokens_per_round() {
        let p = fit_acceptance(2.48, 3.0);
        assert!((expected_tokens(p, 3) - 2.48).abs() < 1e-6);
        assert_eq!(fit_acceptance(1.0, 0.0), 0.0);
    }

    #[test]
    fn achievable_picks_the_best_depth_from_the_staircase() {
        // flat forward cost up to 4 rows, then a step: deeper drafts pay off until the step
        let costs: Vec<(usize, usize, f64)> =
            (1..=8).map(|r| (1, r, if r <= 4 { 40.0 } else { 70.0 })).collect();
        let (v, d) = achievable(&costs, 1, 0.7, 2.0, 7).unwrap();
        assert_eq!(d, 3);
        assert!((v - expected_tokens(0.7, 3) / 46.0 * 1000.0).abs() < 1e-6);
        // no speculation: one token per one-row forward
        let (v, d) = achievable(&costs, 1, 0.0, 0.0, 0).unwrap();
        assert_eq!((d, (v * 1000.0).round()), (0, 25000.0));
    }

    #[test]
    fn reads_acceptance_from_both_engines_logs() {
        let mlx = "x\n[mlx] mtp: accepted 300/400 drafts (0.75) in 200 rounds since start\n[mlx] mtp: accepted 600/800 drafts (0.75) in 400 rounds since start\n";
        assert_eq!(acceptance_from_log(mlx), Some((400.0, 800.0, 600.0)));
        let gguf = "\u{1b}[2mINFO\u{1b}[0m batched MTP generation done seq=0 rounds=100 proposed=300 accepted=150 emitted=250\n\
                    INFO MTP verify loop done rounds=50 proposed=150 accepted=75 emitted=125\n";
        assert_eq!(acceptance_from_log(gguf), Some((150.0, 450.0, 225.0)));
        assert_eq!(acceptance_from_log("nothing"), None);
    }
}
