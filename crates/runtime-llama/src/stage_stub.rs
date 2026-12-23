//! Test only: replay stage 0 of a GGUF layer split so it behaves like a second machine (AQD_SPLIT_STUB).
//!
//! `record:DIR` — stage 0 runs for real and keeps (a) every prefill chunk's handoff and duration, keyed by the
//! hash of the prompt tokens up to the chunk end, (b) every decode row's hidden state keyed by prompt hash and
//! position, and (c) on start-up, a calibration table of its real batched forward time for 1..4 sequences x 1..8
//! rows each (written to DIR/timing.json).
//! `replay:DIR` — stage 0 never touches the GPU: prefill chunks come back after their recorded time; a decode batch
//! returns the recorded row for each sequence's prompt and position (token ids are ignored, so a run whose rounding
//! differs from the recording still follows the recorded path) after sleeping the calibrated time for that batch
//! shape. Replays on the per-job path take turns on one lock, as jobs do on one GPU.
//! Record with greedy single-request runs (uncontended timings, complete row coverage).

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};

use crate::handoff::PrefillHandoff;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StubMode {
    Record(PathBuf),
    Replay(PathBuf),
}

pub fn stub_mode() -> Option<StubMode> {
    static MODE: OnceLock<Option<StubMode>> = OnceLock::new();
    MODE.get_or_init(|| {
        let v = aqd_profile::dev_var("AQD_SPLIT_STUB").ok()?;
        if let Some(d) = v.strip_prefix("record:") {
            Some(StubMode::Record(PathBuf::from(d)))
        } else {
            v.strip_prefix("replay:").map(|d| StubMode::Replay(PathBuf::from(d)))
        }
    })
    .clone()
}

pub fn prompt_hash(tokens: &[u32]) -> String {
    // FNV-1a 64: stable across processes, no extra dependency
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

fn dir_of(mode: &StubMode) -> &PathBuf {
    match mode {
        StubMode::Record(d) | StubMode::Replay(d) => d,
    }
}

/// Sleep until `start + secs` (short sleeps then spin: plain sleeps overshoot at millisecond scale).
pub fn wait_until(start: Instant, secs: f64) {
    let end = start + Duration::from_secs_f64(secs.max(0.0));
    loop {
        let now = Instant::now();
        if now >= end {
            return;
        }
        let left = end - now;
        if left > Duration::from_millis(3) {
            std::thread::sleep(left / 3);
        } else {
            std::hint::spin_loop();
        }
    }
}

// ---------- prefill chunks ----------

fn prefill_path(mode: &StubMode, upto_hash: &str, chunk_start: u32) -> PathBuf {
    dir_of(mode).join(format!("prefill_{upto_hash}_{chunk_start}.bin"))
}

pub fn record_prefill(mode: &StubMode, upto_hash: &str, h: &PrefillHandoff, secs: f64) -> Result<()> {
    let p = prefill_path(mode, upto_hash, h.chunk_start);
    std::fs::create_dir_all(dir_of(mode)).ok();
    let mut blob = secs.to_le_bytes().to_vec();
    blob.extend_from_slice(&h.encode());
    std::fs::write(&p, blob).with_context(|| format!("write {}", p.display()))
}

/// Recorded prefill handoff after waiting its recorded duration (from `start`).
pub fn replay_prefill(mode: &StubMode, upto_hash: &str, chunk_start: u32, start: Instant) -> Result<PrefillHandoff> {
    let p = prefill_path(mode, upto_hash, chunk_start);
    let blob = std::fs::read(&p).with_context(|| format!("split stub: no recording {}", p.display()))?;
    anyhow::ensure!(blob.len() > 8, "short stub recording {}", p.display());
    let secs = f64::from_le_bytes(blob[..8].try_into().expect("8 bytes"));
    let h = PrefillHandoff::decode(&blob[8..])?;
    wait_until(start, secs);
    Ok(h)
}

// ---------- decode rows ----------

fn rows_path(mode: &StubMode, prompt: &str) -> PathBuf {
    dir_of(mode).join(format!("rows_{prompt}.bin"))
}

/// Appends (pos, row) records for one prompt; replay loads them into memory once.
pub fn record_row(mode: &StubMode, prompt: &str, pos: u32, row: &[f32]) -> Result<()> {
    use std::io::Write;
    std::fs::create_dir_all(dir_of(mode)).ok();
    let p = rows_path(mode, prompt);
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&p)?;
    f.write_all(&pos.to_le_bytes())?;
    f.write_all(&(row.len() as u32).to_le_bytes())?;
    for v in row {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

type RowMap = HashMap<u32, Vec<f32>>;

fn rows_for(mode: &StubMode, prompt: &str) -> Result<std::sync::Arc<RowMap>> {
    static CACHE: OnceLock<Mutex<HashMap<String, std::sync::Arc<RowMap>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(m) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(prompt) {
        return Ok(m.clone());
    }
    let p = rows_path(mode, prompt);
    let blob = std::fs::read(&p).with_context(|| format!("split stub: no rows recorded for prompt {prompt}"))?;
    let mut map = RowMap::new();
    let mut i = 0usize;
    while i + 8 <= blob.len() {
        let pos = u32::from_le_bytes(blob[i..i + 4].try_into().expect("4"));
        let n = u32::from_le_bytes(blob[i + 4..i + 8].try_into().expect("4")) as usize;
        i += 8;
        anyhow::ensure!(i + 4 * n <= blob.len(), "truncated stub rows {}", p.display());
        let row = blob[i..i + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4"))).collect();
        i += 4 * n;
        map.insert(pos, row);
    }
    let m = std::sync::Arc::new(map);
    cache.lock().unwrap_or_else(|e| e.into_inner()).insert(prompt.to_string(), m.clone());
    Ok(m)
}

/// The recorded row for `prompt` at `pos` (or the nearest earlier recorded position, counted as a miss).
pub fn replay_row(mode: &StubMode, prompt: &str, pos: u32) -> Result<Vec<f32>> {
    static MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let m = rows_for(mode, prompt)?;
    if let Some(r) = m.get(&pos) {
        return Ok(r.clone());
    }
    let n = MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n == 1 || n % 256 == 0 {
        tracing::warn!(prompt, pos, misses = n, "split stub: position not recorded; nearest earlier row");
    }
    m.iter()
        .filter(|(p, _)| **p <= pos)
        .max_by_key(|(p, _)| **p)
        .map(|(_, r)| r.clone())
        .context("split stub: no earlier row recorded")
}

// ---------- batch timing ----------

/// Calibrated stage-0 forward seconds for (sequences, rows per sequence).
#[derive(Default)]
pub struct Timing {
    table: HashMap<(usize, usize), f64>,
}

impl Timing {
    pub fn save(mode: &StubMode, table: &HashMap<(usize, usize), f64>) -> Result<()> {
        std::fs::create_dir_all(dir_of(mode)).ok();
        let lines: Vec<String> = table.iter().map(|((s, r), t)| format!("{s} {r} {t}")).collect();
        std::fs::write(dir_of(mode).join("timing.txt"), lines.join("\n"))?;
        Ok(())
    }

    pub fn load(mode: &StubMode) -> Result<Self> {
        let p = dir_of(mode).join("timing.txt");
        let text = std::fs::read_to_string(&p).with_context(|| format!("split stub: missing {}", p.display()))?;
        let mut table = HashMap::new();
        for l in text.lines() {
            let v: Vec<&str> = l.split_whitespace().collect();
            if v.len() == 3 {
                table.insert((v[0].parse()?, v[1].parse()?), v[2].parse()?);
            }
        }
        Ok(Self { table })
    }

    /// Seconds for `seqs` sequences x `rows` rows each (nearest calibrated shape at or above, else scaled).
    pub fn secs(&self, seqs: usize, rows: usize) -> f64 {
        if let Some(t) = self.table.get(&(seqs, rows)) {
            return *t;
        }
        let best = self
            .table
            .iter()
            .filter(|((s, r), _)| *s >= seqs && *r >= rows)
            .min_by_key(|((s, r), _)| s * r);
        match best {
            Some((_, t)) => *t,
            None => {
                let ((s, r), t) = self.table.iter().max_by_key(|((s, r), _)| s * r).map(|(k, v)| (*k, *v)).unwrap_or(((1, 1), 0.03));
                t * (seqs * rows) as f64 / (s * r) as f64
            }
        }
    }
}

pub fn timing(mode: &StubMode) -> &'static Timing {
    static T: OnceLock<Timing> = OnceLock::new();
    T.get_or_init(|| Timing::load(mode).unwrap_or_else(|err| {
        tracing::warn!(%err, "split stub: no timing table; replays return immediately");
        Timing::default()
    }))
}

/// One GPU on the replayed machine: per-job replays take turns.
pub fn machine_lock() -> &'static Mutex<()> {
    static L: OnceLock<Mutex<()>> = OnceLock::new();
    L.get_or_init(|| Mutex::new(()))
}
