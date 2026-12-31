//! Batched decode across concurrent requests on a physical layer-split stage.
//!
//! One scheduler thread per stage owns a shared multi-sequence context (unified KV the size of one request's
//! context) and gives each job a sequence id. Decode steps that jobs submit at about the same time run as one
//! batch, one row per job, so the stage's weights are read once for all of them:
//! - stage 0 (upstream): token rows in, each job's boundary hidden row out;
//! - stage 1 (downstream): each job's boundary row injected, and each job's next token sampled inside the same
//!   step with that job's own sampler (a later batch would overwrite the logits).
//! Prefill chunks run one per scheduler pass between decode batches. Jobs keep their own threads and network
//! sessions; only the llama.cpp work moves here. Enabled by the `split_batch_slots` setting (default 4, < 2 = off).

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use aqd_proto::SamplingParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use tracing::{info, warn};

use crate::backend::shared_backend;
use crate::embd_batch::{into_llama_batch, EmbdBatch};
use crate::engine::{logical_shard_on_full_weights, LlamaEngine};
use crate::gguf_tensor::gguf_has_output_norm;
use crate::handoff::{
    HandoffWireDtype, PrefillHandoff, FLAG_DECODE_BOUNDARY, FLAG_PREFILL_CHUNK, FLAG_PREFILL_FINAL,
};
use crate::sampling::build_sampler;

/// Slots for the split-stage batcher: the `split_batch_slots` setting (< 2 = off).
pub fn split_batch_slots_from_env() -> Option<u32> {
    let n: u32 = aqd_profile::value("split_batch_slots").expect("split_batch_slots has a default");
    (n >= 2).then(|| n.min(16))
}

/// Rows a split decode request may roll back (MTP drafts across the pipe): the `split_rollback` setting.
pub fn split_rollback_rows() -> u32 {
    aqd_profile::value::<u32>("split_rollback").expect("split_rollback has a default").min(15)
}

fn gather_window() -> Duration {
    let ms = aqd_profile::value::<f64>("split_batch_gather_ms")
        .expect("split_batch_gather_ms has a default")
        .max(0.0);
    Duration::from_micros((ms * 1000.0) as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageRole {
    Upstream,
    Downstream,
}

/// Sampled token after a downstream step: `None` is end of generation.
pub type Sampled = Option<LlamaToken>;

/// A downstream step's result: tokens to emit (accepted drafts then the correction or bonus token), whether the
/// sequence ended (EOG), the drafts for the next request (MTP; empty without it), and the position the last emitted
/// token takes (where the next request starts).
#[derive(Clone, Debug, Default)]
pub struct DownOut {
    pub tokens: Vec<LlamaToken>,
    pub eog: bool,
    pub drafts: Vec<LlamaToken>,
    pub next_pos: i32,
}

enum Cmd {
    Open { reserve: usize, sampling: Option<SamplingParams>, reply: Sender<Result<i32>> },
    Close { seq: i32 },
    UpPrefill { seq: i32, tokens: Vec<LlamaToken>, chunk_start: u32, total: u32, final_chunk: bool, reply: Sender<Result<PrefillHandoff>> },
    /// One or several ids from `pos` (MTP across the pipe: the sampled token plus drafts); a `pos` behind the
    /// sequence's end drops the rejected tail first.
    UpDecode { seq: i32, tokens: Vec<LlamaToken>, pos: i32, reply: Sender<Result<PrefillHandoff>> },
    DownPrefill { seq: i32, handoff: PrefillHandoff, reply: Sender<Result<Option<DownOut>>> },
    /// `ids` = [id_last, d1..dk] with one boundary row each (`rows`, k+1 rows) from `pos`.
    DownVerify { seq: i32, rows: Vec<f32>, ids: Vec<LlamaToken>, pos: i32, reply: Sender<Result<DownOut>> },
}

/// Handle to one stage's scheduler thread (shared by all jobs on this worker).
pub struct StageBatcher {
    tx: Sender<Cmd>,
    pub role: StageRole,
    pub slots: u32,
}

impl StageBatcher {
    pub fn spawn(engine: Arc<LlamaEngine>, role: StageRole, slots: u32) -> Result<Arc<Self>> {
        let (tx, rx) = mpsc::channel::<Cmd>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        std::thread::Builder::new()
            .name(format!("aqd-split-batch-{role:?}").to_lowercase())
            .spawn(move || {
                let engine = engine;
                let sched = Scheduler::new(&engine, role, slots);
                match sched {
                    Ok(mut s) => {
                        let _ = ready_tx.send(Ok(()));
                        s.run(rx);
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(err));
                    }
                };
            })
            .context("spawn split batch scheduler")?;
        ready_rx.recv().context("split batch scheduler died during init")??;
        info!(?role, slots, "split-stage batched decode enabled");
        Ok(Arc::new(Self { tx, role, slots }))
    }

    /// Reserve a sequence (blocks until one is free and the reservation fits the shared KV).
    pub fn open(self: &Arc<Self>, reserve: usize, sampling: Option<SamplingParams>) -> Result<SeqHandle> {
        let (reply, rx) = mpsc::channel();
        self.tx.send(Cmd::Open { reserve, sampling, reply }).map_err(|_| anyhow::anyhow!("split batcher stopped"))?;
        let seq = rx.recv().context("split batcher open")??;
        Ok(SeqHandle { batcher: Arc::clone(self), seq })
    }
}

/// One job's sequence in a stage batcher; dropping it frees the sequence.
pub struct SeqHandle {
    batcher: Arc<StageBatcher>,
    pub seq: i32,
}

impl SeqHandle {
    fn call<T>(&self, make: impl FnOnce(Sender<Result<T>>) -> Cmd) -> Result<T> {
        let (reply, rx) = mpsc::channel();
        self.batcher.tx.send(make(reply)).map_err(|_| anyhow::anyhow!("split batcher stopped"))?;
        rx.recv().context("split batcher reply")?
    }

    pub fn up_prefill(&self, tokens: &[LlamaToken], chunk_start: u32, total: u32, final_chunk: bool) -> Result<PrefillHandoff> {
        let seq = self.seq;
        let tokens = tokens.to_vec();
        self.call(|reply| Cmd::UpPrefill { seq, tokens, chunk_start, total, final_chunk, reply })
    }

    pub fn up_decode(&self, token: LlamaToken, pos: i32) -> Result<PrefillHandoff> {
        self.up_decode_rows(&[token], pos)
    }

    /// Rows for several ids from `pos` (one boundary row per id, in order).
    pub fn up_decode_rows(&self, tokens: &[LlamaToken], pos: i32) -> Result<PrefillHandoff> {
        let seq = self.seq;
        let tokens = tokens.to_vec();
        self.call(|reply| Cmd::UpDecode { seq, tokens, pos, reply })
    }

    /// Apply a prefill chunk; the final chunk also samples the first token (and drafts the next ones with MTP).
    pub fn down_prefill(&self, handoff: PrefillHandoff) -> Result<Option<DownOut>> {
        let seq = self.seq;
        self.call(|reply| Cmd::DownPrefill { seq, handoff, reply })
    }

    /// Inject the boundary rows for `ids` (the last emitted token plus the drafts sent with it), sample and match,
    /// roll back the rejected rows; returns the tokens to emit and the next drafts.
    pub fn down_verify(&self, rows: Vec<f32>, ids: Vec<LlamaToken>, pos: i32) -> Result<DownOut> {
        let seq = self.seq;
        self.call(|reply| Cmd::DownVerify { seq, rows, ids, pos, reply })
    }
}

impl Drop for SeqHandle {
    fn drop(&mut self) {
        let _ = self.batcher.tx.send(Cmd::Close { seq: self.seq });
    }
}

struct Slot {
    reserve: usize,
    sampler: Option<LlamaSampler>,
    decoding: bool,
    /// prompt tokens seen so far (stage 0; keys the test-only replay stub)
    prompt: Vec<u32>,
}

/// The stage context, or (downstream with an MTP block) the target + draft contexts owned by the MTP state.
enum Ctxs<'m> {
    Plain(LlamaContext<'m>),
    Mtp(llama_cpp_2::speculative::MtpMulti<'m>),
}

fn tgt<'a, 'm>(c: &'a Ctxs<'m>) -> &'a LlamaContext<'m> {
    match c {
        Ctxs::Plain(x) => x,
        Ctxs::Mtp(m) => m.target_context(),
    }
}

fn tgt_mut<'a, 'm>(c: &'a mut Ctxs<'m>) -> &'a mut LlamaContext<'m> {
    match c {
        Ctxs::Plain(x) => x,
        Ctxs::Mtp(m) => m.target_context_mut(),
    }
}

struct Scheduler<'m> {
    model: &'m LlamaModel,
    ctxs: Ctxs<'m>,
    /// MTP draft window on the downstream stage (None: no MTP block or MTP off)
    n_max: Option<i32>,
    /// verify rows per round the depth policy aims for (AQD_SPLIT_MTP_ROWS, default 8)
    row_budget: usize,
    role: StageRole,
    slots: Vec<Option<Slot>>,
    capacity: usize,
    reserved: usize,
    n_embd_out: usize,
    n_embd_inp: usize,
    norm: Option<(Vec<f32>, f32)>,
    pending_open: VecDeque<(usize, Option<SamplingParams>, Sender<Result<i32>>)>,
    window: Duration,
    /// AQD_SPLIT_TRACE=1: histogram of decode batch sizes
    trace: bool,
    hist: [u64; 17],
    batches: u64,
    stub: Option<crate::stage_stub::StubMode>,
}

impl<'m> Scheduler<'m> {
    fn new(engine: &'m LlamaEngine, role: StageRole, slots: u32) -> Result<Self> {
        let model = engine.model();
        let capacity = engine.n_ctx().max(512);
        let mut params = engine
            .ctx_params()
            .clone()
            .with_n_ctx(NonZeroU32::new(capacity))
            .with_n_seq_max(slots)
            .with_kv_unified(true);
        if role == StageRole::Upstream {
            // n_rs_seq recurrent snapshots let a hybrid model drop a rejected multi-row suffix with one seq_rm.
            // No embeddings mode: llama.cpp splits an embeddings batch per sequence on hybrid models (embd_all ->
            // split_seq), which would undo the batching; rows are read as h_nextn instead (the same tensor).
            params = params.with_n_rs_seq(split_rollback_rows());
        }
        // downstream shard with an MTP block (MTP enabled in the package): target + draft contexts for drafting
        let n_max = (role == StageRole::Downstream)
            .then(|| engine.mtp_n_max_raw())
            .flatten()
            .filter(|_| aqd_profile::flag("split_mtp"))
            .map(|n| n as i32);
        let ctxs = match n_max {
            Some(n) => {
                let tp = params.clone().with_n_rs_seq(n as u32);
                let target = model.new_context(shared_backend()?, tp.clone()).context("create split batch context")?;
                let draft = model
                    .new_context(shared_backend()?, tp.with_context_type(llama_cpp_2::context::params::LlamaContextType::Mtp))
                    .context("create split MTP draft context")?;
                Ctxs::Mtp(llama_cpp_2::speculative::MtpMulti::new(target, draft, n, slots).context("init split MTP")?)
            }
            None => {
                let mut c = model.new_context(shared_backend()?, params).context("create split batch context")?;
                if role == StageRole::Upstream {
                    c.set_embeddings_nextn(true, false);
                }
                Ctxs::Plain(c)
            }
        };
        if let Some(n) = n_max {
            info!(n_max = n, "split stage 1: MTP drafts across the pipe");
        }
        let norm = if role == StageRole::Upstream {
            let path = engine.model_path.as_path();
            let legacy = gguf_has_output_norm(path)?
                && !logical_shard_on_full_weights(model.n_layer_phys(), engine.layer_start(), engine.layer_end());
            if legacy {
                Some(crate::gguf_tensor::read_output_norm_weights(path, usize::try_from(model.n_embd()).unwrap_or(896))?)
            } else {
                None
            }
        } else {
            None
        };
        Ok(Self {
            model,
            ctxs,
            n_max,
            row_budget: aqd_profile::value::<usize>("split_mtp_rows").expect("split_mtp_rows has a default").max(1),
            role,
            slots: (0..slots).map(|_| None).collect(),
            capacity: capacity as usize,
            reserved: 0,
            n_embd_out: usize::try_from(model.n_embd_out()).unwrap_or(896),
            n_embd_inp: usize::try_from(model.n_embd_inp()).unwrap_or(896),
            norm,
            pending_open: VecDeque::new(),
            window: gather_window(),
            trace: aqd_profile::dev_var("AQD_SPLIT_TRACE").map(|v| v == "1").unwrap_or(false),
            hist: [0; 17],
            batches: 0,
            stub: if role == StageRole::Upstream { crate::stage_stub::stub_mode() } else { None },
        })
        .and_then(|mut s| {
            if role == StageRole::Upstream {
                s.probe_rows()?;
            }
            if let Some(m @ crate::stage_stub::StubMode::Record(_)) = s.stub.clone() {
                s.calibrate(&m)?;
            }
            Ok(s)
        })
    }

    /// Upstream rows are read as h_nextn, which only some model graphs set. Decode one token and read its row, so a
    /// model without one fails here (and its jobs run one context each) instead of shipping a stale buffer.
    fn probe_rows(&mut self) -> Result<()> {
        let mut b = LlamaBatch::new(1, 1);
        b.add(LlamaToken(0), 0, &[0], false).map_err(|e| anyhow::anyhow!("probe add: {e}"))?;
        let decoded = tgt_mut(&mut self.ctxs).decode(&mut b).map_err(|e| anyhow::anyhow!("probe decode: {e}"));
        let read = decoded.and_then(|()| self.read_row(0).map(drop));
        self.clear_seq(0);
        read.context("this model's graph exposes no boundary rows for batched split decode")
    }

    /// Test only (AQD_SPLIT_STUB=record:DIR): real forward time for 1..4 sequences x 1..8 rows each.
    fn calibrate(&mut self, mode: &crate::stage_stub::StubMode) -> Result<()> {
        let n_seq = self.slots.len().min(4);
        let warm: Vec<LlamaToken> = (0..64).map(|i| LlamaToken(1000 + i)).collect();
        let mut table = std::collections::HashMap::new();
        for seqs in 1..=n_seq {
            for rows in 1..=8usize {
                let mut best = f64::MAX;
                for rep in 0..4 {
                    // fresh 64-token prefix each time: a hybrid model cannot rewind its recurrent state by seq_rm
                    for s in 0..seqs as i32 {
                        self.clear_seq(s);
                        let mut b = LlamaBatch::new(warm.len(), 1);
                        for (i, t) in warm.iter().enumerate() {
                            b.add(*t, i as i32, &[s], false).map_err(|e| anyhow::anyhow!("calibrate add: {e}"))?;
                        }
                        tgt_mut(&mut self.ctxs).decode(&mut b).map_err(|e| anyhow::anyhow!("calibrate warm: {e}"))?;
                    }
                    let _ = tgt(&self.ctxs).embeddings_nextn_ith(0, self.n_embd_out);
                    let mut b = LlamaBatch::new(seqs * rows, 1);
                    for s in 0..seqs as i32 {
                        for r in 0..rows {
                            b.add(LlamaToken(2000 + r as i32), 64 + r as i32, &[s], false)
                                .map_err(|e| anyhow::anyhow!("calibrate add: {e}"))?;
                        }
                    }
                    let t0 = Instant::now();
                    tgt_mut(&mut self.ctxs).decode(&mut b).map_err(|e| anyhow::anyhow!("calibrate decode: {e}"))?;
                    let _ = tgt(&self.ctxs).embeddings_nextn_ith((seqs * rows - 1) as i32, self.n_embd_out); // synchronise
                    let dt = t0.elapsed().as_secs_f64();
                    if rep > 0 {
                        best = best.min(dt);
                    }
                }
                table.insert((seqs, rows), best);
            }
        }
        for s in 0..n_seq as i32 {
            self.clear_seq(s);
        }
        info!(entries = table.len(), one = table.get(&(1, 1)).copied().unwrap_or(0.0) * 1e3,
              "split stub: calibrated stage-0 batch times (ms for 1x1)");
        crate::stage_stub::Timing::save(mode, &table)
    }

    fn run(&mut self, rx: Receiver<Cmd>) {
        let mut decodes: Vec<Cmd> = Vec::new();
        let mut others: VecDeque<Cmd> = VecDeque::new();
        loop {
            if decodes.is_empty() && others.is_empty() {
                match rx.recv() {
                    Ok(cmd) => self.route(cmd, &mut decodes, &mut others),
                    Err(_) => return,
                }
            }
            while let Ok(cmd) = rx.try_recv() {
                self.route(cmd, &mut decodes, &mut others);
            }
            // gather: wait briefly for every decoding sequence's step so one batch serves them all
            if !decodes.is_empty() {
                let deadline = Instant::now() + self.window;
                while decodes.len() < self.decoding_count() {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        break;
                    }
                    match rx.recv_timeout(left) {
                        Ok(cmd) => self.route(cmd, &mut decodes, &mut others),
                        Err(RecvTimeoutError::Timeout) => break,
                        Err(RecvTimeoutError::Disconnected) => return,
                    }
                }
            }
            // one non-decode command (open/close/prefill) per pass, then the decode batch
            if let Some(cmd) = others.pop_front() {
                self.other(cmd);
            }
            if !decodes.is_empty() {
                let batch = std::mem::take(&mut decodes);
                if self.trace {
                    let n = batch.len().min(16);
                    self.hist[n] += 1;
                    self.batches += 1;
                    if self.batches % 256 == 0 {
                        info!(role = ?self.role, decoding = self.decoding_count(), hist = ?&self.hist[1..=self.slots.len()],
                              "split batch sizes (count per rows-in-batch, since start)");
                    }
                }
                self.decode_batch(batch);
            }
        }
    }

    fn route(&mut self, cmd: Cmd, decodes: &mut Vec<Cmd>, others: &mut VecDeque<Cmd>) {
        match cmd {
            Cmd::UpDecode { .. } | Cmd::DownVerify { .. } => decodes.push(cmd),
            Cmd::Close { seq } => self.close(seq), // immediately: frees room for queued opens
            other => others.push_back(other),
        }
    }

    fn decoding_count(&self) -> usize {
        self.slots.iter().filter(|s| s.as_ref().is_some_and(|s| s.decoding)).count()
    }

    fn clear_seq(&mut self, seq: i32) {
        let _ = tgt_mut(&mut self.ctxs).clear_kv_cache_seq(Some(seq as u32), None, None);
        if let Ctxs::Mtp(m) = &mut self.ctxs {
            let _ = m.draft_context_mut().clear_kv_cache_seq(Some(seq as u32), None, None);
            let _ = m.reset(seq);
        }
    }

    /// Draft depth for this round: one depth for every sequence (hybrid models split uneven batches), from the row
    /// budget over the decoding sequences, capped by n_max.
    fn depth(&self) -> usize {
        let n = self.n_max.unwrap_or(0).max(0) as usize;
        (self.row_budget / self.decoding_count().max(1)).saturating_sub(1).min(n)
    }

    /// MTP drafts for (seq, pos0, id_last) requests; the draft KV written past pos0 is dropped again.
    fn draft_for(&mut self, reqs: &[(i32, i32, LlamaToken)], depth: usize) -> Result<Vec<Vec<LlamaToken>>> {
        let Ctxs::Mtp(m) = &mut self.ctxs else {
            return Ok(vec![Vec::new(); reqs.len()]);
        };
        if depth == 0 || reqs.is_empty() {
            return Ok(vec![Vec::new(); reqs.len()]);
        }
        let rq: Vec<llama_cpp_2::speculative::MtpDraftRequest> = reqs
            .iter()
            .map(|(seq, pos0, id)| llama_cpp_2::speculative::MtpDraftRequest { seq_id: *seq, pos0: *pos0, id_last: *id, n_max: depth as i32 })
            .collect();
        let drafts = m.draft(&rq).context("split MTP draft")?;
        for (seq, pos0, _) in reqs {
            m.draft_context_mut()
                .clear_kv_cache_seq(Some(*seq as u32), Some(*pos0 as u32), None)
                .map_err(|e| anyhow::anyhow!("drop MTP draft KV: {e}"))?;
        }
        Ok(drafts)
    }

    /// Feed the MTP state the token view of the batch just decoded on the target (same rows, positions, outputs).
    fn mtp_process(&mut self, rows: &[(i32, LlamaToken, i32, bool)]) -> Result<()> {
        let Ctxs::Mtp(m) = &mut self.ctxs else { return Ok(()) };
        let mut b = LlamaBatch::new(rows.len().max(1), 1);
        for (seq, t, pos, out) in rows {
            b.add(*t, *pos, &[*seq], *out).map_err(|e| anyhow::anyhow!("MTP token view add: {e}"))?;
        }
        m.process(&b).context("split MTP process")
    }

    fn close(&mut self, seq: i32) {
        if let Some(slot) = self.slots.get_mut(seq as usize).and_then(Option::take) {
            self.reserved = self.reserved.saturating_sub(slot.reserve);
        }
        self.clear_seq(seq);
        self.admit();
    }

    fn admit(&mut self) {
        while let Some((reserve, _, _)) = self.pending_open.front() {
            let reserve = *reserve;
            let Some(seq) = self.slots.iter().position(Option::is_none) else { return };
            if self.reserved > 0 && self.reserved + reserve > self.capacity {
                return;
            }
            let (_, sampling, reply) = self.pending_open.pop_front().expect("front");
            self.clear_seq(seq as i32);
            let sampler = sampling.as_ref().map(|s| build_sampler(self.model, s));
            self.reserved += reserve;
            self.slots[seq] = Some(Slot { reserve, sampler, decoding: false, prompt: Vec::new() });
            if reply.send(Ok(seq as i32)).is_err() {
                self.close(seq as i32);
            }
        }
    }

    fn other(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Open { reserve, sampling, reply } => {
                self.pending_open.push_back((reserve.min(self.capacity), sampling, reply));
                self.admit();
            }
            Cmd::UpPrefill { seq, tokens, chunk_start, total, final_chunk, reply } => {
                let _ = reply.send(self.up_prefill(seq, &tokens, chunk_start, total, final_chunk));
            }
            Cmd::DownPrefill { seq, handoff, reply } => {
                let _ = reply.send(self.down_prefill(seq, &handoff));
            }
            Cmd::Close { seq } => self.close(seq),
            Cmd::UpDecode { .. } | Cmd::DownVerify { .. } => unreachable!("decode routed to the batch"),
        }
    }

    fn read_row(&self, i: i32) -> Result<Vec<f32>> {
        let mut row = tgt(&self.ctxs)
            .embeddings_nextn_ith(i, self.n_embd_out)
            .map_err(|e| anyhow::anyhow!("h_nextn row {i}: {e}"))?
            .to_vec();
        if let Some((w, eps)) = self.norm.as_ref() {
            crate::engine::inverse_rms_norm_row(&mut row, w, *eps);
        }
        Ok(row)
    }

    fn trim_seq_from(&mut self, seq: i32, pos: i32) -> Result<()> {
        if tgt_mut(&mut self.ctxs).kv_cache_seq_pos_max(seq) >= pos {
            tgt_mut(&mut self.ctxs)
                .clear_kv_cache_seq(Some(seq as u32), Some(pos.max(0) as u32), None)
                .map_err(|e| anyhow::anyhow!("seq_rm({seq}, {pos}): {e}"))?;
            anyhow::ensure!(tgt_mut(&mut self.ctxs).kv_cache_seq_pos_max(seq) < pos, "cannot trim seq {seq} below {pos}");
        }
        Ok(())
    }

    fn up_prefill(&mut self, seq: i32, tokens: &[LlamaToken], chunk_start: u32, total: u32, final_chunk: bool) -> Result<PrefillHandoff> {
        anyhow::ensure!(self.role == StageRole::Upstream && !tokens.is_empty(), "bad upstream prefill");
        let t_call = Instant::now();
        let upto = {
            let slot = self.slots.get_mut(seq as usize).and_then(Option::as_mut).context("closed sequence")?;
            slot.prompt.truncate(chunk_start as usize);
            slot.prompt.extend(tokens.iter().map(|t| t.0 as u32));
            crate::stage_stub::prompt_hash(&slot.prompt)
        };
        if let Some(m @ crate::stage_stub::StubMode::Replay(_)) = self.stub.as_ref() {
            return crate::stage_stub::replay_prefill(m, &upto, chunk_start, t_call);
        }
        let out = self.up_prefill_real(seq, tokens, chunk_start, total, final_chunk)?;
        if let Some(m @ crate::stage_stub::StubMode::Record(_)) = self.stub.as_ref() {
            crate::stage_stub::record_prefill(m, &upto, &out, t_call.elapsed().as_secs_f64())?;
        }
        Ok(out)
    }

    fn up_prefill_real(&mut self, seq: i32, tokens: &[LlamaToken], chunk_start: u32, total: u32, final_chunk: bool) -> Result<PrefillHandoff> {
        self.trim_seq_from(seq, chunk_start as i32)?;
        let mut batch = LlamaBatch::new(tokens.len(), 1);
        for (i, t) in tokens.iter().enumerate() {
            batch
                .add(*t, chunk_start as i32 + i as i32, &[seq], false)
                .map_err(|e| anyhow::anyhow!("upstream prefill add: {e}"))?;
        }
        tgt_mut(&mut self.ctxs).decode(&mut batch).map_err(|e| anyhow::anyhow!("upstream prefill decode at {chunk_start}: {e}"))?;
        let mut hiddens = Vec::with_capacity(tokens.len() * self.n_embd_out);
        for i in 0..tokens.len() {
            hiddens.extend_from_slice(&self.read_row(i as i32)?);
        }
        let mut flags = FLAG_PREFILL_CHUNK;
        if final_chunk {
            flags |= FLAG_PREFILL_FINAL;
        }
        Ok(PrefillHandoff {
            seq_len: total,
            hidden_dim: self.n_embd_out as u32,
            hiddens,
            kv_state: Vec::new(),
            prompt_tokens: tokens.iter().map(|t| t.0 as u32).collect(),
            flags,
            chunk_start,
            chunk_len: tokens.len() as u32,
            wire_dtype: HandoffWireDtype::F32,
        })
    }

    fn sample(&mut self, seq: i32, idx: i32) -> Result<Sampled> {
        let model = self.model;
        let slot = self.slots.get_mut(seq as usize).and_then(Option::as_mut).context("closed sequence")?;
        let sampler = slot.sampler.as_mut().context("downstream sequence without sampler")?;
        let token = sampler.sample(tgt(&self.ctxs), idx);
        if model.is_eog_token(token) {
            return Ok(None);
        }
        sampler.accept(token);
        Ok(Some(token))
    }

    fn down_prefill(&mut self, seq: i32, h: &PrefillHandoff) -> Result<Option<DownOut>> {
        anyhow::ensure!(self.role == StageRole::Downstream, "bad downstream prefill");
        let n = h.chunk_len as usize;
        anyhow::ensure!(n > 0 && h.hiddens.len() == n * self.n_embd_inp, "chunk hidden size mismatch");
        self.trim_seq_from(seq, h.chunk_start as i32)?;
        let mut embd = EmbdBatch::new(self.model, n, self.n_embd_inp);
        let mut view = Vec::with_capacity(n);
        for i in 0..n {
            let row = &h.hiddens[i * self.n_embd_inp..(i + 1) * self.n_embd_inp];
            let pos = h.chunk_start as i32 + i as i32;
            let out = h.is_prefill_final() && i + 1 == n;
            embd.add_seq(row, pos, seq, out).context("add prefill embedding")?;
            if let Some(t) = h.prompt_tokens.get(i) {
                view.push((seq, LlamaToken(*t as i32), pos, out));
            }
        }
        let mut batch = into_llama_batch(embd)?;
        tgt_mut(&mut self.ctxs).decode(&mut batch).map_err(|e| anyhow::anyhow!("inject prefill chunk at {}: {e}", h.chunk_start))?;
        if self.n_max.is_some() {
            anyhow::ensure!(view.len() == n, "MTP prefill needs the chunk's token ids");
            self.mtp_process(&view)?;
            if let Some(slot) = self.slots.get_mut(seq as usize).and_then(Option::as_mut) {
                slot.prompt.truncate(h.chunk_start as usize);
                slot.prompt.extend(h.prompt_tokens.iter().copied());
            }
        }
        if !h.is_prefill_final() {
            return Ok(None);
        }
        // the first token must be sampled now: the next batch overwrites the logits
        let first = self.sample(seq, n as i32 - 1)?;
        if let Some(slot) = self.slots.get_mut(seq as usize).and_then(Option::as_mut) {
            slot.decoding = true;
        }
        let next_pos = h.seq_len as i32;
        let Some(t) = first else {
            return Ok(Some(DownOut { tokens: Vec::new(), eog: true, drafts: Vec::new(), next_pos }));
        };
        let mut drafts = Vec::new();
        if let Ctxs::Mtp(m) = &mut self.ctxs {
            let prompt: Vec<LlamaToken> = self.slots.get(seq as usize).and_then(Option::as_ref)
                .map(|s| s.prompt.iter().map(|t| LlamaToken(*t as i32)).collect()).unwrap_or_default();
            m.begin(seq, &prompt).context("split MTP begin")?;
            let depth = self.depth();
            drafts = self.draft_for(&[(seq, next_pos, t)], depth)?.pop().unwrap_or_default();
        }
        Ok(Some(DownOut { tokens: vec![t], eog: false, drafts, next_pos }))
    }

    fn decode_batch(&mut self, cmds: Vec<Cmd>) {
        let result = match self.role {
            StageRole::Upstream => self.up_decode_batch(cmds),
            StageRole::Downstream => self.down_decode_batch(cmds),
        };
        if let Err(err) = result {
            warn!(%err, "split batch decode failed");
        }
    }

    fn up_decode_batch(&mut self, cmds: Vec<Cmd>) -> Result<()> {
        let mut rows = Vec::new();
        for c in cmds {
            if let Cmd::UpDecode { seq, tokens, pos, reply } = c {
                if let Some(slot) = self.slots.get_mut(seq as usize).and_then(Option::as_mut) {
                    slot.decoding = true;
                }
                if tokens.is_empty() {
                    let _ = reply.send(Err(anyhow::anyhow!("decode request without ids")));
                    continue;
                }
                match self.trim_seq_from(seq, pos) {
                    Ok(()) => rows.push((seq, tokens, pos, reply)),
                    Err(err) => {
                        let _ = reply.send(Err(err));
                    }
                }
            }
        }
        if rows.is_empty() {
            return Ok(());
        }
        let keys: Vec<String> = rows
            .iter()
            .map(|(seq, ..)| {
                self.slots.get(*seq as usize).and_then(Option::as_ref)
                    .map(|s| crate::stage_stub::prompt_hash(&s.prompt)).unwrap_or_default()
            })
            .collect();
        let handoff = |n_embd: usize, tokens: &[LlamaToken], pos: i32, hiddens: Vec<f32>| PrefillHandoff {
            seq_len: pos as u32 + tokens.len() as u32,
            hidden_dim: n_embd as u32,
            hiddens,
            kv_state: Vec::new(),
            prompt_tokens: tokens.iter().map(|t| t.0 as u32).collect(),
            flags: FLAG_DECODE_BOUNDARY,
            chunk_start: pos as u32,
            chunk_len: tokens.len() as u32,
            wire_dtype: HandoffWireDtype::F32,
        };
        if let Some(m @ crate::stage_stub::StubMode::Replay(_)) = self.stub.as_ref() {
            let t0 = Instant::now();
            let per = rows.iter().map(|r| r.1.len()).max().unwrap_or(1);
            let secs = crate::stage_stub::timing(m).secs(rows.len(), per);
            let outs: Vec<Result<Vec<f32>>> = rows
                .iter()
                .zip(&keys)
                .map(|((_, tokens, pos, _), k)| {
                    let mut h = Vec::new();
                    for i in 0..tokens.len() {
                        h.extend(crate::stage_stub::replay_row(m, k, (*pos + i as i32) as u32)?);
                    }
                    Ok(h)
                })
                .collect();
            crate::stage_stub::wait_until(t0, secs);
            for ((_, tokens, pos, reply), h) in rows.into_iter().zip(outs) {
                let _ = reply.send(h.map(|h| handoff(self.n_embd_out, &tokens, pos, h)));
            }
            return Ok(());
        }
        let total: usize = rows.iter().map(|r| r.1.len()).sum();
        let mut batch = LlamaBatch::new(total, 1);
        for (seq, tokens, pos, _) in &rows {
            for (i, t) in tokens.iter().enumerate() {
                batch.add(*t, pos + i as i32, &[*seq], false).map_err(|e| anyhow::anyhow!("upstream decode add: {e}"))?;
            }
        }
        if let Err(e) = tgt_mut(&mut self.ctxs).decode(&mut batch) {
            let msg = format!("upstream batched decode: {e}");
            for (_, _, _, reply) in rows {
                let _ = reply.send(Err(anyhow::anyhow!(msg.clone())));
            }
            anyhow::bail!(msg);
        }
        let mut idx = 0i32;
        for (k, (_, tokens, pos, reply)) in rows.into_iter().enumerate() {
            let mut h = Vec::with_capacity(tokens.len() * self.n_embd_out);
            let mut err = None;
            for i in 0..tokens.len() {
                match self.read_row(idx) {
                    Ok(row) => {
                        if let Some(m @ crate::stage_stub::StubMode::Record(_)) = self.stub.as_ref() {
                            let _ = crate::stage_stub::record_row(m, &keys[k], (pos + i as i32) as u32, &row);
                        }
                        h.extend(row);
                    }
                    Err(e) => err = Some(e),
                }
                idx += 1;
            }
            let _ = reply.send(match err {
                Some(e) => Err(e),
                None => Ok(handoff(self.n_embd_out, &tokens, pos, h)),
            });
        }
        Ok(())
    }

    fn down_decode_batch(&mut self, cmds: Vec<Cmd>) -> Result<()> {
        let mut jobs = Vec::new();
        for c in cmds {
            if let Cmd::DownVerify { seq, rows, ids, pos, reply } = c {
                if ids.is_empty() || rows.len() != ids.len() * self.n_embd_inp {
                    let _ = reply.send(Err(anyhow::anyhow!("verify rows do not match ids")));
                    continue;
                }
                match self.trim_seq_from(seq, pos) {
                    Ok(()) => jobs.push((seq, rows, ids, pos, reply)),
                    Err(err) => {
                        let _ = reply.send(Err(err));
                    }
                }
            }
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let total: usize = jobs.iter().map(|j| j.2.len()).sum();
        let mut embd = EmbdBatch::new(self.model, total, self.n_embd_inp);
        let mut view = Vec::with_capacity(total);
        for (seq, rows, ids, pos, _) in &jobs {
            for (i, id) in ids.iter().enumerate() {
                let p = pos + i as i32;
                embd.add_seq(&rows[i * self.n_embd_inp..(i + 1) * self.n_embd_inp], p, *seq, true)
                    .context("add boundary embedding")?;
                view.push((*seq, *id, p, true));
            }
        }
        let mut batch = into_llama_batch(embd)?;
        if let Err(e) = tgt_mut(&mut self.ctxs).decode(&mut batch) {
            let msg = format!("downstream batched decode: {e}");
            for (.., reply) in jobs {
                let _ = reply.send(Err(anyhow::anyhow!(msg.clone())));
            }
            anyhow::bail!(msg);
        }
        self.mtp_process(&view)?;
        // sample and match per sequence; roll back rejected rows; accept
        let mut outs: Vec<(i32, DownOut, Sender<Result<DownOut>>)> = Vec::new();
        let mut next_drafts = Vec::new();
        let mut row0 = 0i32;
        for (seq, _, ids, pos, reply) in jobs {
            let k = ids.len() - 1;
            let mut out = DownOut::default();
            let mut n_acc = 0usize;
            let mut err = None;
            for i in 0..=k {
                match self.sample(seq, row0 + i as i32) {
                    Ok(None) => {
                        out.eog = true;
                        break;
                    }
                    Ok(Some(t)) => {
                        out.tokens.push(t);
                        if i < k && t == ids[i + 1] {
                            n_acc += 1;
                            continue;
                        }
                        break;
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            row0 += ids.len() as i32;
            if let Some(e) = err {
                let _ = reply.send(Err(e));
                continue;
            }
            let keep_end = pos + 1 + n_acc as i32;
            if n_acc < k {
                self.trim_seq_from(seq, keep_end)?;
                if let Ctxs::Mtp(m) = &mut self.ctxs {
                    m.draft_context_mut()
                        .clear_kv_cache_seq(Some(seq as u32), Some(keep_end as u32), None)
                        .map_err(|e| anyhow::anyhow!("trim MTP KV: {e}"))?;
                }
            }
            if k > 0 {
                if let Ctxs::Mtp(m) = &mut self.ctxs {
                    m.accept(seq, u16::try_from(n_acc).unwrap_or(u16::MAX)).context("split MTP accept")?;
                }
            }
            out.next_pos = keep_end;
            if !out.eog {
                if let Some(last) = out.tokens.last().copied() {
                    next_drafts.push((seq, keep_end, last));
                }
            }
            outs.push((seq, out, reply));
        }
        let depth = self.depth();
        let drafts = self.draft_for(&next_drafts, depth)?;
        for ((seq, ..), d) in next_drafts.iter().zip(drafts) {
            if let Some((_, o, _)) = outs.iter_mut().find(|(s, ..)| s == seq) {
                o.drafts = d;
            }
        }
        for (_, o, reply) in outs {
            let _ = reply.send(Ok(o));
        }
        Ok(())
    }
}
