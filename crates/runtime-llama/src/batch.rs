//! Batched decode for several concurrent generations on one worker, with native MTP when the model has it.
//!
//! Without MTP each round decodes one row per decoding slot in one forward (no draft context). With MTP:
//! one scheduler thread owns a shared target context and MTP draft context with one sequence id per slot
//! (unified KV, sized like a single request's context). Each round drafts for every decoding slot in one
//! batched draft pass, verifies all slots' `[id_last, d1..dk]` rows in one target decode, then samples,
//! rolls back and accepts per slot exactly like the single-sequence loop in `mtp.rs`. New requests prefill one
//! 512-token chunk per round between decode rounds. Request threads receive token ids over a channel and do
//! their own detokenising, parsing and streaming; dropping the receiver cancels the slot.
//!
//! On by default (4 slots) on single-node GGUF workers (not with a separate draft GGUF); the `llama_batch` setting
//! sets the slot count, 1 (or 0) turns batching off (one generation at a time on the single-request path).

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::sync::mpsc;
use std::sync::Arc;

use anyhow::{Context, Result};
use aqd_proto::SamplingParams;
use llama_cpp_2::context::params::LlamaContextType;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::{MtpDraftRequest, MtpMulti};
use llama_cpp_2::token::LlamaToken;
use tracing::{info, warn};

use crate::backend::shared_backend;
use crate::engine::LlamaEngine;
use crate::sampling::build_sampler;

const PREFILL_CHUNK: usize = 512;

pub(crate) enum BatchEvent {
    Prefill(u32, u32),
    Token(LlamaToken),
    Done,
    Error(String),
}

pub(crate) struct BatchJob {
    pub prompt: Vec<LlamaToken>,
    pub limit: usize,
    pub sampling: SamplingParams,
    pub events: mpsc::Sender<BatchEvent>,
}

/// Handle to the scheduler thread (cheap to share; submitting never blocks).
pub struct MtpBatcher {
    tx: mpsc::Sender<BatchJob>,
    pub n_slots: u32,
}

/// Default slot count: on M5 Pro, 4 concurrent requests on Qwen3.8-27B go from 19.6 to 46 tok/s aggregate.
/// Batch slots: the `llama_batch` setting (< 2 = batching off).
pub fn batch_slots_from_env() -> Option<u32> {
    let n: u32 = aqd_profile::value("llama_batch").expect("llama_batch has a default");
    (n >= 2).then(|| n.min(16))
}

impl MtpBatcher {
    /// `n_max`: the MTP draft window, or `None` for a model without MTP (plain batched decode).
    pub fn spawn(engine: Arc<LlamaEngine>, n_slots: u32, n_max: Option<i32>) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<BatchJob>();
        let (ready_tx, ready_rx) = mpsc::channel::<Result<()>>();
        std::thread::Builder::new()
            .name("aqd-llama-batch".into())
            .spawn(move || {
                let engine = engine;
                let sched = Scheduler::new(&engine, n_slots, n_max);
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
            .context("spawn batch scheduler")?;
        ready_rx.recv().context("batch scheduler died during init")??;
        match n_max {
            Some(n_max) => info!(n_slots, n_max, "batched MTP decode enabled"),
            None => info!(n_slots, "batched decode enabled (no MTP)"),
        }
        Ok(Self { tx, n_slots })
    }

    pub(crate) fn submit(&self, job: BatchJob) -> Result<()> {
        self.tx
            .send(job)
            .map_err(|_| anyhow::anyhow!("batch scheduler is not running"))
    }
}

struct Slot {
    job: BatchJob,
    sampler: LlamaSampler,
    order: u64,
    reserve: usize,
    prompt_done: usize,
    decoding: bool,
    id_last: LlamaToken,
    n_past: i32,
    generated: usize,
    gone: bool,
    rounds: u64,
    proposed: u64,
    accepted: u64,
}

impl Slot {
    fn send(&mut self, ev: BatchEvent) {
        if self.job.events.send(ev).is_err() {
            self.gone = true;
        }
    }
}

/// The scheduler's contexts: MTP target + draft, or the target alone for a model without MTP.
enum Contexts<'m> {
    Mtp(MtpMulti<'m>),
    Plain(LlamaContext<'m>),
}

impl<'m> Contexts<'m> {
    fn target(&self) -> &LlamaContext<'m> {
        match self {
            Self::Mtp(m) => m.target_context(),
            Self::Plain(c) => c,
        }
    }

    fn target_mut(&mut self) -> &mut LlamaContext<'m> {
        match self {
            Self::Mtp(m) => m.target_context_mut(),
            Self::Plain(c) => c,
        }
    }

    fn mtp(&mut self) -> Option<&mut MtpMulti<'m>> {
        match self {
            Self::Mtp(m) => Some(m),
            Self::Plain(_) => None,
        }
    }
}

struct Scheduler<'m> {
    model: &'m LlamaModel,
    ctx: Contexts<'m>,
    slots: Vec<Option<Slot>>,
    batch: LlamaBatch<'static>,
    n_max: i32,
    n_ctx: i32,
    capacity: usize,
    reserved: usize,
    next_order: u64,
    /// AQD_MTP_TRACE=1: per-phase wall ms (draft, verify decode, process, sample+rollback) and rows, by active count
    trace: bool,
    tm: [[f64; 6]; 17],
    /// Verify rows per round the depth policy aims for (AQD_LLAMA_BATCH_ROWS, default 8): on M5 Pro a forward
    /// costs about the same for 1-8 rows and steps up at 9 and 17, so with k active slots each drafts
    /// budget / k - 1 tokens (capped at n_max; 0 = plain batched decode).
    row_budget: usize,
}

impl<'m> Scheduler<'m> {
    fn new(engine: &'m LlamaEngine, n_slots: u32, mtp_n_max: Option<i32>) -> Result<Self> {
        let n_max = mtp_n_max.unwrap_or(0);
        let model = engine.model();
        let n_ctx = engine.n_ctx();
        // Unified KV of one request's size: any single request can still use the whole context; admission keeps
        // the sum of reservations (prompt + max tokens + draft rows) within it.
        let capacity = aqd_profile::value::<u32>("llama_batch_ctx")
            .unwrap_or(n_ctx)
            .max(n_ctx);
        let params = engine
            .ctx_params()
            .clone()
            .with_n_ctx(NonZeroU32::new(capacity))
            .with_n_seq_max(n_slots)
            .with_kv_unified(true)
            .with_n_rs_seq(n_max as u32);
        let backend = shared_backend()?;
        let target = model
            .new_context(backend, params.clone())
            .context("create batched MTP target context")?;
        let ctx = if mtp_n_max.is_some() {
            let draft = model
                .new_context(backend, params.with_context_type(LlamaContextType::Mtp))
                .context("create batched MTP draft context")?;
            Contexts::Mtp(MtpMulti::new(target, draft, n_max, n_slots).context("init batched MTP")?)
        } else {
            Contexts::Plain(target)
        };
        let cap = PREFILL_CHUNK.max(n_slots as usize * (n_max as usize + 1));
        Ok(Self {
            model,
            ctx,
            slots: (0..n_slots).map(|_| None).collect(),
            batch: LlamaBatch::new(cap, 1),
            n_max,
            n_ctx: n_ctx.max(512) as i32,
            capacity: capacity as usize,
            reserved: 0,
            next_order: 0,
            trace: aqd_profile::dev_var("AQD_MTP_TRACE").map(|v| v == "1").unwrap_or(false),
            tm: [[0.0; 6]; 17],
            row_budget: aqd_profile::value::<usize>("llama_batch_rows")
                .expect("llama_batch_rows has a default")
                .max(1),
        })
    }

    fn run(&mut self, rx: mpsc::Receiver<BatchJob>) {
        let mut queue: VecDeque<BatchJob> = VecDeque::new();
        loop {
            if queue.is_empty() && self.slots.iter().all(Option::is_none) {
                self.dump_trace();
                match rx.recv() {
                    Ok(job) => queue.push_back(job),
                    Err(_) => return,
                }
            }
            while let Ok(job) = rx.try_recv() {
                queue.push_back(job);
            }
            self.admit(&mut queue);
            if let Err(err) = self.step() {
                warn!(%err, "batched MTP step failed; failing active requests");
                self.fail_all(&format!("{err:#}"));
            }
        }
    }

    fn dump_trace(&mut self) {
        if !self.trace {
            return;
        }
        for (n, t) in self.tm.iter().enumerate() {
            if t[5] > 0.0 {
                let r = t[5];
                info!(active = n, rounds = r as u64, ms_draft = t[0] / r, ms_verify = t[1] / r, ms_process = t[2] / r,
                      ms_sample = t[3] / r, rows = t[4] / r, "batched MTP round profile (per round)");
            }
        }
        self.tm = [[0.0; 6]; 17];
    }

    fn admit(&mut self, queue: &mut VecDeque<BatchJob>) {
        while let Some(job) = queue.front() {
            let reserve = job.prompt.len() + job.limit + self.n_max as usize + 2;
            let Some(seq) = self.slots.iter().position(Option::is_none) else {
                return;
            };
            // an idle scheduler always admits (the request clamp keeps prompt + max within one context)
            if self.reserved > 0 && self.reserved + reserve > self.capacity {
                return;
            }
            let job = queue.pop_front().expect("front");
            if job.prompt.is_empty() {
                let _ = job.events.send(BatchEvent::Error("empty prompt".into()));
                continue;
            }
            self.clear_seq(seq as i32);
            if let Some(Err(err)) = self.ctx.mtp().map(|m| m.reset(seq as i32)) {
                let _ = job.events.send(BatchEvent::Error(format!("MTP reset: {err}")));
                continue;
            }
            let sampler = build_sampler(self.model, &job.sampling);
            self.reserved += reserve;
            self.slots[seq] = Some(Slot {
                job,
                sampler,
                order: self.next_order,
                reserve,
                prompt_done: 0,
                decoding: false,
                id_last: LlamaToken(0),
                n_past: 0,
                generated: 0,
                gone: false,
                rounds: 0,
                proposed: 0,
                accepted: 0,
            });
            self.next_order += 1;
        }
    }

    fn clear_seq(&mut self, seq: i32) {
        let s = seq as u32;
        let _ = self.ctx.target_mut().clear_kv_cache_seq(Some(s), None, None);
        if let Some(m) = self.ctx.mtp() {
            let _ = m.draft_context_mut().clear_kv_cache_seq(Some(s), None, None);
        }
    }

    fn finish(&mut self, seq: usize, ev: Option<BatchEvent>) {
        if let Some(mut slot) = self.slots[seq].take() {
            if let Some(ev) = ev {
                slot.send(ev);
            }
            self.reserved = self.reserved.saturating_sub(slot.reserve);
            info!(seq, rounds = slot.rounds, proposed = slot.proposed, accepted = slot.accepted,
                  emitted = slot.generated, cancelled = slot.gone, "batched MTP generation done");
        }
        self.clear_seq(seq as i32);
    }

    fn fail_all(&mut self, msg: &str) {
        for seq in 0..self.slots.len() {
            if self.slots[seq].is_some() {
                self.finish(seq, Some(BatchEvent::Error(msg.to_string())));
            }
        }
    }

    fn step(&mut self) -> Result<()> {
        // drop slots whose request went away
        for seq in 0..self.slots.len() {
            if self.slots[seq].as_ref().is_some_and(|s| s.gone) {
                self.finish(seq, None);
            }
        }
        let prefilling = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().filter(|s| !s.decoding).map(|s| (s.order, i)))
            .min();
        if let Some((_, seq)) = prefilling {
            self.prefill_chunk(seq)?;
        }
        let active: Vec<usize> = (0..self.slots.len())
            .filter(|&i| self.slots[i].as_ref().is_some_and(|s| s.decoding && !s.gone))
            .collect();
        if !active.is_empty() {
            self.round(&active)?;
        }
        Ok(())
    }

    fn prefill_chunk(&mut self, seq: usize) -> Result<()> {
        let (start, end, len) = {
            let slot = self.slots[seq].as_ref().expect("slot");
            let len = slot.job.prompt.len();
            let start = slot.prompt_done;
            (start, (start + PREFILL_CHUNK).min(len), len)
        };
        self.batch.clear();
        {
            let slot = self.slots[seq].as_ref().expect("slot");
            for pos in start..end {
                self.batch
                    .add(slot.job.prompt[pos], pos as i32, &[seq as i32], pos + 1 == len)
                    .map_err(|e| anyhow::anyhow!("prefill batch add: {e}"))?;
            }
        }
        self.ctx
            .target_mut()
            .decode(&mut self.batch)
            .map_err(|e| anyhow::anyhow!("batched prefill decode: {e}"))?;
        if let Some(m) = self.ctx.mtp() {
            m.process(&self.batch).context("MTP process prefill")?;
        }
        let slot = self.slots[seq].as_mut().expect("slot");
        slot.prompt_done = end;
        slot.send(BatchEvent::Prefill(end as u32, len as u32));
        if end < len || slot.gone {
            return Ok(());
        }
        if let Contexts::Mtp(m) = &mut self.ctx {
            m.begin(seq as i32, &slot.job.prompt).context("MTP begin")?;
        }
        let t = slot.sampler.sample(self.ctx.target(), (end - start - 1) as i32);
        if self.model.is_eog_token(t) {
            self.finish(seq, Some(BatchEvent::Done));
            return Ok(());
        }
        slot.sampler.accept(t);
        slot.send(BatchEvent::Token(t));
        slot.generated = 1;
        slot.id_last = t;
        slot.n_past = len as i32;
        slot.decoding = true;
        if slot.generated >= slot.job.limit || slot.n_past + 1 >= self.n_ctx {
            self.finish(seq, Some(BatchEvent::Done));
        }
        Ok(())
    }

    fn round(&mut self, active: &[usize]) -> Result<()> {
        let t0 = std::time::Instant::now();
        // One depth for every slot: hybrid (recurrent) models split a batch into equal-tokens-per-sequence
        // ubatches, so unequal row counts (e.g. 3,3,2) cost two forwards. A slot near its token limit still drafts
        // the full depth (rows past the limit are rolled back, never emitted); only the context end trims it.
        let depth = (self.row_budget / active.len()).saturating_sub(1).min(self.n_max as usize);
        let reqs: Vec<MtpDraftRequest> = active
            .iter()
            .map(|&seq| {
                let s = self.slots[seq].as_ref().expect("slot");
                let room = depth.min((self.n_ctx - s.n_past - 1).max(0) as usize);
                MtpDraftRequest { seq_id: seq as i32, pos0: s.n_past, id_last: s.id_last, n_max: room as i32 }
            })
            .collect();
        let drafts = match self.ctx.mtp() {
            Some(m) => {
                let drafts = m.draft(&reqs).context("batched MTP draft")?;
                for r in &reqs {
                    // draft() wrote speculative KV at pos0..; the catch-up process() reuses those cells
                    m.draft_context_mut()
                        .clear_kv_cache_seq(Some(r.seq_id as u32), Some(r.pos0 as u32), None)
                        .map_err(|e| anyhow::anyhow!("drop MTP draft KV: {e}"))?;
                }
                drafts
            }
            None => vec![Vec::new(); reqs.len()],
        };

        let t1 = std::time::Instant::now();
        self.batch.clear();
        let mut row0 = Vec::with_capacity(active.len());
        let mut row = 0i32;
        for (j, r) in reqs.iter().enumerate() {
            row0.push(row);
            self.batch
                .add(r.id_last, r.pos0, &[r.seq_id], true)
                .map_err(|e| anyhow::anyhow!("verify batch add: {e}"))?;
            row += 1;
            for (i, d) in drafts[j].iter().enumerate() {
                self.batch
                    .add(*d, r.pos0 + 1 + i as i32, &[r.seq_id], true)
                    .map_err(|e| anyhow::anyhow!("verify batch add: {e}"))?;
                row += 1;
            }
        }
        self.ctx
            .target_mut()
            .decode(&mut self.batch)
            .map_err(|e| anyhow::anyhow!("batched verify decode: {e}"))?;
        if self.trace {
            let _ = self.ctx.target().get_logits_ith(0);
        }
        let t2 = std::time::Instant::now();
        if let Some(m) = self.ctx.mtp() {
            m.process(&self.batch).context("MTP process verify")?;
        }
        let t3 = std::time::Instant::now();

        let mut done: Vec<usize> = Vec::new();
        for (j, &seq) in active.iter().enumerate() {
            let k = drafts[j].len();
            let slot = self.slots[seq].as_mut().expect("slot");
            let mut n_acc = 0usize;
            let mut next = None;
            let mut stop = false;
            for i in 0..=k {
                let t = slot.sampler.sample(self.ctx.target(), row0[j] + i as i32);
                slot.sampler.accept(t);
                if self.model.is_eog_token(t) {
                    stop = true;
                    break;
                }
                if i < k && t == drafts[j][i] {
                    n_acc += 1;
                    slot.send(BatchEvent::Token(t));
                    slot.generated += 1;
                    if slot.generated >= slot.job.limit {
                        stop = true;
                        break;
                    }
                    continue;
                }
                next = Some(t);
                break;
            }
            let keep_end = slot.n_past + 1 + n_acc as i32;
            slot.rounds += 1;
            slot.proposed += k as u64;
            slot.accepted += n_acc as u64;
            slot.n_past = keep_end;
            if n_acc < k {
                let ctx = self.ctx.target_mut();
                let ok = ctx
                    .clear_kv_cache_seq(Some(seq as u32), Some(keep_end as u32), None)
                    .map_err(|e| anyhow::anyhow!("seq_rm from {keep_end}: {e}"))?;
                let max = ctx.kv_cache_seq_pos_max(seq as i32);
                anyhow::ensure!(ok && max < keep_end, "roll back seq {seq} from {keep_end} failed (pos_max {max})");
                if let Some(m) = self.ctx.mtp() {
                    m.draft_context_mut()
                        .clear_kv_cache_seq(Some(seq as u32), Some(keep_end as u32), None)
                        .map_err(|e| anyhow::anyhow!("trim MTP KV: {e}"))?;
                }
            }
            if k > 0 {
                if let Some(m) = self.ctx.mtp() {
                    m.accept(seq as i32, u16::try_from(n_acc).unwrap_or(u16::MAX))
                        .context("MTP accept")?;
                }
            }
            let slot = self.slots[seq].as_mut().expect("slot");
            match (stop, next) {
                (false, Some(t)) => {
                    slot.send(BatchEvent::Token(t));
                    slot.generated += 1;
                    slot.id_last = t;
                    if slot.generated >= slot.job.limit || slot.n_past + 1 >= self.n_ctx {
                        done.push(seq);
                    }
                }
                _ => done.push(seq),
            }
        }
        if self.trace {
            let t4 = std::time::Instant::now();
            let ms = |a: std::time::Instant, b: std::time::Instant| b.duration_since(a).as_secs_f64() * 1e3;
            let t = &mut self.tm[active.len().min(16)];
            t[0] += ms(t0, t1);
            t[1] += ms(t1, t2);
            t[2] += ms(t2, t3);
            t[3] += ms(t3, t4);
            t[4] += f64::from(row);
            t[5] += 1.0;
        }
        for seq in done {
            self.finish(seq, Some(BatchEvent::Done));
        }
        Ok(())
    }
}

/// Request side: submit the prompt, then stream the scheduler's tokens through `on_token`.
pub(crate) fn run_batched(
    batcher: &MtpBatcher,
    prompt: &[LlamaToken],
    limit: usize,
    sampling: &SamplingParams,
    on_token: &mut dyn FnMut(LlamaToken) -> Result<()>,
    on_prefill_progress: &mut Option<&mut dyn FnMut(u32, u32) -> Result<()>>,
) -> Result<()> {
    let (tx, rx) = mpsc::channel();
    batcher.submit(BatchJob { prompt: prompt.to_vec(), limit: limit.max(1), sampling: *sampling, events: tx })?;
    for ev in rx {
        match ev {
            BatchEvent::Prefill(done, total) => {
                if let Some(cb) = on_prefill_progress.as_deref_mut() {
                    cb(done, total)?;
                }
            }
            BatchEvent::Token(t) => on_token(t)?,
            BatchEvent::Done => return Ok(()),
            BatchEvent::Error(msg) => anyhow::bail!("batched decode: {msg}"),
        }
    }
    anyhow::bail!("batch scheduler stopped before the generation finished")
}
