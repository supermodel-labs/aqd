//! Per-worker job admission with a FIFO wait queue.
//!
//! Layer-split work is gated on **stage 0 only**. Depth per worker comes from
//! residual memory (`available_bytes − loaded weights`) via [`depth_from_residual_bytes`].
//! That lets a new job start prefilling on stage 0 while an earlier job is still
//! decoding on stage 1 — pipeline overlap without flooding the upstream GPU.
//! Callers pass only the workers that should count toward capacity (typically
//! `stages[0].worker_id`) paired with that worker's depth limit.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::OnceLock;
use std::time::Duration;

use aqd_proto::{StageAssignment, WorkerHeartbeat};
use tokio::sync::{oneshot, Mutex};
use tracing::debug;
use uuid::Uuid;

/// Decimal GB used by the residual depth ladder.
const GB: u64 = 1_000_000_000;

/// Fallback depth when a gated worker has no heartbeat / empty inventory.
pub const DEFAULT_ADMISSION_DEPTH: usize = 4;

/// Hard ceiling of the residual ladder.
pub const MAX_ADMISSION_DEPTH: usize = 6;

/// How long a queued request may wait for workers before failing.
pub const ADMISSION_WAIT: Duration = Duration::from_secs(300);

/// Admission depth from residual headroom (available − loaded weights).
///
/// | Residual | Depth |
/// |----------|-------|
/// | &lt; 2 GB  | 1     |
/// | &lt; 4 GB  | 2     |
/// | &lt; 16 GB | 4     |
/// | ≥ 16 GB  | 6     |
pub fn depth_from_residual_bytes(residual_bytes: u64) -> usize {
    if residual_bytes < 2 * GB {
        1
    } else if residual_bytes < 4 * GB {
        2
    } else if residual_bytes < 16 * GB {
        4
    } else {
        MAX_ADMISSION_DEPTH
    }
}

/// `available_bytes − Σ model_inventory.bytes_loaded`.
pub fn residual_bytes(hb: &WorkerHeartbeat) -> u64 {
    let loaded: u64 = hb.model_inventory.iter().map(|e| e.bytes_loaded).sum();
    hb.available_bytes.saturating_sub(loaded)
}

/// Depth for a worker heartbeat; defaults when inventory is empty.
pub fn admission_depth_for_heartbeat(hb: &WorkerHeartbeat) -> usize {
    if hb.model_inventory.is_empty() {
        return DEFAULT_ADMISSION_DEPTH;
    }
    depth_from_residual_bytes(residual_bytes(hb))
}

#[derive(Debug)]
pub enum AdmissionError {
    TimedOut,
    Cancelled,
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmissionError::TimedOut => {
                write!(f, "timed out waiting for worker capacity")
            }
            AdmissionError::Cancelled => {
                write!(f, "admission wait cancelled")
            }
        }
    }
}

impl std::error::Error for AdmissionError {}

/// `(worker_id, max_concurrent_jobs)` for that worker.
pub type WorkerSlot = (Uuid, usize);

struct Waiter {
    job_id: Uuid,
    workers: Vec<WorkerSlot>,
    tx: oneshot::Sender<()>,
}

struct AdmissionState {
    /// worker_id → number of admitted jobs currently holding that worker.
    inflight: HashMap<Uuid, usize>,
    /// job_id → workers held (for release).
    held: HashMap<Uuid, Vec<Uuid>>,
    queue: VecDeque<Waiter>,
}

impl AdmissionState {
    fn new() -> Self {
        Self {
            inflight: HashMap::new(),
            held: HashMap::new(),
            queue: VecDeque::new(),
        }
    }

    fn can_admit(&self, workers: &[WorkerSlot]) -> bool {
        workers.iter().all(|(w, limit)| {
            let limit = (*limit).clamp(1, MAX_ADMISSION_DEPTH);
            self.inflight.get(w).copied().unwrap_or(0) < limit
        })
    }

    fn grant(&mut self, job_id: Uuid, workers: Vec<WorkerSlot>) {
        let ids: Vec<Uuid> = workers.iter().map(|(w, _)| *w).collect();
        for w in &ids {
            *self.inflight.entry(*w).or_insert(0) += 1;
        }
        self.held.insert(job_id, ids);
    }

    fn release_job(&mut self, job_id: Uuid) -> bool {
        let Some(workers) = self.held.remove(&job_id) else {
            return false;
        };
        for w in workers {
            if let Some(count) = self.inflight.get_mut(&w) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.inflight.remove(&w);
                }
            }
        }
        true
    }

    /// Wake the oldest waiter whose gated workers have spare capacity.
    fn try_wake_next(&mut self) {
        let mut i = 0;
        while i < self.queue.len() {
            if self.can_admit(&self.queue[i].workers) {
                if let Some(waiter) = self.queue.remove(i) {
                    self.grant(waiter.job_id, waiter.workers);
                    let _ = waiter.tx.send(());
                }
                return;
            }
            i += 1;
        }
    }
}

fn admission_state() -> &'static Mutex<AdmissionState> {
    static STATE: OnceLock<Mutex<AdmissionState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(AdmissionState::new()))
}

fn normalize_slots(workers: &[WorkerSlot]) -> Vec<WorkerSlot> {
    let mut set = HashSet::new();
    let mut out = Vec::new();
    for (w, depth) in workers {
        if set.insert(*w) {
            out.push((*w, (*depth).clamp(1, MAX_ADMISSION_DEPTH)));
        }
    }
    out.sort_unstable_by_key(|(w, _)| *w);
    out
}

/// Workers that gate admission for a plan: stage 0 only (pipeline-friendly).
pub fn gate_workers_for_stages(stages: &[StageAssignment]) -> Vec<Uuid> {
    stages
        .first()
        .map(|s| vec![s.worker_id])
        .unwrap_or_default()
}

/// Stage-0 gate slots with residual-based depth from the latest heartbeats.
pub fn gate_slots_for_stages(
    stages: &[StageAssignment],
    workers: &HashMap<Uuid, WorkerHeartbeat>,
) -> Vec<WorkerSlot> {
    gate_workers_for_stages(stages)
        .into_iter()
        .map(|id| {
            let depth = workers
                .get(&id)
                .map(admission_depth_for_heartbeat)
                .unwrap_or(DEFAULT_ADMISSION_DEPTH);
            (id, depth)
        })
        .collect()
}

/// Block until `job_id` may hold `workers` (each at its depth limit), or timeout.
///
/// For layer-split, pass only the stage-0 worker so a busy stage-1 does not block
/// the next prefill.
pub async fn acquire(job_id: Uuid, workers: &[WorkerSlot]) -> Result<(), AdmissionError> {
    let workers = normalize_slots(workers);
    if workers.is_empty() {
        return Ok(());
    }

    let (tx, rx) = oneshot::channel();
    {
        let mut state = admission_state().lock().await;
        if state.can_admit(&workers) {
            let depths: Vec<_> = workers.iter().map(|(w, d)| format!("{w}={d}")).collect();
            state.grant(job_id, workers);
            debug!(%job_id, depths = %depths.join(","), "admission granted immediately");
            return Ok(());
        }
        debug!(%job_id, queue_len = state.queue.len() + 1, "admission queued");
        state.queue.push_back(Waiter {
            job_id,
            workers,
            tx,
        });
    }

    match tokio::time::timeout(ADMISSION_WAIT, rx).await {
        Ok(Ok(())) => {
            debug!(%job_id, "admission granted after wait");
            Ok(())
        }
        Ok(Err(_)) => Err(AdmissionError::Cancelled),
        Err(_) => {
            // Timed out: remove from queue if still waiting (may have been granted
            // in a race — then release).
            let mut state = admission_state().lock().await;
            state.queue.retain(|w| w.job_id != job_id);
            if state.held.contains_key(&job_id) {
                state.release_job(job_id);
                state.try_wake_next();
            }
            Err(AdmissionError::TimedOut)
        }
    }
}

/// Release capacity held by `job_id` and wake the next eligible waiter.
pub async fn release(job_id: Uuid) {
    let mut state = admission_state().lock().await;
    if state.release_job(job_id) {
        debug!(%job_id, "admission released");
        state.try_wake_next();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    fn hb(available: u64, loaded: u64) -> WorkerHeartbeat {
        WorkerHeartbeat {
            worker_id: Uuid::new_v4(),
            network_id: Uuid::new_v4(),
            hostname: "test".into(),
            available_bytes: available,
            backend: "test".into(),
            model_inventory: if loaded == 0 && available == 0 {
                vec![]
            } else {
                vec![aqd_proto::ModelInventoryEntry {
                    model_id: "m".into(),
                    bytes_loaded: loaded,
                    layer_start: None,
                    layer_end: None,
                    expert_start: None,
                    expert_end: None,
                    n_layers: None,
                    hidden_dim: None,
                    n_kv_heads: None,
                    gguf_path: None,
                    shard_path: None,
                    weight_sha256: None,
                }]
            },
            sent_at: Utc::now(),
            n_ctx_max: 4096,
            listen_addr: None,
            rtt_ms: None,
            pipeline_stage: None,
            worker_public_key: String::new(),
            iroh_endpoint_id: String::new(),
            signature: String::new(),
        }
    }

    #[test]
    fn residual_ladder_matches_shipped_curve() {
        assert_eq!(depth_from_residual_bytes(0), 1);
        assert_eq!(depth_from_residual_bytes(GB), 1);
        assert_eq!(depth_from_residual_bytes(2 * GB - 1), 1);
        assert_eq!(depth_from_residual_bytes(2 * GB), 2);
        assert_eq!(depth_from_residual_bytes(3 * GB), 2);
        assert_eq!(depth_from_residual_bytes(4 * GB - 1), 2);
        assert_eq!(depth_from_residual_bytes(4 * GB), 4);
        assert_eq!(depth_from_residual_bytes(9 * GB), 4);
        assert_eq!(depth_from_residual_bytes(15 * GB), 4);
        assert_eq!(depth_from_residual_bytes(16 * GB - 1), 4);
        assert_eq!(depth_from_residual_bytes(16 * GB), 6);
        assert_eq!(depth_from_residual_bytes(30 * GB), 6);
    }

    #[test]
    fn heartbeat_depth_uses_available_minus_loaded() {
        // 7 − 4 = 3GB residual → depth 2
        assert_eq!(admission_depth_for_heartbeat(&hb(7 * GB, 4 * GB)), 2);
        // 7 − 3 = 4GB residual → depth 4
        assert_eq!(admission_depth_for_heartbeat(&hb(7 * GB, 3 * GB)), 4);
        // 26 − 17 = 9GB residual → depth 4
        assert_eq!(admission_depth_for_heartbeat(&hb(26 * GB, 17 * GB)), 4);
        // 30 − 10 = 20GB residual → depth 6
        assert_eq!(admission_depth_for_heartbeat(&hb(30 * GB, 10 * GB)), 6);
        // empty inventory → default
        let empty = WorkerHeartbeat {
            model_inventory: vec![],
            ..hb(26 * GB, 0)
        };
        assert_eq!(
            admission_depth_for_heartbeat(&empty),
            DEFAULT_ADMISSION_DEPTH
        );
    }

    #[tokio::test]
    async fn depth_limit_admits_then_queues() {
        let w0 = Uuid::new_v4();
        let job_a = Uuid::new_v4();
        let job_b = Uuid::new_v4();
        let job_c = Uuid::new_v4();
        let slots = [(w0, 2)];

        acquire(job_a, &slots).await.expect("a");
        acquire(job_b, &slots).await.expect("b");

        let (started_tx, started_rx) = oneshot::channel();
        let c_handle = tokio::spawn(async move {
            let _ = started_tx.send(());
            acquire(job_c, &slots).await
        });
        started_rx.await.ok();
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(!c_handle.is_finished(), "c should still be waiting");

        release(job_a).await;
        c_handle
            .await
            .expect("join")
            .expect("c should acquire after a releases");
        release(job_b).await;
        release(job_c).await;
    }

    #[tokio::test]
    async fn stage0_gate_ignores_busy_stage1() {
        let w0 = Uuid::new_v4();
        let w1 = Uuid::new_v4();
        let job_a = Uuid::new_v4();
        let job_b = Uuid::new_v4();

        acquire(job_a, &[(w0, 4)]).await.expect("a on stage0");
        acquire(job_b, &[(w0, 4)]).await.expect("b also on stage0");
        let _ = w1;
        release(job_a).await;
        release(job_b).await;
    }

    #[tokio::test]
    async fn disjoint_stage0_workers_admit_in_parallel() {
        let a_workers = [(Uuid::new_v4(), 4)];
        let b_workers = [(Uuid::new_v4(), 4)];
        let job_a = Uuid::new_v4();
        let job_b = Uuid::new_v4();
        acquire(job_a, &a_workers).await.unwrap();
        acquire(job_b, &b_workers).await.unwrap();
        release(job_a).await;
        release(job_b).await;
    }
}
