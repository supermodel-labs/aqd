//! Background sweeps for idle stalls and stale-worker in-flight jobs.

use std::time::Instant;

use uuid::Uuid;

use std::collections::HashSet;

use crate::job_activity::{
    active_job_snapshots, has_recent_worker_activity, idle_stall_reason, JOB_WATCHDOG_INTERVAL,
};
use crate::scheduler;
use crate::workers;

use crate::SharedState;

pub async fn run_job_health_pass(state: &SharedState) {
    let now = Instant::now();
    let mut stalled = Vec::new();

    let active_ids: HashSet<Uuid> = state.read().await.active_jobs.keys().copied().collect();
    let snapshots = active_job_snapshots(&active_ids).await;

    for (job_id, act) in &snapshots {
        if let Some(reason) = idle_stall_reason(act, now) {
            stalled.push((*job_id, reason.to_string()));
        }
    }

    for (job_id, reason) in stalled {
        scheduler::abort_job(state, job_id, reason).await;
    }

    // Workers actively streaming tokens (or making prefill progress) for an
    // in-flight job are alive even if their heartbeats are momentarily delayed
    // behind the token stream. Genuinely stuck jobs are still caught by the
    // idle-stall detector above.
    let active_workers: HashSet<Uuid> = {
        let s = state.read().await;
        let live_jobs: HashSet<Uuid> = snapshots
            .iter()
            .filter(|(_, act)| has_recent_worker_activity(act, now, workers::WORKER_STALE_AFTER))
            .map(|(job_id, _)| *job_id)
            .collect();
        s.active_jobs
            .iter()
            .filter(|(job_id, _)| live_jobs.contains(job_id))
            .flat_map(|(_, job)| job.stages.iter().map(|stage| stage.worker_id))
            .collect()
    };

    let stale_workers: Vec<Uuid> = {
        let s = state.read().await;
        s.worker_last_seen
            .iter()
            .filter(|(worker_id, last_seen)| {
                last_seen.elapsed() >= workers::WORKER_STALE_AFTER
                    && !active_workers.contains(*worker_id)
            })
            .filter_map(|(worker_id, _)| {
                let has_jobs = s
                    .active_jobs
                    .values()
                    .any(|job| job.stages.iter().any(|stage| stage.worker_id == *worker_id));
                has_jobs.then_some(*worker_id)
            })
            .collect()
    };
    for worker_id in stale_workers {
        scheduler::fail_jobs_for_worker(state, worker_id, "worker heartbeat stale").await;
    }
}

pub fn spawn_job_watchdog(state: SharedState) {
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(JOB_WATCHDOG_INTERVAL).await;
            run_job_health_pass(&state).await;
        }
    });
}
