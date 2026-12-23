//! Worker presence and staleness for routing.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use aqd_proto::WorkerHeartbeat;
use uuid::Uuid;

/// After this duration without a heartbeat, a worker is excluded from planning.
pub const WORKER_STALE_AFTER: Duration = Duration::from_secs(20);

/// After this duration, remove worker entries from gateway memory.
pub const WORKER_PURGE_AFTER: Duration = Duration::from_secs(300);

fn is_worker_fresh(last_seen: Instant) -> bool {
    last_seen.elapsed() < WORKER_STALE_AFTER
}

pub fn fresh_workers(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    last_seen: &HashMap<Uuid, Instant>,
) -> HashMap<Uuid, WorkerHeartbeat> {
    workers
        .iter()
        .filter(|(id, _)| last_seen.get(id).is_some_and(|t| is_worker_fresh(*t)))
        .map(|(id, hb)| (*id, hb.clone()))
        .collect()
}

pub fn purge_stale_workers(
    workers: &mut HashMap<Uuid, WorkerHeartbeat>,
    last_seen: &mut HashMap<Uuid, Instant>,
) {
    let stale_ids: Vec<Uuid> = last_seen
        .iter()
        .filter(|(_, t)| t.elapsed() >= WORKER_PURGE_AFTER)
        .map(|(id, _)| *id)
        .collect();
    for id in stale_ids {
        workers.remove(&id);
        last_seen.remove(&id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_proto::WorkerHeartbeat;
    use chrono::Utc;

    fn sample_heartbeat(id: Uuid) -> WorkerHeartbeat {
        WorkerHeartbeat {
            worker_id: id,
            network_id: Uuid::new_v4(),
            hostname: "test".into(),
            available_bytes: 1,
            backend: "cpu".into(),
            model_inventory: vec![],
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
    fn fresh_workers_excludes_stale_last_seen() {
        let id = Uuid::new_v4();
        let mut workers = HashMap::new();
        workers.insert(id, sample_heartbeat(id));
        let mut last_seen = HashMap::new();
        last_seen.insert(
            id,
            Instant::now() - WORKER_STALE_AFTER - Duration::from_secs(1),
        );
        let fresh = fresh_workers(&workers, &last_seen);
        assert!(fresh.is_empty());
    }

    #[test]
    fn fresh_workers_includes_recent_last_seen() {
        let id = Uuid::new_v4();
        let mut workers = HashMap::new();
        workers.insert(id, sample_heartbeat(id));
        let mut last_seen = HashMap::new();
        last_seen.insert(id, Instant::now());
        let fresh = fresh_workers(&workers, &last_seen);
        assert_eq!(fresh.len(), 1);
    }
}
