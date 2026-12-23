//! Per-job activity timestamps for phase-aware stall detection.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use uuid::Uuid;

/// Poll interval for stall and stale-worker checks.
pub const JOB_WATCHDOG_INTERVAL: Duration = Duration::from_secs(5);

/// No prefill progress or streamed tokens for this long during prefill.
pub const JOB_PREFILL_IDLE_FAIL_AFTER: Duration = Duration::from_secs(90);

/// Decode phase: no new token deltas for this long.
pub const JOB_DECODE_IDLE_FAIL_AFTER: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub struct JobActivity {
    /// Gateway received the request (TTFT / wall clock origin).
    pub started_at: Instant,
    /// When admission granted capacity.
    pub budget_started_at: Option<Instant>,
    pub first_token_at: Option<Instant>,
    pub last_token_at: Option<Instant>,
    pub last_prefill_at: Option<Instant>,
    pub tokens_emitted: u32,
    pub tokens_prefilled: u32,
    pub prompt_tokens_total: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobLatency {
    pub ttft_ms: Option<u64>,
    /// First streamed token → last streamed token. None when the window is empty.
    pub decode_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JobTiming {
    pub wall_ms: u64,
    pub ttft_ms: Option<u64>,
    pub decode_ms: Option<u64>,
}

fn decode_window_ms(first: Option<Instant>, last: Option<Instant>) -> Option<u64> {
    let first = first?;
    let last = last?;
    let ms = last.saturating_duration_since(first).as_millis() as u64;
    (ms > 0).then_some(ms)
}

static JOB_ACTIVITY: OnceLock<Mutex<HashMap<Uuid, JobActivity>>> = OnceLock::new();

fn job_activity() -> &'static Mutex<HashMap<Uuid, JobActivity>> {
    JOB_ACTIVITY.get_or_init(|| Mutex::new(HashMap::new()))
}

pub async fn track_job_started(job_id: Uuid) {
    job_activity().lock().await.insert(
        job_id,
        JobActivity {
            started_at: Instant::now(),
            budget_started_at: None,
            first_token_at: None,
            last_token_at: None,
            last_prefill_at: None,
            tokens_emitted: 0,
            tokens_prefilled: 0,
            prompt_tokens_total: None,
        },
    );
}

/// Start the absolute work budget once admission grants capacity.
pub async fn mark_job_admitted(job_id: Uuid) {
    let mut activity = job_activity().lock().await;
    if let Some(entry) = activity.get_mut(&job_id) {
        if entry.budget_started_at.is_none() {
            entry.budget_started_at = Some(Instant::now());
        }
    }
}

pub async fn touch_job_prefill(
    job_id: Uuid,
    tokens_prefilled: u32,
    prompt_tokens_total: Option<u32>,
) {
    let mut activity = job_activity().lock().await;
    if let Some(entry) = activity.get_mut(&job_id) {
        let now = Instant::now();
        entry.last_prefill_at = Some(now);
        entry.tokens_prefilled = entry.tokens_prefilled.max(tokens_prefilled);
        if let Some(total) = prompt_tokens_total {
            entry.prompt_tokens_total = Some(total);
        }
    }
}

pub async fn touch_job_token(job_id: Uuid) {
    let mut activity = job_activity().lock().await;
    if let Some(entry) = activity.get_mut(&job_id) {
        let now = Instant::now();
        if entry.first_token_at.is_none() {
            entry.first_token_at = Some(now);
        }
        entry.tokens_emitted = entry.tokens_emitted.saturating_add(1);
        entry.last_token_at = Some(now);
    }
}

/// Prefill tokens reported by the worker (`PrefillProgress`), not SSE keepalives.
pub async fn prefill_tokens_seen(job_id: Uuid) -> u32 {
    job_activity()
        .lock()
        .await
        .get(&job_id)
        .map(|entry| entry.tokens_prefilled)
        .unwrap_or(0)
}

pub async fn take_job_latency(job_id: Uuid) -> Option<JobLatency> {
    let mut activity = job_activity().lock().await;
    let entry = activity.remove(&job_id)?;
    let ttft_ms = entry
        .first_token_at
        .map(|t| t.duration_since(entry.started_at).as_millis() as u64);
    Some(JobLatency {
        ttft_ms,
        decode_ms: decode_window_ms(entry.first_token_at, entry.last_token_at),
    })
}

/// Wall + TTFT + first→last decode window without consuming activity.
pub async fn peek_job_timing(job_id: Uuid) -> Option<JobTiming> {
    let activity = job_activity().lock().await;
    let entry = activity.get(&job_id)?;
    let wall_ms = entry.started_at.elapsed().as_millis() as u64;
    let ttft_ms = entry
        .first_token_at
        .map(|t| t.duration_since(entry.started_at).as_millis() as u64);
    Some(JobTiming {
        wall_ms,
        ttft_ms,
        decode_ms: decode_window_ms(entry.first_token_at, entry.last_token_at),
    })
}

pub async fn remove_job_activity(job_id: Uuid) {
    job_activity().lock().await.remove(&job_id);
}

pub async fn active_job_snapshots(
    active_ids: &std::collections::HashSet<Uuid>,
) -> Vec<(Uuid, JobActivity)> {
    let activity = job_activity().lock().await;
    activity
        .iter()
        .filter(|(id, _)| active_ids.contains(id))
        .map(|(id, act)| (*id, act.clone()))
        .collect()
}

fn last_prefill_activity_at(activity: &JobActivity) -> Instant {
    activity.last_prefill_at.unwrap_or(activity.started_at)
}

/// Returns a failure reason when the job has exceeded an idle budget.
pub fn idle_stall_reason(activity: &JobActivity, now: Instant) -> Option<&'static str> {
    if activity.tokens_emitted == 0 {
        if now.duration_since(last_prefill_activity_at(activity)) >= JOB_PREFILL_IDLE_FAIL_AFTER {
            return Some("inference stalled: no output during prefill");
        }
        return None;
    }
    let last = activity.last_token_at.unwrap_or(activity.started_at);
    if now.duration_since(last) >= JOB_DECODE_IDLE_FAIL_AFTER {
        return Some("inference stalled: no token progress");
    }
    None
}

/// A job whose worker streamed a token or made prefill progress within `within`
/// is demonstrably alive, even if its heartbeats are momentarily delayed behind
/// streamed tokens. Used to avoid killing an actively-decoding worker as stale.
pub fn has_recent_worker_activity(activity: &JobActivity, now: Instant, within: Duration) -> bool {
    let last = activity
        .last_token_at
        .or(activity.last_prefill_at)
        .unwrap_or(activity.started_at);
    now.duration_since(last) < within
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    fn activity_at(
        started_secs_ago: u64,
        first_token_secs_ago: Option<u64>,
        last_token_secs_ago: Option<u64>,
        last_prefill_secs_ago: Option<u64>,
        tokens: u32,
    ) -> JobActivity {
        let now = Instant::now();
        let started_at = now - Duration::from_secs(started_secs_ago);
        JobActivity {
            started_at,
            // Default: admitted at request time (tests that care about queue wait override).
            budget_started_at: Some(started_at),
            first_token_at: first_token_secs_ago.map(|s| now - Duration::from_secs(s)),
            last_token_at: last_token_secs_ago.map(|s| now - Duration::from_secs(s)),
            last_prefill_at: last_prefill_secs_ago.map(|s| now - Duration::from_secs(s)),
            tokens_emitted: tokens,
            tokens_prefilled: 0,
            prompt_tokens_total: None,
        }
    }

    #[test]
    fn prefill_stall_after_idle_budget() {
        let now = Instant::now();
        let act = activity_at(91, None, None, None, 0);
        assert_eq!(
            idle_stall_reason(&act, now),
            Some("inference stalled: no output during prefill")
        );
    }

    #[test]
    fn prefill_within_budget_is_ok() {
        let now = Instant::now();
        let act = activity_at(30, None, None, None, 0);
        assert!(idle_stall_reason(&act, now).is_none());
    }

    #[test]
    fn prefill_recent_heartbeat_resets_idle_timer() {
        let now = Instant::now();
        let act = activity_at(120, None, None, Some(5), 0);
        assert!(idle_stall_reason(&act, now).is_none());
    }

    #[test]
    fn prefill_stall_when_heartbeats_stop() {
        let now = Instant::now();
        let act = activity_at(120, None, None, Some(91), 0);
        assert_eq!(
            idle_stall_reason(&act, now),
            Some("inference stalled: no output during prefill")
        );
    }

    #[test]
    fn decode_stall_after_idle_budget() {
        let now = Instant::now();
        let act = activity_at(120, Some(60), Some(31), None, 10);
        assert_eq!(
            idle_stall_reason(&act, now),
            Some("inference stalled: no token progress")
        );
    }

    #[test]
    fn decode_recent_token_is_ok() {
        let now = Instant::now();
        let act = activity_at(120, Some(60), Some(5), None, 10);
        assert!(idle_stall_reason(&act, now).is_none());
    }

    #[test]
    fn idle_stall_does_not_fire_while_tokens_stream() {
        let now = Instant::now();
        let act = activity_at(301, Some(60), Some(1), None, 50);
        assert!(idle_stall_reason(&act, now).is_none());
    }

    #[tokio::test]
    async fn mark_job_admitted_starts_budget() {
        let job_id = Uuid::new_v4();
        track_job_started(job_id).await;
        {
            let activity = job_activity().lock().await;
            let entry = activity.get(&job_id).expect("entry");
            assert!(entry.budget_started_at.is_none());
        }
        mark_job_admitted(job_id).await;
        {
            let activity = job_activity().lock().await;
            let entry = activity.get(&job_id).expect("entry");
            assert!(entry.budget_started_at.is_some());
        }
        remove_job_activity(job_id).await;
    }

    #[tokio::test]
    async fn take_job_latency_reports_ttft() {
        let job_id = Uuid::new_v4();
        track_job_started(job_id).await;
        touch_job_token(job_id).await;
        let latency = take_job_latency(job_id).await.expect("latency");
        assert!(latency.ttft_ms.is_some());
        assert!(latency.decode_ms.is_none());
    }

    #[test]
    fn decode_window_is_first_to_last_token() {
        let now = Instant::now();
        let first = now - Duration::from_millis(800);
        let last = now;
        assert_eq!(decode_window_ms(Some(first), Some(last)), Some(800));
        assert_eq!(decode_window_ms(Some(now), Some(now)), None);
        assert_eq!(decode_window_ms(Some(now), None), None);
    }

    #[tokio::test]
    async fn touch_job_prefill_updates_activity() {
        let job_id = Uuid::new_v4();
        track_job_started(job_id).await;
        touch_job_prefill(job_id, 512, Some(4096)).await;
        let activity = job_activity().lock().await;
        let entry = activity.get(&job_id).expect("entry");
        assert_eq!(entry.tokens_prefilled, 512);
        assert_eq!(entry.prompt_tokens_total, Some(4096));
        assert!(entry.last_prefill_at.is_some());
    }

    #[tokio::test]
    async fn keepalive_prefill_zero_does_not_count_as_worker_progress() {
        let job_id = Uuid::new_v4();
        track_job_started(job_id).await;
        touch_job_prefill(job_id, 0, None).await;
        assert_eq!(prefill_tokens_seen(job_id).await, 0);
        touch_job_prefill(job_id, 64, Some(128)).await;
        assert_eq!(prefill_tokens_seen(job_id).await, 64);
        remove_job_activity(job_id).await;
    }
}
