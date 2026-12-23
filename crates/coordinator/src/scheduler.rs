use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Duration;

use aqd_proto::usage::{compute_decode_tpot_ms, compute_decode_tps, JobOutcome};
use aqd_proto::{
    ControlMessage, JobCompletion, JobFailed, PrefillProgress, StageAssignment, StageReady,
    StreamDelta, TokenChunk, WorkerTask,
};
use tokio::sync::{mpsc, oneshot, Mutex};
use tracing::warn;
use uuid::Uuid;

use crate::hooks::{JobEnd, JobInfo};
use crate::job_activity;
use crate::state::ActiveJob;

use crate::SharedState;

/// Gateway-side job completion or fast-abort failure.
pub type JobWaiterResult = Result<JobCompletion, JobFailure>;

#[derive(Debug, Clone)]
pub struct JobFailure {
    pub error: String,
    pub partial: JobCompletion,
}

/// How often to pulse an SSE data ping so proxies that drop idle connections (often after ~60 s) do not
/// close the stream during admission waits or long concurrent prefills.
pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Reason used when the HTTP client asks to stop (cancel endpoint or SSE drop).
pub const CLIENT_CANCEL_REASON: &str = "client cancelled";

/// Streaming events delivered to SSE clients.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(StreamDelta),
    /// Empty delta chunk on the wire (`data:`). Resets proxy idle timers; clients ignore.
    Keepalive,
    Stop {
        finish_reason: String,
        completion_tokens: u32,
        /// Gateway job start → first token toward the client.
        ttft_ms: Option<u64>,
        /// Mean ms per completion token over first→last token.
        tpot_ms: Option<f64>,
        /// Completion tokens / first→last token seconds.
        tps: Option<f64>,
        prompt_tokens: Option<u32>,
    },
    Failed {
        error: String,
        completion_tokens: u32,
        ttft_ms: Option<u64>,
        tpot_ms: Option<f64>,
        tps: Option<f64>,
        prompt_tokens: Option<u32>,
    },
}

fn job_waiters() -> &'static Mutex<HashMap<Uuid, oneshot::Sender<JobWaiterResult>>> {
    static WAITERS: OnceLock<Mutex<HashMap<Uuid, oneshot::Sender<JobWaiterResult>>>> =
        OnceLock::new();
    WAITERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stream_waiters() -> &'static Mutex<HashMap<Uuid, mpsc::UnboundedSender<StreamEvent>>> {
    static WAITERS: OnceLock<Mutex<HashMap<Uuid, mpsc::UnboundedSender<StreamEvent>>>> =
        OnceLock::new();
    WAITERS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn stage_ready_waiters() -> &'static Mutex<HashMap<(Uuid, u32), oneshot::Sender<StageReady>>> {
    static WAITERS: OnceLock<Mutex<HashMap<(Uuid, u32), oneshot::Sender<StageReady>>>> =
        OnceLock::new();
    WAITERS.get_or_init(|| Mutex::new(HashMap::new()))
}

static TOKEN_BUFFERS: OnceLock<Mutex<HashMap<Uuid, JobCompletion>>> = OnceLock::new();

fn token_buffers() -> &'static Mutex<HashMap<Uuid, JobCompletion>> {
    TOKEN_BUFFERS.get_or_init(|| Mutex::new(HashMap::new()))
}

static COMPLETED_JOBS: OnceLock<Mutex<HashMap<Uuid, JobCompletion>>> = OnceLock::new();

fn completed_jobs() -> &'static Mutex<HashMap<Uuid, JobCompletion>> {
    COMPLETED_JOBS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub async fn register_job_waiter(job_id: Uuid, tx: oneshot::Sender<JobWaiterResult>) {
    if let Some(completion) = completed_jobs().lock().await.remove(&job_id) {
        let _ = tx.send(Ok(completion));
        return;
    }
    job_waiters().lock().await.insert(job_id, tx);
}

pub async fn discard_job_waiter(job_id: Uuid) {
    job_waiters().lock().await.remove(&job_id);
    completed_jobs().lock().await.remove(&job_id);
    stream_waiters().lock().await.remove(&job_id);
    token_buffers().lock().await.remove(&job_id);
    job_activity::remove_job_activity(job_id).await;
}

pub async fn register_stream_waiter(job_id: Uuid, tx: mpsc::UnboundedSender<StreamEvent>) {
    stream_waiters().lock().await.insert(job_id, tx.clone());
    // Immediate pulse so queued bytes flush as soon as the SSE response opens,
    // then periodic pulses until the waiter is removed (Stop / Failed / drop).
    tokio::spawn(async move {
        loop {
            let alive = {
                let waiters = stream_waiters().lock().await;
                match waiters.get(&job_id) {
                    Some(sender) => sender.send(StreamEvent::Keepalive).is_ok(),
                    None => false,
                }
            };
            if !alive {
                break;
            }
            // Keep the prefill idle watchdog from aborting jobs that are only
            // waiting on admission or still prefilling without progress ticks.
            job_activity::touch_job_prefill(job_id, 0, None).await;
            tokio::time::sleep(SSE_KEEPALIVE_INTERVAL).await;
        }
    });
}

pub async fn register_stage_ready_waiter(
    job_id: Uuid,
    stage_index: u32,
    tx: oneshot::Sender<StageReady>,
) {
    stage_ready_waiters()
        .lock()
        .await
        .insert((job_id, stage_index), tx);
}

pub async fn wait_for_stage_ready(
    job_id: Uuid,
    stage_index: u32,
    timeout: Duration,
) -> Option<StageReady> {
    let (tx, rx) = oneshot::channel();
    register_stage_ready_waiter(job_id, stage_index, tx).await;
    tokio::time::timeout(timeout, rx).await.ok()?.ok()
}

pub async fn dispatch_stage_ready(ready: StageReady) {
    tracing::debug!(
        job_id = %ready.job_id,
        stage = ready.stage_index,
        addr = %ready.listen_addr,
        "stage ready"
    );
    if let Some(tx) = stage_ready_waiters()
        .lock()
        .await
        .remove(&(ready.job_id, ready.stage_index))
    {
        let _ = tx.send(ready);
    }
}

pub async fn dispatch_token_chunk(chunk: TokenChunk) {
    let mut delta = StreamDelta::default();
    if !chunk.token.is_empty() {
        delta.content = Some(chunk.token.clone());
    }
    if let Some(reasoning) = chunk.reasoning.as_ref().filter(|s| !s.is_empty()) {
        delta.reasoning = Some(reasoning.clone());
    }
    if let Some(reasoning) = chunk.reasoning_content.as_ref().filter(|s| !s.is_empty()) {
        delta.reasoning_content = Some(reasoning.clone());
        if delta.reasoning.is_none() {
            delta.reasoning = Some(reasoning.clone());
        }
    }
    if let Some(tool_calls) = chunk.tool_calls.clone() {
        delta.tool_calls = Some(tool_calls);
    }

    if delta.content.is_some()
        || delta.reasoning.is_some()
        || delta.reasoning_content.is_some()
        || delta.tool_calls.is_some()
    {
        // Caller TTFT: first token toward the client (SSE delta or buffered completion).
        job_activity::touch_job_token(chunk.job_id).await;
        if let Some(tx) = stream_waiters().lock().await.get(&chunk.job_id) {
            let _ = tx.send(StreamEvent::Delta(delta.clone()));
        }
    }

    let mut buffers = token_buffers().lock().await;
    let entry = buffers.entry(chunk.job_id).or_default();
    if let Some(content) = delta.content.as_ref() {
        entry.content.push(content.clone());
    }
    if let Some(reasoning) = delta.reasoning.as_ref() {
        entry.reasoning.push(reasoning.clone());
    }
    if let Some(parsed) = chunk.parsed.clone() {
        if chunk.done {
            entry.parsed = Some(parsed);
        } else if let Some(existing) = entry.parsed.as_mut() {
            existing.merge_stream_delta(&delta);
            if !parsed.finish_reason.is_empty() {
                existing.finish_reason = parsed.finish_reason;
            }
        } else {
            entry.parsed = Some(parsed);
        }
    } else if let Some(existing) = entry.parsed.as_mut() {
        existing.merge_stream_delta(&delta);
    }
    if chunk.done {
        if let Some(n) = chunk.completion_tokens.filter(|n| *n > 0) {
            entry.tokens_sampled = Some(n);
        }
        if let Some(n) = chunk.prompt_tokens.filter(|n| *n > 0) {
            entry.prompt_tokens = Some(n);
        }
        let completion = std::mem::take(entry);
        let finish_reason = completion.finish_reason().to_string();
        let completion_tokens = completion.completion_tokens();
        let prompt_tokens = completion.prompt_tokens;
        buffers.remove(&chunk.job_id);
        drop(buffers);

        let (ttft_ms, tpot_ms, tps) = peek_stream_usage(chunk.job_id, completion_tokens).await;
        if let Some(tx) = stream_waiters().lock().await.get(&chunk.job_id) {
            let _ = tx.send(StreamEvent::Stop {
                finish_reason,
                completion_tokens,
                ttft_ms,
                tpot_ms,
                tps,
                prompt_tokens,
            });
        }
        stream_waiters().lock().await.remove(&chunk.job_id);
        if let Some(tx) = job_waiters().lock().await.remove(&chunk.job_id) {
            if let Err(completion) = tx.send(Ok(completion)) {
                if let Ok(completion) = completion {
                    completed_jobs()
                        .lock()
                        .await
                        .insert(chunk.job_id, completion);
                }
            }
        } else {
            completed_jobs()
                .lock()
                .await
                .insert(chunk.job_id, completion);
        }
        return;
    }
}

pub async fn dispatch_prefill_progress(progress: PrefillProgress) {
    job_activity::touch_job_prefill(
        progress.job_id,
        progress.tokens_prefilled,
        progress.prompt_tokens_total,
    )
    .await;
    // Also nudge the SSE stream so long prefills keep the client connection warm.
    if let Some(tx) = stream_waiters().lock().await.get(&progress.job_id) {
        let _ = tx.send(StreamEvent::Keepalive);
    }
}

async fn take_partial_completion(job_id: Uuid) -> JobCompletion {
    token_buffers()
        .lock()
        .await
        .remove(&job_id)
        .unwrap_or_default()
}

fn merge_decode_tokens(streamed: u32, worker_reported: u32) -> u32 {
    streamed.max(worker_reported)
}

async fn peek_stream_usage(
    job_id: Uuid,
    completion_tokens: u32,
) -> (Option<u64>, Option<f64>, Option<f64>) {
    if let Some(timing) = job_activity::peek_job_timing(job_id).await {
        (
            timing.ttft_ms,
            timing
                .decode_ms
                .and_then(|ms| compute_decode_tpot_ms(completion_tokens, ms)),
            timing
                .decode_ms
                .and_then(|ms| compute_decode_tps(completion_tokens, ms)),
        )
    } else {
        (None, None, None)
    }
}

async fn emit_stream_terminal(job_id: Uuid, reason: &str, partial: &JobCompletion) {
    let completion_tokens = partial.completion_tokens();
    let (ttft_ms, tpot_ms, tps) = peek_stream_usage(job_id, completion_tokens).await;
    if let Some(tx) = stream_waiters().lock().await.remove(&job_id) {
        let event = if reason == CLIENT_CANCEL_REASON {
            StreamEvent::Stop {
                finish_reason: "cancelled".into(),
                completion_tokens,
                ttft_ms,
                tpot_ms,
                tps,
                prompt_tokens: None,
            }
        } else {
            StreamEvent::Failed {
                error: reason.to_string(),
                completion_tokens,
                ttft_ms,
                tpot_ms,
                tps,
                prompt_tokens: None,
            }
        };
        let _ = tx.send(event);
    }
}

async fn signal_job_failure(job_id: Uuid, error: &str, partial: JobCompletion) {
    emit_stream_terminal(job_id, error, &partial).await;
    token_buffers().lock().await.remove(&job_id);
    completed_jobs().lock().await.remove(&job_id);

    let failure = JobFailure {
        error: error.to_string(),
        partial,
    };
    if let Some(tx) = job_waiters().lock().await.remove(&job_id) {
        let _ = tx.send(Err(failure));
    }
}

/// Fail an in-flight job immediately: notify workers, close stream waiters, unblock HTTP waiters.
pub async fn abort_job(state: &SharedState, job_id: Uuid, reason: impl Into<String>) {
    let reason = reason.into();
    let meta = {
        let s = state.read().await;
        s.active_jobs.get(&job_id).map(|job| {
            (
                job.model_id.clone(),
                job.prompt_tokens,
                job.stages
                    .iter()
                    .map(|stage| stage.worker_id)
                    .collect::<Vec<_>>(),
            )
        })
    };
    let Some((model_id, prompt_tokens, worker_ids)) = meta else {
        return;
    };

    let hub = state.read().await.control_hub.clone();
    for worker_id in worker_ids {
        if let Err(err) = hub
            .send_message(worker_id, ControlMessage::CancelJob { job_id })
            .await
        {
            warn!(%worker_id, %job_id, %err, "failed to send cancel_job");
        }
    }

    let partial = take_partial_completion(job_id).await;
    signal_job_failure(job_id, &reason, partial.clone()).await;

    if reason == CLIENT_CANCEL_REASON {
        mark_job_cancelled_with_tokens(
            state,
            job_id,
            &model_id,
            prompt_tokens,
            partial.completion_tokens(),
        )
        .await;
    } else {
        mark_job_failed_with_tokens(
            state,
            job_id,
            &model_id,
            prompt_tokens,
            partial.completion_tokens(),
            &reason,
        )
        .await;
    }
}

pub async fn abort_job_from_worker(state: &SharedState, failed: JobFailed) {
    let reason = failed.error.clone();
    let meta = {
        let s = state.read().await;
        s.active_jobs
            .get(&failed.job_id)
            .map(|job| (job.model_id.clone(), job.prompt_tokens))
    };
    let mut partial = take_partial_completion(failed.job_id).await;
    if failed.decode_tokens > 0 {
        partial.tokens_sampled = Some(failed.decode_tokens);
    }
    let completion_tokens = merge_decode_tokens(partial.completion_tokens(), failed.decode_tokens);
    signal_job_failure(failed.job_id, &reason, partial).await;

    let Some((model_id, prompt_tokens)) = meta else {
        return;
    };
    mark_job_failed_with_tokens(
        state,
        failed.job_id,
        &model_id,
        prompt_tokens,
        completion_tokens,
        &reason,
    )
    .await;
}

pub async fn fail_jobs_for_worker(state: &SharedState, worker_id: Uuid, reason: impl Into<String>) {
    let reason = reason.into();
    let job_ids: Vec<Uuid> = {
        let s = state.read().await;
        s.active_jobs
            .iter()
            .filter(|(_, job)| job.stages.iter().any(|stage| stage.worker_id == worker_id))
            .map(|(job_id, _)| *job_id)
            .collect()
    };
    for job_id in job_ids {
        abort_job(state, job_id, reason.clone()).await;
    }
}

pub async fn publish_task(state: &SharedState, task: &WorkerTask) -> anyhow::Result<()> {
    let worker_id = task
        .envelope
        .stages
        .get(task.stage_index as usize)
        .map(|s| s.worker_id)
        .ok_or_else(|| anyhow::anyhow!("task missing stage assignment"))?;
    let hub = state.read().await.control_hub.clone();
    hub.send_task(worker_id, task.clone()).await
}

pub async fn register_active_job(
    state: &SharedState,
    job_id: Uuid,
    model_id: String,
    stages: Vec<StageAssignment>,
    caller_ref: String,
    hub: serde_json::Value,
    prompt_tokens: u32,
    streaming: bool,
) {
    let mut s = state.write().await;
    s.hooks.claim_job(job_id).await;
    s.active_jobs.insert(
        job_id,
        ActiveJob {
            model_id,
            stages,
            caller_ref,
            hub,
            prompt_tokens,
            started_at: std::time::Instant::now(),
            streaming,
            worker_ttft_ms: None,
        },
    );
    drop(s);
    job_activity::track_job_started(job_id).await;
}

pub async fn mark_job_running(state: &SharedState, job_id: Uuid) {
    let hooks = state.read().await.hooks.clone();
    hooks.job_running(job_id);
}

pub async fn finish_job(
    state: &SharedState,
    job_id: Uuid,
    model_id: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    status: JobOutcome,
    result_text: Option<&str>,
    error: Option<&str>,
) {
    // Caller ttft_ms: gateway job start → first token sent toward the client.
    // decode_tps uses sampler token IDs / (last_token - first_token).
    let prefill_seen = job_activity::prefill_tokens_seen(job_id).await;
    let latency = job_activity::take_job_latency(job_id).await;
    let ttft_ms = latency.and_then(|l| l.ttft_ms);
    let decode_ms = latency.and_then(|l| l.decode_ms);

    let job = {
        let mut s = state.write().await;
        s.active_jobs.remove(&job_id)
    };
    crate::admission::release(job_id).await;

    let wall_ms = job
        .as_ref()
        .map(|a| a.started_at.elapsed().as_millis() as u64)
        .unwrap_or(0);
    let job = match job {
        Some(a) => JobInfo {
            job_id,
            model_id: model_id.to_string(),
            caller_ref: a.caller_ref,
            hub: a.hub,
            stages: a.stages,
        },
        None => JobInfo {
            job_id,
            model_id: model_id.to_string(),
            caller_ref: "anonymous".into(),
            hub: serde_json::Value::Null,
            stages: Vec::new(),
        },
    };
    let prefill_tokens = if prefill_seen > 0 {
        prefill_seen
    } else if completion_tokens > 0 {
        prompt_tokens
    } else {
        0
    };
    let end = JobEnd {
        job,
        outcome: status,
        prompt_tokens,
        completion_tokens,
        prefill_tokens,
        wall_ms,
        ttft_ms,
        decode_ms,
        result_text: result_text.map(str::to_string),
        error: error.map(str::to_string),
    };
    let s = state.read().await;
    let hooks = s.hooks.clone();
    hooks.job_finished(&s, end).await;
}

pub async fn mark_job_completed(
    state: &SharedState,
    job_id: Uuid,
    model_id: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    text: &str,
) {
    finish_job(
        state,
        job_id,
        model_id,
        prompt_tokens,
        completion_tokens,
        JobOutcome::Completed,
        Some(text),
        None,
    )
    .await;
}

pub async fn mark_job_failed(
    state: &SharedState,
    job_id: Uuid,
    model_id: &str,
    prompt_tokens: u32,
    err: &str,
) {
    mark_job_failed_with_tokens(state, job_id, model_id, prompt_tokens, 0, err).await;
}

pub async fn mark_job_failed_with_tokens(
    state: &SharedState,
    job_id: Uuid,
    model_id: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
    err: &str,
) {
    finish_job(
        state,
        job_id,
        model_id,
        prompt_tokens,
        completion_tokens,
        JobOutcome::Failed,
        None,
        Some(err),
    )
    .await;
}

pub async fn mark_job_cancelled_with_tokens(
    state: &SharedState,
    job_id: Uuid,
    model_id: &str,
    prompt_tokens: u32,
    completion_tokens: u32,
) {
    finish_job(
        state,
        job_id,
        model_id,
        prompt_tokens,
        completion_tokens,
        JobOutcome::Cancelled,
        None,
        Some(CLIENT_CANCEL_REASON),
    )
    .await;
}

pub async fn handle_worker_job_failed(state: &SharedState, failed: JobFailed) {
    warn!(
        job_id = %failed.job_id,
        stage = failed.stage_index,
        worker_id = %failed.worker_id,
        error = %failed.error,
        decode_tokens = failed.decode_tokens,
        "worker reported job failure"
    );
    abort_job_from_worker(state, failed).await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn abort_job_unblocks_waiter_with_failure() {
        let (tx, rx) = oneshot::channel();
        let job_id = Uuid::new_v4();
        register_job_waiter(job_id, tx).await;

        let partial = JobCompletion {
            content: vec!["partial ".into()],
            reasoning: Vec::new(),
            parsed: None,
            tokens_sampled: None,
            prompt_tokens: None,
        };
        token_buffers().lock().await.insert(job_id, partial.clone());
        signal_job_failure(job_id, "worker disconnected", partial).await;

        let result = rx.await.expect("waiter should be signaled");
        let err = result.expect_err("abort should fail the waiter");
        assert_eq!(err.error, "worker disconnected");
        assert_eq!(err.partial.content_text(), "partial ");
    }

    #[tokio::test]
    async fn stream_abort_emits_failed_event() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job_id = Uuid::new_v4();
        register_stream_waiter(job_id, tx).await;
        signal_job_failure(job_id, "decode failed", JobCompletion::default()).await;
        let mut failed = None;
        while let Some(event) = rx.recv().await {
            if let StreamEvent::Failed { error: msg, .. } = event {
                failed = Some(msg);
                break;
            }
        }
        assert_eq!(failed.as_deref(), Some("decode failed"));
    }

    #[tokio::test]
    async fn stream_waiter_emits_immediate_keepalive() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job_id = Uuid::new_v4();
        register_stream_waiter(job_id, tx).await;
        let event = rx.recv().await.expect("keepalive");
        assert!(matches!(event, StreamEvent::Keepalive));
        discard_job_waiter(job_id).await;
    }

    #[tokio::test]
    async fn prefill_progress_nudges_sse_keepalive() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job_id = Uuid::new_v4();
        register_stream_waiter(job_id, tx).await;
        let _ = rx.recv().await; // drain immediate keepalive
        dispatch_prefill_progress(PrefillProgress {
            job_id,
            stage_index: 0,
            tokens_prefilled: 64,
            prompt_tokens_total: Some(512),
        })
        .await;
        let event = rx.recv().await.expect("prefill keepalive");
        assert!(matches!(event, StreamEvent::Keepalive));
        discard_job_waiter(job_id).await;
    }

    #[tokio::test]
    async fn stream_done_emits_stop_with_completion_tokens() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job_id = Uuid::new_v4();
        register_stream_waiter(job_id, tx).await;

        dispatch_token_chunk(TokenChunk {
            job_id,
            stage_index: 0,
            token: "hello".into(),
            reasoning: None,
            reasoning_content: None,
            tool_calls: None,
            parsed: None,
            done: true,
            completion_tokens: None,
            prompt_tokens: None,
        })
        .await;

        let mut stop = None;
        while let Some(event) = rx.recv().await {
            if let StreamEvent::Stop {
                finish_reason,
                completion_tokens,
                ..
            } = event
            {
                stop = Some((finish_reason, completion_tokens));
                break;
            }
        }
        let (finish_reason, completion_tokens) = stop.expect("stop event");
        assert_eq!(finish_reason, "stop");
        assert!(completion_tokens > 0);
    }

    #[tokio::test]
    async fn stream_done_prefers_worker_sampled_token_count() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job_id = Uuid::new_v4();
        register_stream_waiter(job_id, tx).await;

        dispatch_token_chunk(TokenChunk {
            job_id,
            stage_index: 0,
            token: "hello".into(),
            reasoning: None,
            reasoning_content: None,
            tool_calls: None,
            parsed: None,
            done: true,
            completion_tokens: Some(17),
            prompt_tokens: Some(42),
        })
        .await;

        let mut stop = None;
        while let Some(event) = rx.recv().await {
            if let StreamEvent::Stop {
                completion_tokens,
                prompt_tokens,
                ..
            } = event
            {
                stop = Some((completion_tokens, prompt_tokens));
                break;
            }
        }
        let (completion_tokens, prompt_tokens) = stop.expect("stop event");
        assert_eq!(completion_tokens, 17);
        assert_eq!(prompt_tokens, Some(42));
    }

    #[tokio::test]
    async fn client_cancelled_emits_stop_with_usage() {
        let (tx, mut rx) = mpsc::unbounded_channel();
        let job_id = Uuid::new_v4();
        register_stream_waiter(job_id, tx).await;
        let _ = rx.recv().await; // drain immediate keepalive
        job_activity::track_job_started(job_id).await;
        job_activity::touch_job_token(job_id).await;
        let partial = JobCompletion {
            content: Vec::new(),
            reasoning: vec!["think ".into()],
            parsed: None,
            tokens_sampled: None,
            prompt_tokens: None,
        };
        token_buffers().lock().await.insert(job_id, partial.clone());
        signal_job_failure(job_id, CLIENT_CANCEL_REASON, partial).await;

        let mut stop = None;
        while let Some(event) = rx.recv().await {
            if let StreamEvent::Stop {
                finish_reason,
                completion_tokens,
                ttft_ms,
                ..
            } = event
            {
                stop = Some((finish_reason, completion_tokens, ttft_ms));
                break;
            }
        }
        let (finish_reason, completion_tokens, ttft_ms) = stop.expect("cancelled stop");
        assert_eq!(finish_reason, "cancelled");
        assert!(completion_tokens > 0);
        assert!(ttft_ms.is_some());
    }

    #[test]
    fn worker_fail_keeps_the_larger_partial_token_count() {
        assert_eq!(merge_decode_tokens(12, 0), 12);
        assert_eq!(merge_decode_tokens(3, 40), 40);
    }
}
