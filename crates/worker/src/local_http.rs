//! In-process OpenAI-compatible HTTP for `aqd join --local-listen`.
//!
//! Serves `/v1/models`, `/v1/chat/completions`, and Anthropic `/v1/messages`
//! from the already-loaded inference runtime (llama.cpp or MLX). No local
//! gateway, enroll, or Iroh.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::Result;
use aqd_proto::usage::{compute_decode_tpot_ms, compute_decode_tps};
use aqd_model_package::{supports_layer_split, ModelPackageManifest};
use aqd_proto::{
    anthropic_error_body, anthropic_message_id, anthropic_message_response, AnthropicStreamEncoder,
    AnthropicStreamInput, ChatMessage, InferenceRequest, JobCompletion, JobEnvelope,
    MessagesRequest, ModelCapabilities, ModelDetailResponse, ModelListEntry, ModelListResponse,
    OutputChunk, PlanKind, ReasoningOptions, ResponseShape, StreamDelta, WorkerTask,
    PROTOCOL_VERSION,
};
use aqd_runtime_llama::{
    resolve_max_tokens_from_estimate, SessionCache, StageRuntime,
};
use aqd_runtime_mlx::MlxRuntime;
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::Utc;
use futures::stream::poll_fn;
use futures::Stream;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt;
use tracing::{info, warn};
use uuid::Uuid;

use crate::inflight::InflightTracker;

pub const HEADER_SESSION_ID: &str = "x-session-id";
pub const HEADER_JOB_ID: &str = "x-aqd-job-id";
#[derive(Clone)]
pub struct LocalHttpState {
    pub runtime: Arc<StageRuntime>,
    pub mlx: Option<Arc<MlxRuntime>>,
    pub session_cache: Arc<SessionCache>,
    pub model_id: String,
    pub n_ctx: u32,
    pub manifest: Option<ModelPackageManifest>,
    pub inflight: Arc<InflightTracker>,
    pub job_cancels: Arc<crate::JobCancels>,
}

pub struct LocalHttpServer {
    listen: String,
    shutdown: Option<oneshot::Sender<()>>,
    task: JoinHandle<()>,
}

impl LocalHttpServer {
    pub async fn bind(listen: &str, state: LocalHttpState) -> Result<Self> {
        let addr: SocketAddr = listen
            .parse()
            .map_err(|e| anyhow::anyhow!("invalid --local-listen {listen:?}: {e}"))?;
        let app = Router::new()
            .route("/v1/models", get(list_models))
            .route("/v1/models/{model_id}", get(get_model))
            .route("/v1/chat/completions", post(chat_completions))
            .route(
                "/v1/messages",
                post(messages).layer(DefaultBodyLimit::max(32 * 1024 * 1024)),
            )
            .route("/v1/jobs/{job_id}/cancel", post(cancel_job))
            .route("/healthz", get(|| async { "ok" }))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind(addr).await?;
        let bound = listener.local_addr().unwrap_or(addr);
        info!(%bound, "worker local OpenAI and Anthropic HTTP listening");
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await
            {
                warn!(%err, "worker local HTTP server exited");
            }
        });
        Ok(Self {
            listen: bound.to_string(),
            shutdown: Some(shutdown_tx),
            task,
        })
    }

    pub fn listen(&self) -> &str {
        &self.listen
    }

    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        match tokio::time::timeout(Duration::from_secs(2), &mut self.task).await {
            Ok(_) => {}
            Err(_) => {
                self.task.abort();
                let _ = self.task.await;
            }
        }
    }
}

async fn list_models(State(state): State<LocalHttpState>) -> Json<ModelListResponse> {
    Json(ModelListResponse::new(vec![model_entry(&state)]))
}

async fn get_model(
    State(state): State<LocalHttpState>,
    Path(model_id): Path<String>,
) -> Result<Json<ModelDetailResponse>, AppError> {
    if !model_matches(&state.model_id, &model_id) {
        return Err(AppError::not_found(format!("model {model_id} not found")));
    }
    Ok(Json(model_detail(&state)))
}

async fn cancel_job(
    State(state): State<LocalHttpState>,
    Path(job_id): Path<Uuid>,
) -> Json<serde_json::Value> {
    cancel_local_job(&state.job_cancels, state.mlx.as_deref(), job_id);
    Json(json!({ "ok": true, "job_id": job_id }))
}

/// Same stop as `POST /v1/jobs/{id}/cancel`. Armed while a local request is in flight;
/// dropping it because the client went away (Claude Code Escape / `chat:cancel`) cancels the job.
struct LocalJobCancel {
    cancels: Arc<crate::JobCancels>,
    mlx: Option<Arc<MlxRuntime>>,
    job_id: Uuid,
    armed: bool,
}

impl LocalJobCancel {
    fn arm(cancels: Arc<crate::JobCancels>, mlx: Option<Arc<MlxRuntime>>, job_id: Uuid) -> Self {
        Self {
            cancels,
            mlx,
            job_id,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for LocalJobCancel {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        self.armed = false;
        cancel_local_job(&self.cancels, self.mlx.as_deref(), self.job_id);
    }
}

fn cancel_local_job(cancels: &crate::JobCancels, mlx: Option<&MlxRuntime>, job_id: Uuid) {
    cancels.cancel(job_id);
    if let Some(mlx) = mlx {
        if let Err(err) = mlx.cancel_job(job_id) {
            warn!(%err, %job_id, "mlx cancel failed");
        }
    }
}

struct CancelOnClientDrop<S> {
    inner: S,
    finished: bool,
    cancel: LocalJobCancel,
}

impl<S: Stream + Unpin> Stream for CancelOnClientDrop<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(None) => {
                self.finished = true;
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

impl<S> Drop for CancelOnClientDrop<S> {
    fn drop(&mut self) {
        if self.finished {
            self.cancel.disarm();
        }
    }
}

async fn chat_completions(
    State(state): State<LocalHttpState>,
    headers: HeaderMap,
    Json(req): Json<InferenceRequest>,
) -> Result<Response, AppError> {
    run_local_inference(state, headers, req, ResponseShape::OpenAi).await
}

async fn messages(
    State(state): State<LocalHttpState>,
    headers: HeaderMap,
    body: Bytes,
) -> Result<Response, AnthropicRouteError> {
    let req: MessagesRequest = serde_json::from_slice(&body).map_err(|err| {
        AnthropicRouteError(AppError::bad_request(format!("invalid JSON: {err}")))
    })?;
    let req = req
        .into_inference_request()
        .map_err(|err| AnthropicRouteError(AppError::bad_request(err)))?;
    run_local_inference(state, headers, req, ResponseShape::Anthropic)
        .await
        .map_err(AnthropicRouteError)
}

async fn run_local_inference(
    state: LocalHttpState,
    headers: HeaderMap,
    req: InferenceRequest,
    shape: ResponseShape,
) -> Result<Response, AppError> {
    if ReasoningOptions::extract_fields_conflict(&req) {
        return Err(AppError::bad_request(
            "extract_reasoning and reasoning.exclude disagree",
        ));
    }

    let model = if req.model.trim().is_empty() {
        state.model_id.clone()
    } else if model_matches(&state.model_id, &req.model) {
        state.model_id.clone()
    } else {
        return Err(AppError::bad_request(format!(
            "this worker is serving {}; got {}",
            state.model_id, req.model
        )));
    };

    let session_id = resolve_session_id(&headers, &req);
    let cache_key = req.cache_key.clone().or_else(|| session_id.clone());
    let mut prompt_tokens = estimate_prompt_tokens(&req.messages);
    // chars/4 overestimates code and prose by up to ~1.6x and would reject
    // prompts that fit. MLX can count exactly with the model's tokenizer.
    if let Some(mlx) = state.mlx.clone() {
        let probe = local_worker_task(&req, &model, 1, None, None, false);
        if let Ok(Ok(n)) =
            tokio::task::spawn_blocking(move || mlx.count_prompt_tokens(&probe)).await
        {
            if n > 0 {
                prompt_tokens = n;
            }
        }
    }
    let max_tokens =
        resolve_max_tokens_from_estimate(req.max_tokens, state.n_ctx, prompt_tokens)
            .map_err(AppError::bad_request)?;

    let task = local_worker_task(
        &req,
        &model,
        max_tokens,
        session_id,
        cache_key,
        req.stream.unwrap_or(false),
    );
    let job_id = task.envelope.job_id;
    let stream = task.stream;
    let mut cancel_on_drop =
        LocalJobCancel::arm(state.job_cancels.clone(), state.mlx.clone(), job_id);

    if stream {
        return stream_chat(
            state,
            req,
            model,
            task,
            prompt_tokens,
            shape,
            cancel_on_drop,
        )
        .await;
    }

    let runtime = state.runtime.clone();
    let mlx = state.mlx.clone();
    let session_cache = state.session_cache.clone();
    let cancel = state.job_cancels.flag(job_id);
    let (settled_tx, mut settled_rx) =
        tokio::sync::oneshot::channel::<aqd_runtime_llama::GenerationOutput>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let mut gen = match state.inflight.spawn_blocking_joinable(move || {
        let cancel_prefill = Arc::clone(&cancel);
        let mut settled_tx = Some(settled_tx);
        let mut release_rx = Some(release_rx);
        let mut on_delta = move |_delta: StreamDelta| {
            if cancel.load(Ordering::SeqCst) {
                anyhow::bail!("job cancelled");
            }
            Ok(())
        };
        let mut on_prefill = move |_prefilled: u32, _total: u32| {
            if cancel_prefill.load(Ordering::SeqCst) {
                anyhow::bail!("job cancelled");
            }
            Ok(())
        };
        let mut before_free = move |output: &aqd_runtime_llama::GenerationOutput| {
            if let Some(tx) = settled_tx.take() {
                let _ = tx.send(output.clone());
            }
            if let Some(rx) = release_rx.take() {
                let _ = rx.recv();
            }
            Ok(())
        };
        run_local_task(
            &runtime,
            mlx.as_deref(),
            &session_cache,
            &task,
            Some(&mut on_delta),
            None,
            Some(&mut on_prefill),
            Some(&mut before_free),
        )
    }) {
        Ok(gen) => gen,
        Err(err) => {
            cancel_on_drop.disarm();
            return Err(AppError::unavailable(err.to_string()));
        }
    };
    let early = tokio::select! {
        joined = &mut gen => Err(joined),
        settled = &mut settled_rx => Ok(settled),
    };
    let output = match early {
        Ok(Ok(stats)) => {
            let _ = release_tx.send(());
            tokio::spawn(async move {
                let _ = gen.await;
            });
            LocalTaskOutput {
                stats,
                chunks: Vec::new(),
            }
        }
        Ok(Err(_)) | Err(_) => match gen.await {
            Ok(Ok(output)) => output,
            Ok(Err(err)) => {
                cancel_on_drop.disarm();
                return Err(AppError::unavailable(err.to_string()));
            }
            Err(err) => {
                cancel_on_drop.disarm();
                return Err(AppError::unavailable(err.to_string()));
            }
        },
    };
    cancel_on_drop.disarm();

    let mut completion = JobCompletion::default();
    completion.parsed = output.stats.parsed.clone();
    completion.tokens_sampled = Some(output.stats.completion_tokens()).filter(|n| *n > 0);
    completion.prompt_tokens =
        (output.stats.prompt_tokens > 0).then_some(output.stats.prompt_tokens);
    for chunk in output.chunks {
        completion.push_chunk(&chunk);
    }
    let prompt_tokens = completion.prompt_tokens.unwrap_or(prompt_tokens);
    match shape {
        ResponseShape::OpenAi => {
            respond_openai_json(&req, &model, job_id, completion, prompt_tokens)
        }
        ResponseShape::Anthropic => {
            respond_anthropic_json(&model, job_id, completion, prompt_tokens)
        }
    }
}

async fn stream_chat(
    state: LocalHttpState,
    req: InferenceRequest,
    model: String,
    task: WorkerTask,
    prompt_tokens: u32,
    shape: ResponseShape,
    mut cancel_on_drop: LocalJobCancel,
) -> Result<Response, AppError> {
    let job_id = task.envelope.job_id;
    let cancel = state.job_cancels.flag(job_id);
    let (tx, rx) = mpsc::unbounded_channel::<StreamEvent>();
    let runtime = state.runtime.clone();
    let mlx = state.mlx.clone();
    let session_cache = state.session_cache.clone();
    let started = Instant::now();
    if state
        .inflight
        .spawn(async move {
            let cancel = cancel.clone();
            let window = Arc::new(Mutex::new(TokenWindow::default()));
            let window_cb = window.clone();
            let deltas = Arc::new(Mutex::new(Some(tx.clone())));
            let (settled_tx, mut settled_rx) =
                tokio::sync::oneshot::channel::<aqd_runtime_llama::GenerationOutput>();
            let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
            let mut gen = tokio::task::spawn_blocking(move || {
                let cancel_prefill = Arc::clone(&cancel);
                let deltas_cb = Arc::clone(&deltas);
                let mut settled_tx = Some(settled_tx);
                let mut release_rx = Some(release_rx);
                let mut callback = move |delta: StreamDelta| {
                    if cancel.load(Ordering::SeqCst) {
                        anyhow::bail!("job cancelled");
                    }
                    if !delta_counts_as_token(&delta) {
                        return Ok(());
                    }
                    note_token(&window_cb, Instant::now());
                    if let Some(tx) = deltas_cb
                        .lock()
                        .unwrap_or_else(|err| err.into_inner())
                        .as_ref()
                    {
                        let _ = tx.send(StreamEvent::Delta(delta));
                    }
                    Ok(())
                };
                let mut on_prefill = move |_prefilled: u32, _total: u32| {
                    if cancel_prefill.load(Ordering::SeqCst) {
                        anyhow::bail!("job cancelled");
                    }
                    Ok(())
                };
                let mut before_free = move |output: &aqd_runtime_llama::GenerationOutput| {
                    if let Some(tx) = settled_tx.take() {
                        let _ = tx.send(output.clone());
                    }
                    deltas.lock().unwrap_or_else(|err| err.into_inner()).take();
                    if let Some(rx) = release_rx.take() {
                        let _ = rx.recv();
                    }
                    Ok(())
                };
                run_local_task(
                    &runtime,
                    mlx.as_deref(),
                    &session_cache,
                    &task,
                    Some(&mut callback),
                    Some(started),
                    Some(&mut on_prefill),
                    Some(&mut before_free),
                )
            });
            let early = tokio::select! {
                joined = &mut gen => Err(joined),
                settled = &mut settled_rx => Ok(settled),
            };
            if let Ok(Ok(stats)) = early {
                let (first_token_at, last_token_at) = {
                    let w = window.lock().unwrap_or_else(|err| err.into_inner());
                    (w.first_token_at, w.last_token_at)
                };
                let completion_tokens = stats.completion_tokens();
                let prompt_tokens = if stats.prompt_tokens > 0 {
                    stats.prompt_tokens
                } else {
                    prompt_tokens
                };
                let (ttft_ms, tpot_ms, tps) =
                    stream_usage_metrics(started, first_token_at, last_token_at, completion_tokens);
                let _ = tx.send(StreamEvent::Stop {
                    finish_reason: stats
                        .parsed
                        .as_ref()
                        .map(|p| {
                            if p.finish_reason.is_empty() {
                                "stop".to_string()
                            } else {
                                p.finish_reason.clone()
                            }
                        })
                        .unwrap_or_else(|| "stop".to_string()),
                    completion_tokens,
                    prompt_tokens,
                    ttft_ms,
                    tpot_ms,
                    tps,
                });
                drop(tx);
                let _ = release_tx.send(());
                let _ = gen.await;
                return;
            }
            let result = match early {
                Err(joined) => joined,
                Ok(Err(_)) => gen.await,
                Ok(Ok(_)) => unreachable!("settled generation returns above"),
            };
            let (first_token_at, last_token_at) = {
                let w = window.lock().unwrap_or_else(|err| err.into_inner());
                (w.first_token_at, w.last_token_at)
            };
            match result {
                Ok(Ok(output)) => {
                    let completion_tokens = output.stats.completion_tokens();
                    let prompt_tokens = if output.stats.prompt_tokens > 0 {
                        output.stats.prompt_tokens
                    } else {
                        prompt_tokens
                    };
                    let (ttft_ms, tpot_ms, tps) = stream_usage_metrics(
                        started,
                        first_token_at,
                        last_token_at,
                        completion_tokens,
                    );
                    let _ = tx.send(StreamEvent::Stop {
                        finish_reason: output
                            .stats
                            .parsed
                            .as_ref()
                            .map(|p| {
                                if p.finish_reason.is_empty() {
                                    "stop".to_string()
                                } else {
                                    p.finish_reason.clone()
                                }
                            })
                            .unwrap_or_else(|| "stop".to_string()),
                        completion_tokens,
                        prompt_tokens,
                        ttft_ms,
                        tpot_ms,
                        tps,
                    });
                }
                Ok(Err(err)) => {
                    let error = err.to_string();
                    let (ttft_ms, tpot_ms, tps) =
                        stream_usage_metrics(started, first_token_at, last_token_at, 0);
                    if error.contains("job cancelled") {
                        let _ = tx.send(StreamEvent::Stop {
                            finish_reason: "cancelled".into(),
                            completion_tokens: 0,
                            prompt_tokens,
                            ttft_ms,
                            tpot_ms,
                            tps,
                        });
                    } else {
                        let _ = tx.send(StreamEvent::Failed {
                            error,
                            completion_tokens: 0,
                            prompt_tokens,
                            ttft_ms,
                            tpot_ms,
                            tps,
                        });
                    }
                }
                Err(err) => {
                    let (ttft_ms, tpot_ms, tps) =
                        stream_usage_metrics(started, first_token_at, last_token_at, 0);
                    let _ = tx.send(StreamEvent::Failed {
                        error: err.to_string(),
                        completion_tokens: 0,
                        prompt_tokens,
                        ttft_ms,
                        tpot_ms,
                        tps,
                    });
                }
            }
        })
        .is_none()
    {
        cancel_on_drop.disarm();
        return Err(AppError::unavailable("worker shutting down"));
    }

    if matches!(shape, ResponseShape::Anthropic) {
        return Ok(local_anthropic_sse(
            rx,
            job_id,
            &model,
            prompt_tokens,
            cancel_on_drop,
        ));
    }

    let created = unix_ts();
    let stream_model = model.clone();
    let mapped = UnboundedReceiverStream::new(rx).map(move |event| {
        let chunk = match event {
            StreamEvent::Delta(delta) => {
                let mut delta_obj = serde_json::Map::new();
                if let Some(content) = delta.content.filter(|s| !s.is_empty()) {
                    delta_obj.insert("content".into(), json!(content));
                }
                if let Some(reasoning) = delta.reasoning_content.filter(|s| !s.is_empty()) {
                    delta_obj.insert("reasoning_content".into(), json!(reasoning));
                } else if let Some(reasoning) = delta.reasoning.filter(|s| !s.is_empty()) {
                    delta_obj.insert("reasoning".into(), json!(reasoning));
                }
                if let Some(tool_calls) = delta.tool_calls {
                    delta_obj.insert("tool_calls".into(), tool_calls);
                }
                json!({
                    "id": format!("chatcmpl-{job_id}"),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": stream_model,
                    "choices": [{ "index": 0, "delta": delta_obj, "finish_reason": null }]
                })
            }
            StreamEvent::Stop {
                finish_reason,
                completion_tokens,
                prompt_tokens,
                ttft_ms,
                tpot_ms,
                tps,
            } => json!({
                "id": format!("chatcmpl-{job_id}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": stream_model,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                "usage": openai_usage(prompt_tokens, completion_tokens, ttft_ms, tpot_ms, tps)
            }),
            StreamEvent::Failed {
                error,
                completion_tokens,
                prompt_tokens,
                ttft_ms,
                tpot_ms,
                tps,
            } => json!({
                "id": format!("chatcmpl-{job_id}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": stream_model,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "error" }],
                "error": { "message": error, "type": "inference_error" },
                "usage": openai_usage(prompt_tokens, completion_tokens, ttft_ms, tpot_ms, tps)
            }),
        };
        Ok::<Event, Infallible>(Event::default().json_data(chunk).unwrap())
    });
    let mapped = CancelOnClientDrop {
        inner: mapped,
        finished: false,
        cancel: cancel_on_drop,
    };

    let mut res = Sse::new(mapped).into_response();
    res.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        "text/event-stream".parse().unwrap(),
    );
    if let Ok(v) = HeaderValue::from_str(&job_id.to_string()) {
        res.headers_mut().insert(HEADER_JOB_ID, v);
    }
    let _ = req;
    Ok(res)
}

struct LocalTaskOutput {
    stats: aqd_runtime_llama::GenerationOutput,
    chunks: Vec<OutputChunk>,
}

fn run_local_task(
    runtime: &StageRuntime,
    mlx: Option<&MlxRuntime>,
    session_cache: &SessionCache,
    task: &WorkerTask,
    mut on_delta: Option<&mut dyn FnMut(StreamDelta) -> anyhow::Result<()>>,
    started: Option<std::time::Instant>,
    on_prefill: Option<&mut dyn FnMut(u32, u32) -> anyhow::Result<()>>,
    before_context_free: Option<
        &mut dyn FnMut(&aqd_runtime_llama::GenerationOutput) -> anyhow::Result<()>,
    >,
) -> anyhow::Result<LocalTaskOutput> {
    if let Some(mlx) = mlx {
        let mut chunks = Vec::new();
        let stats = mlx.run_task_with_options(
            task,
            &mut |delta| {
                if let Some(text) = delta.content.as_ref().filter(|s| !s.is_empty()) {
                    chunks.push(OutputChunk::Content(text.clone()));
                }
                if let Some(text) = delta.reasoning.as_ref().filter(|s| !s.is_empty()) {
                    chunks.push(OutputChunk::Reasoning(text.clone()));
                }
                if let Some(cb) = on_delta.as_mut() {
                    cb(delta)?;
                }
                Ok(())
            },
            Some(session_cache),
            started,
            on_prefill,
            before_context_free,
        )?;
        return Ok(LocalTaskOutput { stats, chunks });
    }
    let stats = runtime.run_task_with_options(
        task,
        on_delta,
        Some(session_cache),
        started,
        on_prefill,
        before_context_free,
    )?;
    Ok(LocalTaskOutput {
        stats,
        chunks: Vec::new(),
    })
}

fn respond_openai_json(
    req: &InferenceRequest,
    model: &str,
    job_id: Uuid,
    completion: JobCompletion,
    prompt_tokens: u32,
) -> Result<Response, AppError> {
    let message = completion.openai_message();
    let finish_reason = completion.finish_reason();
    let completion_tokens = completion.completion_tokens();
    let mut res = Json(json!({
        "id": format!("chatcmpl-{job_id}"),
        "object": "chat.completion",
        "created": unix_ts(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": openai_usage(
            prompt_tokens,
            completion_tokens,
            None,
            None,
            None,
        )
    }))
    .into_response();
    if let Ok(v) = HeaderValue::from_str(&job_id.to_string()) {
        res.headers_mut().insert(HEADER_JOB_ID, v);
    }
    let _ = req;
    Ok(res)
}

fn respond_anthropic_json(
    model: &str,
    job_id: Uuid,
    completion: JobCompletion,
    prompt_tokens: u32,
) -> Result<Response, AppError> {
    let output_tokens = completion.completion_tokens();
    let input_tokens = completion.prompt_tokens.unwrap_or(prompt_tokens);
    let body = anthropic_message_response(
        &anthropic_message_id(job_id),
        model,
        &completion,
        input_tokens,
        output_tokens,
    );
    let mut res = Json(body).into_response();
    if let Ok(v) = HeaderValue::from_str(&job_id.to_string()) {
        res.headers_mut().insert(HEADER_JOB_ID, v);
    }
    Ok(res)
}

fn local_anthropic_sse(
    rx: mpsc::UnboundedReceiver<StreamEvent>,
    job_id: Uuid,
    model: &str,
    prompt_tokens: u32,
    cancel_on_drop: LocalJobCancel,
) -> Response {
    let mut encoder = AnthropicStreamEncoder::new(
        anthropic_message_id(job_id),
        model.to_string(),
        prompt_tokens,
    );
    let mut pending = VecDeque::from(encoder.start());
    let mut source = UnboundedReceiverStream::new(rx);
    let mut finished = false;
    let stream = poll_fn(move |cx| loop {
        if let Some(event) = pending.pop_front() {
            let sse = Event::default()
                .event(event.event)
                .json_data(event.data)
                .unwrap();
            return Poll::Ready(Some(Ok::<Event, Infallible>(sse)));
        }
        if finished {
            return Poll::Ready(None);
        }
        match Pin::new(&mut source).poll_next(cx) {
            Poll::Pending => return Poll::Pending,
            Poll::Ready(None) => {
                pending.extend(encoder.finish_dangling());
                finished = true;
            }
            Poll::Ready(Some(event)) => {
                let terminal =
                    matches!(event, StreamEvent::Stop { .. } | StreamEvent::Failed { .. });
                pending.extend(encoder.push(local_stream_input(&event, prompt_tokens)));
                if terminal {
                    finished = true;
                }
            }
        }
    });
    let stream = CancelOnClientDrop {
        inner: stream,
        finished: false,
        cancel: cancel_on_drop,
    };
    let mut res = Sse::new(stream).into_response();
    res.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        "text/event-stream".parse().unwrap(),
    );
    if let Ok(v) = HeaderValue::from_str(&job_id.to_string()) {
        res.headers_mut().insert(HEADER_JOB_ID, v);
    }
    res
}

fn local_stream_input(event: &StreamEvent, prompt_tokens: u32) -> AnthropicStreamInput<'_> {
    match event {
        StreamEvent::Delta(delta) => AnthropicStreamInput::Delta(delta),
        StreamEvent::Stop {
            finish_reason,
            completion_tokens,
            prompt_tokens: reported,
            ttft_ms,
            tpot_ms,
            tps,
        } => AnthropicStreamInput::Stop {
            finish_reason,
            output_tokens: *completion_tokens,
            input_tokens: Some(if *reported > 0 {
                *reported
            } else {
                prompt_tokens
            }),
            ttft_ms: *ttft_ms,
            tpot_ms: *tpot_ms,
            tps: *tps,
        },
        StreamEvent::Failed { error, .. } => AnthropicStreamInput::Failed { message: error },
    }
}

enum StreamEvent {
    Delta(StreamDelta),
    Stop {
        finish_reason: String,
        completion_tokens: u32,
        prompt_tokens: u32,
        ttft_ms: Option<u64>,
        tpot_ms: Option<f64>,
        tps: Option<f64>,
    },
    Failed {
        error: String,
        completion_tokens: u32,
        prompt_tokens: u32,
        ttft_ms: Option<u64>,
        tpot_ms: Option<f64>,
        tps: Option<f64>,
    },
}

#[derive(Default)]
struct TokenWindow {
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
}

fn delta_counts_as_token(delta: &StreamDelta) -> bool {
    delta.content.as_ref().is_some_and(|s| !s.is_empty())
        || delta.reasoning.as_ref().is_some_and(|s| !s.is_empty())
        || delta
            .reasoning_content
            .as_ref()
            .is_some_and(|s| !s.is_empty())
        || delta.tool_calls.is_some()
}

fn note_token(window: &Mutex<TokenWindow>, now: Instant) {
    let mut window = window.lock().unwrap_or_else(|err| err.into_inner());
    if window.first_token_at.is_none() {
        window.first_token_at = Some(now);
    }
    window.last_token_at = Some(now);
}

fn decode_window_ms(first: Option<Instant>, last: Option<Instant>) -> Option<u64> {
    let first = first?;
    let last = last?;
    let ms = last.saturating_duration_since(first).as_millis() as u64;
    (ms > 0).then_some(ms)
}

/// Same clock as the gateway: TTFT = start→first token, TPS/TPOT = first→last token.
fn stream_usage_metrics(
    started: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    completion_tokens: u32,
) -> (Option<u64>, Option<f64>, Option<f64>) {
    let ttft_ms = first_token_at.map(|t| t.duration_since(started).as_millis() as u64);
    let decode_ms = decode_window_ms(first_token_at, last_token_at);
    (
        ttft_ms,
        decode_ms.and_then(|ms| compute_decode_tpot_ms(completion_tokens, ms)),
        decode_ms.and_then(|ms| compute_decode_tps(completion_tokens, ms)),
    )
}

fn openai_usage(
    prompt_tokens: u32,
    completion_tokens: u32,
    ttft_ms: Option<u64>,
    tpot_ms: Option<f64>,
    tps: Option<f64>,
) -> serde_json::Value {
    let total_tokens = prompt_tokens.saturating_add(completion_tokens);
    let mut usage = serde_json::Map::new();
    usage.insert("prompt_tokens".into(), json!(prompt_tokens));
    usage.insert("completion_tokens".into(), json!(completion_tokens));
    usage.insert("total_tokens".into(), json!(total_tokens));
    if let Some(ttft_ms) = ttft_ms {
        usage.insert("ttft_ms".into(), json!(ttft_ms));
    }
    if let Some(tpot_ms) = tpot_ms {
        usage.insert("tpot_ms".into(), json!(tpot_ms));
    }
    if let Some(tps) = tps {
        usage.insert("tps".into(), json!(tps));
    }
    serde_json::Value::Object(usage)
}

pub(crate) fn local_worker_task(
    req: &InferenceRequest,
    model: &str,
    max_tokens: u32,
    session_id: Option<String>,
    cache_key: Option<String>,
    stream: bool,
) -> WorkerTask {
    let job_id = Uuid::new_v4();
    let now = Utc::now();
    WorkerTask {
        envelope: JobEnvelope {
            protocol_version: PROTOCOL_VERSION,
            job_id,
            network_id: Uuid::nil(),
            model_id: model.to_string(),
            plan_kind: PlanKind::SingleNode,
            stages: Vec::new(),
            prompt_hash: String::new(),
            max_tokens,
            created_at: now,
            expires_at: now + chrono::Duration::hours(1),
            gateway_key_id: String::new(),
            signature: String::new(),
        },
        messages: req.messages.clone(),
        stage_index: 0,
        wire: None,
        stream,
        session_id,
        cache_key,
        reasoning: req.reasoning.clone(),
        reasoning_effort: req.reasoning_effort,
        enable_thinking: req.enable_thinking,
        extract_reasoning: req.extract_reasoning,
        thinking_budget: req.thinking_budget,
        chat_template_kwargs: req.chat_template_kwargs.clone(),
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        min_p: req.min_p,
        repeat_penalty: req.repeat_penalty,
        frequency_penalty: req.frequency_penalty,
        presence_penalty: req.presence_penalty,
        seed: req.seed,
        stop: req.stop.clone(),
        tools: req.tools.clone(),
        tool_choice: req.tool_choice.clone(),
        parallel_tool_calls: req.parallel_tool_calls,
        signature: String::new(),
    }
}

fn resolve_session_id(headers: &HeaderMap, req: &InferenceRequest) -> Option<String> {
    headers
        .get(HEADER_SESSION_ID)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| req.session_id.clone().filter(|s| !s.is_empty()))
}

fn model_matches(served: &str, requested: &str) -> bool {
    served == requested
}

fn local_capabilities(state: &LocalHttpState) -> ModelCapabilities {
    ModelCapabilities::local_full(
        state.manifest.as_ref().is_some_and(supports_layer_split),
        state.manifest.as_ref().is_some_and(|m| m.is_moe()),
        state.n_ctx,
    )
}

fn model_entry(state: &LocalHttpState) -> ModelListEntry {
    ModelListEntry::new(
        state.model_id.clone(),
        local_capabilities(state),
    )
    .with_format(if state.mlx.is_some() { "mlx" } else { "gguf" })
}

fn model_detail(state: &LocalHttpState) -> ModelDetailResponse {
    ModelDetailResponse::new(
        state.model_id.clone(),
        local_capabilities(state),
        state
            .manifest
            .as_ref()
            .and_then(|m| serde_json::to_value(m).ok()),
        state.manifest.as_ref().map(|m| m.openai_summary()),
    )
}

fn estimate_prompt_tokens(messages: &[ChatMessage]) -> u32 {
    let chars: usize = messages.iter().map(ChatMessage::content_len).sum();
    u32::try_from((chars / 4).max(1)).unwrap_or(u32::MAX)
}

fn unix_ts() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

struct AppError {
    status: StatusCode,
    message: String,
}

impl AppError {
    fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }
    fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }
    fn unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: msg.into(),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        let body = json!({ "error": { "message": self.message, "type": "invalid_request_error" } });
        (self.status, Json(body)).into_response()
    }
}

struct AnthropicRouteError(AppError);

impl IntoResponse for AnthropicRouteError {
    fn into_response(self) -> Response {
        let status = self.0.status;
        let body = anthropic_error_body(status.as_u16(), &self.0.message);
        (status, Json(body)).into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_request_cancels_like_the_cancel_route() {
        let cancels = Arc::new(crate::JobCancels::new());
        let job_id = Uuid::new_v4();
        let flag = cancels.flag(job_id);
        {
            let _guard = LocalJobCancel::arm(cancels.clone(), None, job_id);
            assert!(!flag.load(Ordering::SeqCst));
        }
        assert!(flag.load(Ordering::SeqCst));
    }

    #[test]
    fn finished_request_does_not_cancel() {
        let cancels = Arc::new(crate::JobCancels::new());
        let job_id = Uuid::new_v4();
        let flag = cancels.flag(job_id);
        let mut guard = LocalJobCancel::arm(cancels, None, job_id);
        guard.disarm();
        drop(guard);
        assert!(!flag.load(Ordering::SeqCst));
    }

    #[test]
    fn stream_usage_uses_first_to_last_token_window() {
        let started = Instant::now();
        let first = started + Duration::from_millis(200);
        let last = first + Duration::from_millis(800);
        let (ttft_ms, tpot_ms, tps) = stream_usage_metrics(started, Some(first), Some(last), 80);
        assert_eq!(ttft_ms, Some(200));
        assert_eq!(tpot_ms, Some(10.0));
        let tps = tps.expect("tps");
        assert!((tps - 100.0).abs() < f64::EPSILON);

        let same = started + Duration::from_millis(50);
        let (ttft_ms, tpot_ms, tps) = stream_usage_metrics(started, Some(same), Some(same), 12);
        assert_eq!(ttft_ms, Some(50));
        assert!(tpot_ms.is_none());
        assert!(tps.is_none());
    }

    #[test]
    fn openai_usage_includes_gateway_timing_fields() {
        let usage = openai_usage(10, 80, Some(200), Some(10.0), Some(100.0));
        assert_eq!(usage["prompt_tokens"], 10);
        assert_eq!(usage["completion_tokens"], 80);
        assert_eq!(usage["total_tokens"], 90);
        assert_eq!(usage["ttft_ms"], 200);
        assert_eq!(usage["tpot_ms"], 10.0);
        assert_eq!(usage["tps"], 100.0);
    }

    #[test]
    fn local_task_copies_openai_fields() {
        let req = InferenceRequest {
            model: "tiny".into(),
            messages: vec![ChatMessage::user_text("hello")],
            max_tokens: Some(16),
            stream: Some(true),
            session_id: Some("s1".into()),
            cache_key: None,
            reasoning: None,
            reasoning_effort: None,
            enable_thinking: None,
            extract_reasoning: None,
            thinking_budget: None,
            chat_template_kwargs: None,
            temperature: Some(0.2),
            top_p: None,
            top_k: None,
            min_p: None,
            repeat_penalty: None,
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            stop: None,
            tools: None,
            tool_choice: None,
            parallel_tool_calls: None,
        };
        let task = local_worker_task(&req, "tiny", 16, Some("s1".into()), Some("s1".into()), true);
        assert_eq!(task.envelope.model_id, "tiny");
        assert_eq!(task.envelope.plan_kind, PlanKind::SingleNode);
        assert_eq!(task.envelope.max_tokens, 16);
        assert!(task.stream);
        assert_eq!(task.session_id.as_deref(), Some("s1"));
        assert_eq!(task.cache_key.as_deref(), Some("s1"));
        assert_eq!(task.temperature, Some(0.2));
        assert_eq!(task.messages.len(), 1);
    }

    #[test]
    fn prompt_token_estimate_is_at_least_one() {
        assert_eq!(estimate_prompt_tokens(&[]), 1);
        let long = ChatMessage::user_text("abcd".repeat(20));
        assert!(estimate_prompt_tokens(&[long]) >= 20);
    }

    #[test]
    fn local_models_list_matches_gateway_shape() {
        let entry = ModelListEntry::new(
            "qwen2.5-0.5b-instruct-q4_k_m",
            ModelCapabilities::local_full(false, false, 8192),
        )
        .with_format("gguf");
        let body = serde_json::to_value(ModelListResponse::new(vec![entry])).unwrap();
        assert_eq!(body["object"], "list");
        let row = &body["data"][0];
        assert_eq!(row["id"], "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!(row["object"], "model");
        assert_eq!(row["owned_by"], "aqd");
        assert!(row.get("in_catalog").is_none());
        assert_eq!(row["format"], "gguf");
        assert_eq!(row["capabilities"]["workers_online"], 1);
        assert_eq!(row["capabilities"]["workers_online_full"], 1);
        assert_eq!(row["capabilities"]["max_context"], 8192);
        assert_eq!(row["capabilities"]["fit"], "single_node");
        assert_eq!(row["capabilities"]["split"], false);
        assert_eq!(row["capabilities"]["moe"], false);
        assert!(row["capabilities"].get("workers_online_by_stage").is_none());
    }

    #[test]
    fn local_model_detail_matches_gateway_shape() {
        let detail = ModelDetailResponse::new(
            "qwen2.5-0.5b-instruct-q4_k_m",
            ModelCapabilities::local_full(false, false, 8192),
            None,
            None,
        );
        let body = serde_json::to_value(&detail).unwrap();
        assert_eq!(body["id"], "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!(body["object"], "model");
        assert_eq!(body["owned_by"], "aqd");
        assert_eq!(body["capabilities"]["workers_online"], 1);
        assert_eq!(body["capabilities"]["max_context"], 8192);
        assert!(body.get("manifest").is_none());
        assert!(body.get("manifest_summary").is_none());
    }
}
