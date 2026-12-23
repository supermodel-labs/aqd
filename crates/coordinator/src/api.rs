use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use aqd_crypto::{build_envelope, decode_public_key, hash_prompt, worker_id_from_public_key};
use aqd_model_package::{supports_layer_split, ModelPackageManifest};
use aqd_proto::{
    EnrollmentRequest, EnrollmentResponse, InferenceRequest, JobCompletion, ModelListResponse,
    PlanKind, ReasoningOptions, StageWireConfig, WorkerTask,
};
use axum::{
    extract::{DefaultBodyLimit, Path, State},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::{sse::Event, IntoResponse, Response, Sse},
    routing::{get, post},
    Json, Router,
};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use futures::Stream;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_stream::StreamExt as _;
use tower_http::trace::TraceLayer;
use uuid::Uuid;

use crate::admission;
use crate::catalog;
use crate::hooks::{Caller, JobStart, Rejection, SessionPin};
use crate::job_activity;
use crate::planner::{
    n_ctx_for_plan, plan_inference_packages, worker_load_counts, InferencePlan, PlannerConfig,
};
use crate::scheduler::{self, JobWaiterResult, StreamEvent, CLIENT_CANCEL_REASON};
use crate::state::{GatewayState, RegisteredWorker};
use crate::wire::{downstream_wire_from_edge, final_wire_from_edge, wire_edges_for_stages};
use crate::workers;
use aqd_proto::usage::estimate_prompt_tokens;

use crate::SharedState;

fn fresh_worker_map(
    s: &GatewayState,
) -> std::collections::HashMap<Uuid, aqd_proto::WorkerHeartbeat> {
    workers::fresh_workers(&s.workers, &s.worker_last_seen)
}

/// Response header naming the job (for cancel and lookups).
pub const HEADER_JOB_ID: &str = "x-aqd-job-id";
/// Request header that keeps a conversation on the workers holding its KV cache.
pub const HEADER_SESSION_ID: &str = "x-session-id";

/// Fresh workers this caller may use, as the hub decides ([`crate::Hooks::worker_eligible`]). No caller: none.
fn fresh_worker_map_for(
    s: &GatewayState,
    caller: Option<&Caller>,
) -> std::collections::HashMap<Uuid, aqd_proto::WorkerHeartbeat> {
    let Some(caller) = caller else {
        return Default::default();
    };
    fresh_worker_map(s)
        .into_iter()
        .filter(|(worker_id, _)| {
            s.registered
                .get(worker_id)
                .is_some_and(|worker| s.hooks.worker_eligible(caller, worker))
        })
        .collect()
}

/// The caller for read-only routes (model listing); `None` when the hub does not recognise them.
/// The caller for a read that anyone may make (the model list): none when no credentials are sent, so the list
/// shows no workers. Credentials that are sent but rejected (a wrong API key) are an error, not an empty list.
async fn caller_from_headers(state: &SharedState, headers: &HeaderMap) -> Result<Option<Caller>, AppError> {
    let hooks = state.read().await.hooks.clone();
    match hooks.caller(headers).await {
        Ok(caller) => Ok(Some(caller)),
        Err(Rejection::Unauthorized(msg)) if headers.contains_key(axum::http::header::AUTHORIZATION) => {
            Err(AppError::unauthorized(msg))
        }
        Err(_) => Ok(None),
    }
}

/// Gate a request on the hub's hooks: hostname, then caller.
async fn admit_caller(state: &SharedState, headers: &HeaderMap) -> Result<Caller, AppError> {
    let hooks = state.read().await.hooks.clone();
    let reject = |rejection| match rejection {
        Rejection::Unauthorized(msg) => AppError::unauthorized(msg),
        Rejection::NotServedHere(msg) => AppError::not_found(msg),
    };
    hooks.check_host(headers).map_err(reject)?;
    hooks.caller(headers).await.map_err(reject)
}

/// Replay-protection window for a signed job envelope (checked when the worker
/// accepts the task). Covers max admission queue wait plus a start grace.
fn envelope_accept_ttl() -> Duration {
    admission::ADMISSION_WAIT + Duration::from_secs(600)
}

/// In-flight layer-split wire auth must outlive long generations. Bound to job_id.
const WIRE_AUTH_TTL: Duration = Duration::from_secs(86_400);

/// Agent chat can include browser snapshots / tool transcripts larger than Axum's
/// default 2 MiB JSON body limit.
const CHAT_BODY_LIMIT_BYTES: usize = 32 * 1024 * 1024;

/// The coordinator's routes: models, chat, enroll, cancel and health.
pub fn router(state: SharedState) -> Router {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/models/{model_id}", get(get_model))
        .route(
            "/v1/chat/completions",
            post(chat_completions).layer(DefaultBodyLimit::max(CHAT_BODY_LIMIT_BYTES)),
        )
        .route("/v1/enroll", post(enroll))
        .route("/v1/jobs/{job_id}/cancel", post(cancel_job))
        .route("/healthz", get(|| async { "ok" }))
        .with_state(state)
}

pub async fn serve(listen: String, app: Router) -> anyhow::Result<()> {
    let app = app.layer(TraceLayer::new_for_http());
    let listener = tokio::net::TcpListener::bind(&listen).await?;
    tracing::info!(%listen, "listening for OpenAI-compatible HTTP");
    axum::serve(listener, app).await?;
    Ok(())
}

async fn list_models(
    State(state): State<SharedState>,
    headers: HeaderMap,
) -> Result<Json<ModelListResponse>, AppError> {
    let caller = caller_from_headers(&state, &headers).await?;
    let s = state.read().await;
    let curated = s.hooks.curated_catalog();
    let hooks = s.hooks.clone();
    let data = catalog::list_model_entries(
        &s.models_with(curated.as_deref()),
        &fresh_worker_map_for(&s, caller.as_ref()),
        s.n_ctx,
        &|w, e| hooks.worker_trusted(w, e),
    );
    Ok(Json(ModelListResponse::new(data)))
}

async fn get_model(
    State(state): State<SharedState>,
    Path(model_id): Path<String>,
    headers: HeaderMap,
) -> Result<Json<catalog::ModelDetailResponse>, AppError> {
    let caller = caller_from_headers(&state, &headers).await?;
    let s = state.read().await;
    let curated = s.hooks.curated_catalog();
    let hooks = s.hooks.clone();
    catalog::model_detail(
        &s.models_with(curated.as_deref()),
        &fresh_worker_map_for(&s, caller.as_ref()),
        &model_id,
        s.n_ctx,
        &|w, e| hooks.worker_trusted(w, e),
    )
    .map(Json)
    .ok_or_else(|| AppError::not_found(format!("model {model_id} not found")))
}

async fn enroll(
    State(state): State<SharedState>,
    Json(req): Json<EnrollmentRequest>,
) -> Result<Json<EnrollmentResponse>, AppError> {
    let mut s = state.write().await;
    let payload = s
        .issuer
        .verify(&req.token, s.network_id, s.enrollment_epoch)
        .map_err(|e| AppError::bad_request(e.to_string()))?;

    let public_key = decode_public_key(&req.worker_public_key)
        .map_err(|e| AppError::bad_request(e.to_string()))?;
    let worker_id = worker_id_from_public_key(&public_key);

    let cache_type = req
        .cache_type
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|s| s.parse::<aqd_model_package::KvCacheDtype>().ok())
        .unwrap_or(aqd_model_package::DEFAULT_KV_CACHE_DTYPE)
        .to_string();

    s.register_worker(
        worker_id,
        RegisteredWorker {
            iroh_endpoint_id: req.iroh_endpoint_id.clone(),
            pipeline_stage: req.pipeline_stage,
            claims: payload.claims,
            cache_type: cache_type.clone(),
        },
    );

    tracing::info!(
        %worker_id,
        hostname = %req.hostname,
        iroh = %req.iroh_endpoint_id,
        pipeline_stage = ?req.pipeline_stage,
        %cache_type,
        "worker enrolled with node-bound identity"
    );

    Ok(Json(EnrollmentResponse {
        network_id: s.network_id,
        worker_id,
        control_addr: s.control_hub.control_addr().await,
        gateway_public_key: B64.encode(s.keys.verifying_key().as_bytes()),
        gateway_key_id: s.keys.key_id.clone(),
    }))
}

/// Stop an in-flight streaming job and emit a final SSE chunk with usage.
async fn cancel_job(
    State(state): State<SharedState>,
    Path(job_id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<Json<serde_json::Value>, AppError> {
    let caller = admit_caller(&state, &headers).await?;
    // Only the caller that started a job may cancel it.
    let allowed = {
        let s = state.read().await;
        s.active_jobs
            .get(&job_id)
            .map(|job| job.caller_ref == caller.caller_ref)
    };
    match allowed {
        Some(true) => {}
        Some(false) | None => {
            return Err(AppError::not_found(format!("job {job_id} not found")));
        }
    }

    scheduler::abort_job(&state, job_id, CLIENT_CANCEL_REASON).await;
    Ok(Json(json!({ "ok": true, "job_id": job_id })))
}

async fn chat_completions(
    State(state): State<SharedState>,
    headers: HeaderMap,
    Json(req): Json<InferenceRequest>,
) -> Result<Response, AppError> {
    let caller = admit_caller(&state, &headers).await?;

    let session_id = resolve_session_id(&headers, &req);
    let cache_key = req.cache_key.clone().or_else(|| session_id.clone());

    // Model allowlists and rate limits belong to the hub (its hooks); the coordinator exposes catalog and
    // live inventory facts only.
    let (caller_ref, hub) = (caller.caller_ref.clone(), caller.hub.clone());

    let model = {
        let s = state.read().await;
        if !req.model.is_empty() {
            req.model.clone()
        } else if !s.default_model.is_empty() {
            s.default_model.clone()
        } else {
            String::new()
        }
    };

    if model.is_empty() {
        return Err(AppError::bad_request(
            "model is required (workers advertise models via heartbeat after join)",
        ));
    }

    if ReasoningOptions::extract_fields_conflict(&req) {
        return Err(AppError::bad_request(
            "extract_reasoning and reasoning.exclude disagree",
        ));
    }

    let packages = packages_for_model(&state, &model).await;
    if let Some(manifest) = aqd_model_package::primary_package(&packages).cloned() {
        let (gateway_n_ctx, force_split, max_stage_rtt_ms) = {
            let s = state.read().await;
            (s.n_ctx, s.force_split, s.max_stage_rtt_ms)
        };

        if force_split && !supports_layer_split(&manifest) && !manifest.is_moe() {
            return Err(AppError::bad_request(
                "force-split requires model-package.json with valid_split_layers or moe_layers",
            ));
        }

        let (plan, manifest) = {
            let s = state.read().await;
            let session_pin = if let Some(ref sid) = session_id {
                s.hooks
                    .session_pin(&caller_ref, sid)
                    .await
                    .filter(|pin| pin.model_id == model)
            } else {
                None
            };
            let preferred_worker_id = session_pin.as_ref().map(|pin| pin.worker_id);
            let preferred_pipeline = session_pin.and_then(|pin| pin.pipeline_stages);
            let worker_load = worker_load_counts(&s.active_jobs);
            let hooks = s.hooks.clone();
            let curated = hooks.curated_catalog();
            let models = s.models_with(curated.as_deref());
            // Only workers the hub lets this caller use.
            let fresh = fresh_worker_map_for(&s, Some(&caller));
            let config = PlannerConfig {
                n_ctx: gateway_n_ctx,
                force_split,
                max_stages: 4,
                max_stage_rtt_ms,
                preferred_worker_id,
                preferred_pipeline,
                force_moe_split: false,
            };
            let trusted = |w: &aqd_proto::WorkerHeartbeat, e: &aqd_proto::ModelInventoryEntry| {
                hooks.worker_trusted(w, e)
            };
            let plan_with =
                |workers: &std::collections::HashMap<Uuid, aqd_proto::WorkerHeartbeat>,
                 packages: &[ModelPackageManifest]| {
                    plan_inference_packages(
                        workers,
                        &s.registered,
                        packages,
                        &config,
                        &trusted,
                        &worker_load,
                    )
                };
            let (_, from_curated) = models.packages(&fresh, &model);
            let first = plan_with(&fresh, &packages);
            // A curated package is the trusted source: every trusted worker holds exactly its weights. Without one,
            // only pair workers whose announced packages describe the same weights, planning each group from its
            // own manifest.
            let chosen = match first {
                Some(plan)
                    if from_curated || split_shares_weights(&models, &model, &plan, &manifest) =>
                {
                    Some((plan, manifest.clone()))
                }
                _ => catalog::weight_groups(&models, &fresh, &model)
                    .into_iter()
                    .find_map(|group| {
                        let (group_packages, _) = models.packages(&group, &model);
                        let group_manifest =
                            aqd_model_package::primary_package(&group_packages)?.clone();
                        plan_with(&group, &group_packages).map(|plan| (plan, group_manifest))
                    }),
            };
            chosen.ok_or_else(|| {
                AppError::service_unavailable(format!("no workers available for model {model}"))
            })?
        };

        let max_tokens = {
            let s = state.read().await;
            let n_ctx = n_ctx_for_plan(&fresh_worker_map(&s), &plan, gateway_n_ctx);
            resolve_max_tokens(&req, n_ctx)?
        };

        return dispatch_plan(
            &state,
            &req,
            &model,
            &manifest,
            plan,
            max_tokens,
            &caller_ref,
            &hub,
            session_id,
            cache_key,
        )
        .await;
    }

    let (worker_id, max_tokens) = {
        let s = state.read().await;
        let workers = fresh_worker_map(&s);
        let worker_id = workers
            .values()
            .filter(|w| w.model_inventory.iter().any(|m| m.model_id == model))
            .max_by_key(|w| w.available_bytes)
            .map(|w| w.worker_id)
            .ok_or_else(|| {
                AppError::service_unavailable(format!("no workers available for model {model}"))
            })?;
        let n_ctx = workers
            .get(&worker_id)
            .map(|w| w.n_ctx_max)
            .unwrap_or(s.n_ctx);
        let max_tokens = resolve_max_tokens(&req, n_ctx)?;
        (worker_id, max_tokens)
    };

    dispatch_plan(
        &state,
        &req,
        &model,
        &ModelPackageManifest {
            model_id: model.clone(),
            family: String::new(),
            total_bytes: 0,
            n_layers: 0,
            hidden_dim: 0,
            n_kv_heads: 0,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 0,
            shards: vec![],
            valid_split_layers: vec![],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: None,
            engine: None,
            weight_samples: vec![],
            source_weights: None,
        },
        InferencePlan::SingleNode { worker_id },
        max_tokens,
        &caller_ref,
        &hub,
        session_id,
        cache_key,
    )
    .await
}

fn resolve_session_id(headers: &HeaderMap, req: &InferenceRequest) -> Option<String> {
    headers
        .get(HEADER_SESSION_ID)
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| req.session_id.clone().filter(|s| !s.is_empty()))
}

fn resolve_max_tokens(req: &InferenceRequest, n_ctx: u32) -> Result<u32, AppError> {
    let prompt_tokens = estimate_prompt_tokens(&req.messages);
    aqd_proto::usage::resolve_max_tokens_from_estimate(req.max_tokens, n_ctx, prompt_tokens)
        .map_err(AppError::bad_request)
}

async fn dispatch_plan(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    manifest: &ModelPackageManifest,
    plan: InferencePlan,
    max_tokens: u32,
    caller_ref: &str,
    hub: &serde_json::Value,
    session_id: Option<String>,
    cache_key: Option<String>,
) -> Result<Response, AppError> {
    match plan {
        InferencePlan::SingleNode { worker_id } => {
            run_single_node(
                state,
                req,
                model,
                worker_id,
                max_tokens,
                caller_ref,
                hub,
                session_id,
                cache_key,
            )
            .await
        }
        InferencePlan::LayerSplit { stages, plan_kind } => {
            run_pipeline(
                state,
                req,
                model,
                manifest,
                stages,
                plan_kind,
                max_tokens,
                caller_ref,
                hub,
                session_id,
                cache_key,
            )
            .await
        }
        InferencePlan::MoeSplit { stages } => {
            run_moe(
                state,
                req,
                model,
                stages,
                max_tokens,
                caller_ref,
                hub,
                session_id,
                cache_key,
            )
            .await
        }
    }
}

fn sign_task(
    state: &GatewayState,
    envelope: aqd_proto::JobEnvelope,
    req: &InferenceRequest,
    stage_index: u32,
    wire: Option<StageWireConfig>,
    session_id: Option<String>,
    cache_key: Option<String>,
) -> WorkerTask {
    state.keys.sign_worker_task(WorkerTask {
        envelope,
        messages: req.messages.clone(),
        stage_index,
        wire,
        stream: req.stream.unwrap_or(false),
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
    })
}

/// Whether `plan` is single-machine, or a split whose stage workers all announced the same weights as `manifest`.
fn split_shares_weights(
    models: &catalog::Models<'_>,
    model: &str,
    plan: &InferencePlan,
    manifest: &ModelPackageManifest,
) -> bool {
    let stages = match plan {
        InferencePlan::SingleNode { .. } => return true,
        InferencePlan::LayerSplit { stages, .. } | InferencePlan::MoeSplit { stages } => stages,
    };
    let Some(expected) = catalog::weights_key(manifest) else {
        return false;
    };
    stages.iter().all(|stage| {
        models.weights_of(stage.worker_id, model).as_deref() == Some(expected.as_str())
    })
}

/// Packages to plan `model` with: the hub's curated ones, else what workers announced, else heartbeat info.
async fn packages_for_model(state: &SharedState, model: &str) -> Vec<ModelPackageManifest> {
    let s = state.read().await;
    let curated = s.hooks.curated_catalog();
    s.models_with(curated.as_deref())
        .packages(&fresh_worker_map(&s), model)
        .0
}

async fn run_single_node(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    worker_id: Uuid,
    max_tokens: u32,
    caller_ref: &str,
    hub: &serde_json::Value,
    session_id: Option<String>,
    cache_key: Option<String>,
) -> Result<Response, AppError> {
    let (job_id, task, stages) = {
        let s = state.read().await;
        let prompt_hash = hash_prompt(&req.messages);
        let stages = vec![aqd_proto::StageAssignment {
            worker_id,
            layer_start: 0,
            layer_end: u32::MAX,
            expert_start: None,
            expert_end: None,
        }];
        let envelope = build_envelope(
            &s.keys,
            s.network_id,
            model,
            prompt_hash.clone(),
            max_tokens,
            stages.clone(),
            PlanKind::SingleNode,
            envelope_accept_ttl(),
        );
        let job_id = envelope.job_id;
        persist_job(
            &s,
            &envelope,
            &prompt_hash,
            &stages,
            caller_ref,
            hub,
            estimate_prompt_tokens(&req.messages),
        )
        .map_err(|e| AppError::internal(e.to_string()))?;
        let task = sign_task(
            &s,
            envelope,
            req,
            0,
            None,
            session_id.clone(),
            cache_key.clone(),
        );
        (job_id, task, stages)
    };

    let session_pin = session_id
        .as_ref()
        .map(|_| build_session_pin(model, &stages));
    execute_job(
        state,
        req,
        model,
        job_id,
        task,
        stages,
        caller_ref,
        hub,
        session_id,
        session_pin,
    )
    .await
}

async fn run_pipeline(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    manifest: &ModelPackageManifest,
    stages: Vec<aqd_proto::StageAssignment>,
    plan_kind: PlanKind,
    max_tokens: u32,
    caller_ref: &str,
    hub: &serde_json::Value,
    session_id: Option<String>,
    cache_key: Option<String>,
) -> Result<Response, AppError> {
    let hidden_dim = manifest.hidden_dim;
    let final_index = stages.len() as u32 - 1;
    // Gate on stage 0 only so a busy stage-1 decode does not block the next prefill.
    let gate_slots = {
        let s = state.read().await;
        crate::admission::gate_slots_for_stages(&stages, &s.workers)
    };

    let (job_id, envelope) = {
        let s = state.read().await;
        let prompt_hash = hash_prompt(&req.messages);
        let envelope = build_envelope(
            &s.keys,
            s.network_id,
            model,
            prompt_hash.clone(),
            max_tokens,
            stages.clone(),
            plan_kind,
            envelope_accept_ttl(),
        );
        persist_job(
            &s,
            &envelope,
            &prompt_hash,
            &stages,
            caller_ref,
            hub,
            estimate_prompt_tokens(&req.messages),
        )
        .map_err(|e| AppError::internal(e.to_string()))?;
        (envelope.job_id, envelope)
    };

    let prompt_tokens = estimate_prompt_tokens(&req.messages);
    let streaming = req.stream.unwrap_or(false);
    scheduler::register_active_job(
        state,
        job_id,
        model.to_string(),
        stages.clone(),
        caller_ref.to_string(),
        hub.clone(),
        prompt_tokens,
        streaming,
    )
    .await;
    scheduler::mark_job_running(state, job_id).await;
    let receivers = prepare_job_receivers(job_id, streaming).await;

    let session_pin = session_id
        .as_ref()
        .map(|_| build_session_pin(model, &stages));

    if streaming {
        spawn_stream_accounting(
            state.clone(),
            req.clone(),
            model.to_string(),
            job_id,
            caller_ref.to_string(),
            session_id.clone(),
            session_pin,
            receivers.done_rx,
        );
        let stream_rx = receivers
            .stream_rx
            .expect("streaming receivers must include stream_rx");
        let state_bg = state.clone();
        let req_bg = req.clone();
        let session_id_bg = session_id.clone();
        let cache_key_bg = cache_key.clone();
        tokio::spawn(async move {
            if let Err(err) = crate::admission::acquire(job_id, &gate_slots).await {
                scheduler::abort_job(&state_bg, job_id, err.to_string()).await;
                return;
            }
            job_activity::mark_job_admitted(job_id).await;
            if let Err(err) = start_layer_split_pipeline(
                &state_bg,
                &req_bg,
                job_id,
                envelope,
                stages,
                hidden_dim,
                final_index,
                session_id_bg,
                cache_key_bg,
            )
            .await
            {
                scheduler::abort_job(&state_bg, job_id, err).await;
            }
        });
        return build_sse_response(state, req, model, job_id, stream_rx).await;
    }

    if let Err(err) = crate::admission::acquire(job_id, &gate_slots).await {
        return Err(abort_registered_job(state, job_id, err, false).await);
    }
    job_activity::mark_job_admitted(job_id).await;
    if let Err(err) = start_layer_split_pipeline(
        state,
        req,
        job_id,
        envelope,
        stages,
        hidden_dim,
        final_index,
        session_id.clone(),
        cache_key,
    )
    .await
    {
        return Err(abort_registered_job(state, job_id, err, false).await);
    }

    finish_job_with_receivers(
        state,
        req,
        model,
        job_id,
        caller_ref,
        session_id,
        session_pin,
        receivers,
    )
    .await
}

async fn start_layer_split_pipeline(
    state: &SharedState,
    req: &InferenceRequest,
    job_id: Uuid,
    envelope: aqd_proto::JobEnvelope,
    stages: Vec<aqd_proto::StageAssignment>,
    hidden_dim: u32,
    final_index: u32,
    session_id: Option<String>,
    cache_key: Option<String>,
) -> Result<(), String> {
    let wire_edges = {
        let s = state.read().await;
        wire_edges_for_stages(&s.keys, job_id, &stages, &s, WIRE_AUTH_TTL)
    };

    if final_index > 0 && wire_edges.len() < final_index as usize {
        return Err(format!(
            "cannot wire layer split: need {} hop(s) with worker iroh_endpoint_id (or iroh listen_addr); got {}",
            final_index,
            wire_edges.len()
        ));
    }

    let final_wire = if final_index > 0 {
        let edge = wire_edges.get((final_index - 1) as usize).ok_or_else(|| {
            format!(
                "missing wire edge for stage {} -> {}",
                final_index - 1,
                final_index
            )
        })?;
        final_wire_from_edge(edge, hidden_dim, wire_edges.clone())
    } else {
        StageWireConfig {
            downstream_addr: None,
            upstream_addr: None,
            hidden_dim,
            prefill_chunk_tokens: 64,
            is_final_stage: true,
            upstream_worker_id: None,
            downstream_worker_id: None,
            wire_auth: None,
            wire_edges: wire_edges.clone(),
            downstream_cached_prefix: 0,
        }
    };

    let final_task = {
        let s = state.read().await;
        sign_task(
            &s,
            envelope.clone(),
            req,
            final_index,
            Some(final_wire),
            session_id.clone(),
            cache_key.clone(),
        )
    };
    scheduler::publish_task(state, &final_task)
        .await
        .map_err(|e| e.to_string())?;

    let mut downstream_ready =
        scheduler::wait_for_stage_ready(job_id, final_index, Duration::from_secs(60))
            .await
            .ok_or_else(|| "downstream stage not ready".to_string())?;

    for stage_index in (0..final_index).rev() {
        let edge = wire_edges.get(stage_index as usize).ok_or_else(|| {
            format!(
                "missing wire edge for stage {stage_index} -> {}",
                stage_index + 1
            )
        })?;
        let wire = downstream_wire_from_edge(
            edge,
            &downstream_ready.listen_addr,
            hidden_dim,
            downstream_ready.cached_prefix_tokens,
        );
        let task = {
            let s = state.read().await;
            sign_task(
                &s,
                envelope.clone(),
                req,
                stage_index,
                Some(wire),
                session_id.clone(),
                cache_key.clone(),
            )
        };
        scheduler::publish_task(state, &task)
            .await
            .map_err(|e| e.to_string())?;

        if stage_index > 0 {
            downstream_ready =
                scheduler::wait_for_stage_ready(job_id, stage_index, Duration::from_secs(60))
                    .await
                    .ok_or_else(|| format!("stage {stage_index} not ready"))?;
        }
    }
    Ok(())
}

async fn run_moe(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    stages: Vec<aqd_proto::StageAssignment>,
    max_tokens: u32,
    caller_ref: &str,
    hub: &serde_json::Value,
    session_id: Option<String>,
    cache_key: Option<String>,
) -> Result<Response, AppError> {
    let gate_slots = {
        let s = state.read().await;
        crate::admission::gate_slots_for_stages(&stages, &s.workers)
    };
    let (job_id, envelope) = {
        let s = state.read().await;
        let prompt_hash = hash_prompt(&req.messages);
        let envelope = build_envelope(
            &s.keys,
            s.network_id,
            model,
            prompt_hash.clone(),
            max_tokens,
            stages.clone(),
            PlanKind::MoeSplit,
            envelope_accept_ttl(),
        );
        persist_job(
            &s,
            &envelope,
            &prompt_hash,
            &stages,
            caller_ref,
            hub,
            estimate_prompt_tokens(&req.messages),
        )
        .map_err(|e| AppError::internal(e.to_string()))?;
        (envelope.job_id, envelope)
    };

    let prompt_tokens = estimate_prompt_tokens(&req.messages);
    let streaming = req.stream.unwrap_or(false);
    scheduler::register_active_job(
        state,
        job_id,
        model.to_string(),
        stages.clone(),
        caller_ref.to_string(),
        hub.clone(),
        prompt_tokens,
        streaming,
    )
    .await;
    scheduler::mark_job_running(state, job_id).await;
    let receivers = prepare_job_receivers(job_id, streaming).await;

    let session_pin = session_id
        .as_ref()
        .map(|_| build_session_pin(model, &stages));

    let publish_moe = {
        let state = state.clone();
        let req = req.clone();
        let session_id = session_id.clone();
        let cache_key = cache_key.clone();
        let stages = stages.clone();
        move || {
            let state = state.clone();
            let req = req.clone();
            let envelope = envelope.clone();
            let session_id = session_id.clone();
            let cache_key = cache_key.clone();
            let stages = stages.clone();
            async move {
                for (stage_index, _assignment) in stages.iter().enumerate() {
                    let task = {
                        let s = state.read().await;
                        sign_task(
                            &s,
                            envelope.clone(),
                            &req,
                            stage_index as u32,
                            Some(StageWireConfig {
                                downstream_addr: None,
                                upstream_addr: None,
                                hidden_dim: 0,
                                prefill_chunk_tokens: 64,
                                is_final_stage: stage_index + 1 == stages.len(),
                                upstream_worker_id: None,
                                downstream_worker_id: None,
                                wire_auth: None,
                                wire_edges: wire_edges_for_stages(
                                    &s.keys,
                                    job_id,
                                    &stages,
                                    &s,
                                    WIRE_AUTH_TTL,
                                ),
                                downstream_cached_prefix: 0,
                            }),
                            session_id.clone(),
                            cache_key.clone(),
                        )
                    };
                    scheduler::publish_task(&state, &task).await?;
                }
                Ok::<(), anyhow::Error>(())
            }
        }
    };

    if streaming {
        spawn_stream_accounting(
            state.clone(),
            req.clone(),
            model.to_string(),
            job_id,
            caller_ref.to_string(),
            session_id.clone(),
            session_pin,
            receivers.done_rx,
        );
        let stream_rx = receivers
            .stream_rx
            .expect("streaming receivers must include stream_rx");
        let state_bg = state.clone();
        let publish_moe = publish_moe();
        tokio::spawn(async move {
            if let Err(err) = crate::admission::acquire(job_id, &gate_slots).await {
                scheduler::abort_job(&state_bg, job_id, err.to_string()).await;
                return;
            }
            job_activity::mark_job_admitted(job_id).await;
            if let Err(err) = publish_moe.await {
                scheduler::abort_job(&state_bg, job_id, err.to_string()).await;
            }
        });
        return build_sse_response(state, req, model, job_id, stream_rx).await;
    }

    if let Err(err) = crate::admission::acquire(job_id, &gate_slots).await {
        return Err(abort_registered_job(state, job_id, err, false).await);
    }
    job_activity::mark_job_admitted(job_id).await;
    if let Err(err) = publish_moe().await {
        return Err(abort_registered_job(state, job_id, err, true).await);
    }

    finish_job_with_receivers(
        state,
        req,
        model,
        job_id,
        caller_ref,
        session_id,
        session_pin,
        receivers,
    )
    .await
}

struct JobReceivers {
    done_rx: oneshot::Receiver<JobWaiterResult>,
    stream_rx: Option<mpsc::UnboundedReceiver<StreamEvent>>,
}

async fn prepare_job_receivers(job_id: Uuid, streaming: bool) -> JobReceivers {
    let (done_tx, done_rx) = oneshot::channel::<JobWaiterResult>();
    let stream_rx = if streaming {
        let (stream_tx, stream_rx) = mpsc::unbounded_channel::<StreamEvent>();
        scheduler::register_stream_waiter(job_id, stream_tx).await;
        Some(stream_rx)
    } else {
        None
    };
    scheduler::register_job_waiter(job_id, done_tx).await;
    JobReceivers { done_rx, stream_rx }
}

async fn execute_job(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    job_id: Uuid,
    task: WorkerTask,
    stages: Vec<aqd_proto::StageAssignment>,
    caller_ref: &str,
    hub: &serde_json::Value,
    session_id: Option<String>,
    session_pin: Option<SessionPin>,
) -> Result<Response, AppError> {
    let prompt_tokens = estimate_prompt_tokens(&req.messages);
    let gate_slots = {
        let s = state.read().await;
        crate::admission::gate_slots_for_stages(&stages, &s.workers)
    };
    let streaming = req.stream.unwrap_or(false);
    scheduler::register_active_job(
        state,
        job_id,
        model.to_string(),
        stages,
        caller_ref.to_string(),
        hub.clone(),
        prompt_tokens,
        streaming,
    )
    .await;
    scheduler::mark_job_running(state, job_id).await;

    let receivers = prepare_job_receivers(job_id, streaming).await;

    if streaming {
        spawn_stream_accounting(
            state.clone(),
            req.clone(),
            model.to_string(),
            job_id,
            caller_ref.to_string(),
            session_id.clone(),
            session_pin,
            receivers.done_rx,
        );
        let stream_rx = receivers
            .stream_rx
            .expect("streaming receivers must include stream_rx");
        let state_bg = state.clone();
        tokio::spawn(async move {
            if let Err(err) = crate::admission::acquire(job_id, &gate_slots).await {
                scheduler::abort_job(&state_bg, job_id, err.to_string()).await;
                return;
            }
            job_activity::mark_job_admitted(job_id).await;
            if let Err(err) = scheduler::publish_task(&state_bg, &task).await {
                scheduler::abort_job(&state_bg, job_id, err.to_string()).await;
            }
        });
        return build_sse_response(state, req, model, job_id, stream_rx).await;
    }

    if let Err(err) = crate::admission::acquire(job_id, &gate_slots).await {
        return Err(abort_registered_job(state, job_id, err, false).await);
    }
    job_activity::mark_job_admitted(job_id).await;
    if let Err(err) = scheduler::publish_task(state, &task).await {
        return Err(abort_registered_job(state, job_id, err, true).await);
    }

    finish_job_with_receivers(
        state,
        req,
        model,
        job_id,
        caller_ref,
        session_id,
        session_pin,
        receivers,
    )
    .await
}

async fn finish_job_with_receivers(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    job_id: Uuid,
    caller_ref: &str,
    session_id: Option<String>,
    session_pin: Option<SessionPin>,
    receivers: JobReceivers,
) -> Result<Response, AppError> {
    if let Some(stream_rx) = receivers.stream_rx {
        spawn_stream_accounting(
            state.clone(),
            req.clone(),
            model.to_string(),
            job_id,
            caller_ref.to_string(),
            session_id.clone(),
            session_pin,
            receivers.done_rx,
        );
        return build_sse_response(state, req, model, job_id, stream_rx).await;
    }

    let completion = await_job_completion(state, job_id, model, req, receivers.done_rx).await?;
    if let (Some(sid), Some(pin)) = (session_id.as_ref(), session_pin) {
        pin_session(state, caller_ref, sid, pin).await;
    }
    respond_openai_json(req, model, job_id, completion).await
}

fn spawn_stream_accounting(
    state: SharedState,
    req: InferenceRequest,
    model: String,
    job_id: Uuid,
    caller_ref: String,
    session_id: Option<String>,
    session_pin: Option<SessionPin>,
    done_rx: oneshot::Receiver<JobWaiterResult>,
) {
    let prompt_tokens = estimate_prompt_tokens(&req.messages);
    tokio::spawn(async move {
        match done_rx.await {
            Ok(Ok(completion)) => {
                scheduler::mark_job_completed(
                    &state,
                    job_id,
                    &model,
                    prompt_tokens,
                    completion.completion_tokens(),
                    &completion.content_text(),
                )
                .await;
                if let (Some(sid), Some(pin)) = (session_id.as_ref(), session_pin) {
                    pin_session(&state, &caller_ref, sid, pin).await;
                }
            }
            Ok(Err(failure)) => {
                if failure.error != CLIENT_CANCEL_REASON
                    && state.read().await.active_jobs.contains_key(&job_id)
                {
                    scheduler::mark_job_failed_with_tokens(
                        &state,
                        job_id,
                        &model,
                        prompt_tokens,
                        failure.partial.completion_tokens(),
                        &failure.error,
                    )
                    .await;
                }
            }
            Err(_) => {
                if state.read().await.active_jobs.contains_key(&job_id) {
                    scheduler::mark_job_failed(
                        &state,
                        job_id,
                        &model,
                        prompt_tokens,
                        "result channel closed",
                    )
                    .await;
                }
            }
        }
        let _ = req;
    });
}

struct CancelOnClientDrop<S> {
    inner: S,
    state: SharedState,
    job_id: Uuid,
    finished: bool,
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
            return;
        }
        let state = self.state.clone();
        let job_id = self.job_id;
        tokio::spawn(async move {
            scheduler::abort_job(&state, job_id, CLIENT_CANCEL_REASON).await;
        });
    }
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

async fn build_sse_response(
    state: &SharedState,
    req: &InferenceRequest,
    model: &str,
    job_id: Uuid,
    stream_rx: mpsc::UnboundedReceiver<StreamEvent>,
) -> Result<Response, AppError> {
    let created = chrono::Utc::now().timestamp();
    let model = model.to_string();
    let stream_model = model.clone();
    let prompt_tokens = estimate_prompt_tokens(&req.messages);
    let mapped = UnboundedReceiverStream::new(stream_rx).map(move |event| {
        let chunk = match event {
            StreamEvent::Keepalive => {
                // Real `data:` bytes (not SSE comments) — some proxies ignore comments for idle.
                // Empty delta is ignored by OpenAI-compatible clients / stream-chat.
                json!({
                    "id": format!("chatcmpl-{job_id}"),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": stream_model,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": null }]
                })
            }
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
                ttft_ms,
                tpot_ms,
                tps,
                prompt_tokens: worker_prompt,
            } => {
                json!({
                    "id": format!("chatcmpl-{job_id}"),
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": stream_model,
                    "choices": [{ "index": 0, "delta": {}, "finish_reason": finish_reason }],
                    "usage": openai_usage(
                        worker_prompt.unwrap_or(prompt_tokens),
                        completion_tokens,
                        ttft_ms,
                        tpot_ms,
                        tps,
                    )
                })
            }
            StreamEvent::Failed {
                error,
                completion_tokens,
                ttft_ms,
                tpot_ms,
                tps,
                prompt_tokens: worker_prompt,
            } => json!({
                "id": format!("chatcmpl-{job_id}"),
                "object": "chat.completion.chunk",
                "created": created,
                "model": stream_model,
                "choices": [{ "index": 0, "delta": {}, "finish_reason": "error" }],
                "error": { "message": error, "type": "inference_error" },
                "usage": openai_usage(
                    worker_prompt.unwrap_or(prompt_tokens),
                    completion_tokens,
                    ttft_ms,
                    tpot_ms,
                    tps,
                )
            }),
        };
        Ok::<Event, std::convert::Infallible>(Event::default().json_data(chunk).unwrap())
    });

    let stream = CancelOnClientDrop {
        inner: mapped,
        state: state.clone(),
        job_id,
        finished: false,
    };

    let sse = Sse::new(stream);
    let mut res = sse.into_response();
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

async fn pin_session(state: &SharedState, caller_ref: &str, session_id: &str, pin: SessionPin) {
    let hooks = state.read().await.hooks.clone();
    hooks.set_session_pin(caller_ref, session_id, pin).await;
}

fn build_session_pin(model: &str, stages: &[aqd_proto::StageAssignment]) -> SessionPin {
    let worker_ids: Vec<Uuid> = stages.iter().map(|stage| stage.worker_id).collect();
    if worker_ids.len() > 1 {
        SessionPin::layer_split(model, &worker_ids)
    } else {
        SessionPin::single_node(model, worker_ids[0])
    }
}

fn persist_job(
    state: &GatewayState,
    envelope: &aqd_proto::JobEnvelope,
    prompt_hash: &str,
    stages: &[aqd_proto::StageAssignment],
    caller_ref: &str,
    hub: &serde_json::Value,
    prompt_tokens: u32,
) -> Result<(), String> {
    state.hooks.job_created(&JobStart {
        job_id: envelope.job_id,
        network_id: envelope.network_id,
        model_id: envelope.model_id.clone(),
        plan_kind: envelope.plan_kind,
        prompt_hash: prompt_hash.to_string(),
        max_tokens: envelope.max_tokens,
        stages: stages.to_vec(),
        caller_ref: caller_ref.to_string(),
        hub: hub.clone(),
        prompt_tokens,
    })
}

async fn abort_registered_job(
    state: &SharedState,
    job_id: Uuid,
    err: impl std::fmt::Display,
    internal: bool,
) -> AppError {
    let msg = err.to_string();
    scheduler::abort_job(state, job_id, msg.clone()).await;
    if internal {
        AppError::internal(msg)
    } else {
        AppError::service_unavailable(msg)
    }
}

async fn await_job_completion(
    state: &SharedState,
    job_id: Uuid,
    model: &str,
    req: &InferenceRequest,
    done_rx: oneshot::Receiver<JobWaiterResult>,
) -> Result<JobCompletion, AppError> {
    let prompt_tokens = estimate_prompt_tokens(&req.messages);

    match done_rx.await {
        Ok(Ok(completion)) => {
            let completion_tokens = completion.completion_tokens();
            scheduler::mark_job_completed(
                state,
                job_id,
                model,
                prompt_tokens,
                completion_tokens,
                &completion.content_text(),
            )
            .await;
            Ok(completion)
        }
        Ok(Err(failure)) => {
            if failure.error != CLIENT_CANCEL_REASON
                && state.read().await.active_jobs.contains_key(&job_id)
            {
                scheduler::mark_job_failed_with_tokens(
                    state,
                    job_id,
                    model,
                    prompt_tokens,
                    failure.partial.completion_tokens(),
                    &failure.error,
                )
                .await;
            }
            Err(AppError::service_unavailable(failure.error))
        }
        Err(_) => {
            scheduler::discard_job_waiter(job_id).await;
            if state.read().await.active_jobs.contains_key(&job_id) {
                scheduler::mark_job_failed(
                    state,
                    job_id,
                    model,
                    prompt_tokens,
                    "result channel closed",
                )
                .await;
            }
            Err(AppError::internal("result channel closed"))
        }
    }
}

async fn respond_openai_json(
    req: &InferenceRequest,
    model: &str,
    job_id: Uuid,
    completion: JobCompletion,
) -> Result<Response, AppError> {
    let message = completion.openai_message();
    let finish_reason = completion.finish_reason();
    let created = chrono::Utc::now().timestamp();
    let completion_tokens = completion.completion_tokens() as usize;
    let prompt_tokens = completion
        .prompt_tokens
        .unwrap_or_else(|| estimate_prompt_tokens(&req.messages)) as usize;

    let usage = openai_usage(
        prompt_tokens as u32,
        completion_tokens as u32,
        None,
        None,
        None,
    );
    let mut res = Json(json!({
        "id": format!("chatcmpl-{job_id}"),
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": finish_reason
        }],
        "usage": usage
    }))
    .into_response();
    if let Ok(v) = HeaderValue::from_str(&job_id.to_string()) {
        res.headers_mut().insert(HEADER_JOB_ID, v);
    }
    Ok(res)
}

/// An HTTP error with an OpenAI-style JSON body.
#[derive(Debug)]
pub struct AppError {
    status: StatusCode,
    message: String,
}

impl AppError {
    pub fn bad_request(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: msg.into(),
        }
    }
    pub fn service_unavailable(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::SERVICE_UNAVAILABLE,
            message: msg.into(),
        }
    }
    pub fn internal(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: msg.into(),
        }
    }
    pub fn not_found(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: msg.into(),
        }
    }
    pub fn unauthorized(msg: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: msg.into(),
        }
    }
}

impl IntoResponse for AppError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({ "error": { "message": self.message } })),
        )
            .into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_model_package::SourceWeights;
    use aqd_proto::StageAssignment;

    fn package(source_sha: &str) -> ModelPackageManifest {
        let mut m = ModelPackageManifest::from_json_str(include_str!(
            "../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json"
        ))
        .unwrap();
        m.model_id = "m".into();
        m.source_weights = Some(SourceWeights {
            path: "m.gguf".into(),
            bytes: 1,
            sha256: source_sha.into(),
        });
        m
    }

    fn two_stage(a: Uuid, b: Uuid) -> InferencePlan {
        let stage = |worker_id, layer_start, layer_end| StageAssignment {
            worker_id,
            layer_start,
            layer_end,
            expert_start: None,
            expert_end: None,
        };
        InferencePlan::LayerSplit {
            stages: vec![stage(a, 0, 11), stage(b, 12, 23)],
            plan_kind: PlanKind::LayerSplit,
        }
    }

    #[test]
    fn splits_only_pair_workers_with_the_same_weights() {
        let (a, b, c) = (Uuid::new_v4(), Uuid::new_v4(), Uuid::new_v4());
        let mut announced = catalog::Announced::new();
        announced
            .entry(a)
            .or_default()
            .insert("m".into(), package("q4"));
        announced
            .entry(b)
            .or_default()
            .insert("m".into(), package("q4"));
        announced
            .entry(c)
            .or_default()
            .insert("m".into(), package("q8"));
        let models = catalog::Models {
            curated: None,
            announced: &announced,
        };
        let q4 = package("q4");

        assert!(split_shares_weights(&models, "m", &two_stage(a, b), &q4));
        assert!(
            !split_shares_weights(&models, "m", &two_stage(a, c), &q4),
            "a q4 stage and a q8 stage must not form one pipeline"
        );
        assert!(
            !split_shares_weights(&models, "m", &two_stage(a, b), &package("q8")),
            "stages must match the manifest the plan was made from"
        );
        let unannounced = Uuid::new_v4();
        assert!(!split_shares_weights(
            &models,
            "m",
            &two_stage(a, unannounced),
            &q4
        ));
        assert!(split_shares_weights(
            &models,
            "m",
            &InferencePlan::SingleNode { worker_id: c },
            &q4
        ));
    }
}
