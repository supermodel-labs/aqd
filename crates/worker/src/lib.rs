//! Worker agent: joins a network, sends heartbeats, executes signed tasks.

pub mod health;
mod hot_enroll;
mod inflight;
mod integrity;
mod local_http;

pub use inflight::SHUTDOWN_DRAIN_TIMEOUT;

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use aqd_control_wire::{ControlPlane, OnDialFailure};
use aqd_crypto::{task_assigned_to_worker, verify_envelope_with_key, WorkerKeys};
use aqd_hardware::{ensure_within_budget, log_memory_budget, MemoryBudget};
use aqd_model_package::{
    attestation_hash, expected_weight_sha256, max_n_ctx_for_budget_with_dtype, read_file_chunk,
    resolve_shard_path, resolve_speculative_draft_path, sha256_file, sibling_manifest_path,
    synthesize_minimal, KvCacheDtype, ModelPackageManifest, MtpConfig, SpeculativeDraftConfig,
    DEFAULT_KV_CACHE_DTYPE, MANIFEST_FILENAME, MIN_N_CTX,
};
use aqd_proto::{
    ActivationFrame, ChatMessage, ControlHello, ControlMessage, EnrollmentRequest,
    EnrollmentResponse, JobFailed, ModelInventoryEntry, PlanKind, PrefillProgress,
    ReasoningOptions, StageComplete, StageReady, StreamDelta, TokenChunk, WeightChallenge,
    WeightChallengeResponse, WorkerHeartbeat, WorkerTask,
};
use aqd_runtime_llama::{
    build_decode_channel_frame, build_decode_rows_frame,
    build_prefill_keepalive_frame,
    clamp_max_tokens, export_upstream_prefill_streaming, export_upstream_session_state,
    gguf_has_output_norm, handoff_to_frame, probe_gguf, ParsedGeneration, PhysicalDownstreamJob,
    PrefillHandoff, RuntimeConfig, SessionCache, StageRuntime, UpstreamJobHandle,
};
use aqd_runtime_mlx::{is_mlx_package, resolve_mlx_weight_file, MlxRuntime, MlxRuntimeConfig};
use aqd_stage_wire::{
    rewrite_loopback_endpoint_token, send_activation, ActivationEndpoint, ActivationSession,
    IrohBind,
};
use base64::Engine;
use ed25519_dalek::Verifier;
use ed25519_dalek::VerifyingKey;
use tokio::sync::{mpsc, Mutex, OnceCell, RwLock};
use tracing::{debug, info, warn};
use uuid::Uuid;

/// Error returned when refreshing a short-lived enroll token before re-enrollment.
#[derive(Debug)]
pub enum EnrollTokenRefreshError {
    /// Non-retryable error (e.g. 401 signed out / 404 environment deleted). Stop refreshing.
    Fatal(String),
    /// Retryable error (network/5xx). Keep current token and let `ReenrollBudget` back off.
    Transient(anyhow::Error),
}

/// Optional source of fresh enroll tokens for long-running workers (e.g. `aqd join` after `aqd login`).
pub trait EnrollTokenSource: Send + Sync {
    fn fresh(
        &self,
    ) -> Pin<Box<dyn Future<Output = std::result::Result<String, EnrollTokenRefreshError>> + Send + '_>>;
}

pub struct WorkerConfig {
    pub gateway_url: String,
    pub enroll_token: String,
    /// Optional token refresher called before re-enrollment attempts.
    pub enroll_token_source: Option<Arc<dyn EnrollTokenSource>>,
    pub model_path: Option<String>,
    pub model_id: Option<String>,
    pub identity_file: Option<String>,
    /// Context window size. When omitted, auto-selected from memory budget at join.
    pub n_ctx: Option<u32>,
    pub n_gpu_layers: u32,
    pub n_threads: Option<i32>,
    pub stage_index: Option<u32>,
    /// Cap memory budget for load planning and heartbeats (decimal GB). Default: auto-detect.
    pub max_vram_gb: Option<f64>,
    /// Loopback `GET /health` listen address; `None` disables the health server.
    pub health_listen: Option<String>,
    /// Load speculative draft from manifest when present (default: true).
    pub with_draft: bool,
    /// KV cache element dtype for K and V (default: Q8_0 / KV8).
    pub kv_cache_dtype: KvCacheDtype,
    /// When `None`, Iroh relays are disabled automatically for loopback `--gateway-url`.
    pub iroh_relays: Option<bool>,
    /// Bind OpenAI-compatible `/v1` on this loopback address (in-process).
    pub local_listen: Option<String>,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            gateway_url: String::new(),
            enroll_token: String::new(),
            enroll_token_source: None,
            model_path: None,
            model_id: None,
            identity_file: None,
            n_ctx: None,
            n_gpu_layers: default_gpu_layers(),
            n_threads: None,
            stage_index: None,
            max_vram_gb: None,
            health_listen: Some(health::DEFAULT_HEALTH_LISTEN.to_string()),
            with_draft: true,
            kv_cache_dtype: DEFAULT_KV_CACHE_DTYPE,
            iroh_relays: None,
            local_listen: None,
        }
    }
}

fn join_wants_network(config: &WorkerConfig) -> bool {
    !config.gateway_url.trim().is_empty() && !config.enroll_token.trim().is_empty()
}

fn validate_join_destinations(config: &WorkerConfig) -> Result<()> {
    let has_gateway = !config.gateway_url.trim().is_empty();
    let has_enroll = !config.enroll_token.trim().is_empty();
    if has_gateway != has_enroll {
        anyhow::bail!("network join requires both --gateway-url and --enroll");
    }
    if !has_gateway && config.local_listen.is_none() {
        anyhow::bail!("join requires --gateway-url/--enroll and/or --local-listen");
    }
    if config.local_listen.is_some() && config.stage_index.is_some() {
        anyhow::bail!(
            "--local-listen cannot be combined with --split (local /v1 needs a full model)"
        );
    }
    Ok(())
}

fn default_gpu_layers() -> u32 {
    #[cfg(target_os = "macos")]
    {
        999
    }
    #[cfg(not(target_os = "macos"))]
    {
        0
    }
}

pub struct WorkerHandle {
    pub network_id: Uuid,
    pub worker_id: Uuid,
    pub model_id: Option<String>,
    pub local_listen: Option<String>,
    pub health: health::WorkerHealthState,
    hot: Option<Arc<HotEnrollState>>,
    health_server: Option<health::HealthServer>,
    inflight: Arc<inflight::InflightTracker>,
    mlx: Option<Arc<MlxRuntime>>,
}

impl WorkerHandle {

    pub async fn shutdown(self) {
        self.inflight.begin_shutdown();
        if let Some(mlx) = &self.mlx {
            mlx.abort();
        }
        if let Some(hot) = self.hot {
            hot.unlisten().await;
            hot.teardown().await;
        }
        if let Some(server) = self.health_server {
            server.shutdown().await;
        }
        if !self.inflight.drain(SHUTDOWN_DRAIN_TIMEOUT).await {
            warn!(
                worker_id = %self.worker_id,
                timeout_secs = SHUTDOWN_DRAIN_TIMEOUT.as_secs(),
                "in-flight inference did not finish; exiting process"
            );
            exit_now(1);
        }
        info!(worker_id = %self.worker_id, "worker stopped");
    }
}

/// End the process without exit-time cleanup (C `_exit`), after flushing stdout and stderr. Use once the worker has
/// stopped or given up: llama.cpp's static Metal device list would otherwise be destroyed while the model's GPU
/// buffers are still registered with it, and its assert aborts the process (exit 134). The OS reclaims memory and
/// GPU resources, as it does on SIGTERM.
pub fn exit_now(code: i32) -> ! {
    use std::io::Write;
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    extern "C" {
        fn _exit(code: std::ffi::c_int) -> !;
    }
    // SAFETY: `_exit` ends the process immediately; nothing runs after it.
    unsafe { _exit(code) }
}

#[derive(Clone)]
struct ModelProbeMeta {
    n_layers: u32,
    hidden_dim: u32,
    n_kv_heads: u32,
    gguf_path: String,
}

pub(crate) struct JobCancels {
    flags: StdMutex<HashMap<Uuid, Arc<AtomicBool>>>,
}

impl JobCancels {
    pub(crate) fn new() -> Self {
        Self {
            flags: StdMutex::new(HashMap::new()),
        }
    }

    pub(crate) fn flag(&self, job_id: Uuid) -> Arc<AtomicBool> {
        self.flags
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .entry(job_id)
            .or_insert_with(|| Arc::new(AtomicBool::new(false)))
            .clone()
    }

    pub(crate) fn cancel(&self, job_id: Uuid) {
        self.flag(job_id).store(true, Ordering::SeqCst);
    }

    fn clear(&self, job_id: Uuid) {
        self.flags
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .remove(&job_id);
    }
}

struct CancelFlagGuard {
    cancels: Arc<JobCancels>,
    job_id: Uuid,
}

impl Drop for CancelFlagGuard {
    fn drop(&mut self) {
        self.cancels.clear(self.job_id);
    }
}

fn job_was_cancelled(flag: &AtomicBool) -> Result<()> {
    if flag.load(Ordering::SeqCst) {
        anyhow::bail!("job cancelled");
    }
    Ok(())
}

fn delta_visible(delta: &aqd_proto::StreamDelta) -> bool {
    delta.content.as_ref().is_some_and(|s| !s.is_empty())
        || delta.reasoning.as_ref().is_some_and(|s| !s.is_empty())
        || delta
            .reasoning_content
            .as_ref()
            .is_some_and(|s| !s.is_empty())
        || delta.tool_calls.is_some()
}

struct WorkerContext {
    network_id: Uuid,
    worker_id: Uuid,
    worker_keys: WorkerKeys,
    control: Arc<ControlPlane>,
    gateway_key: VerifyingKey,
    runtime: Arc<StageRuntime>,
    mlx: Option<Arc<MlxRuntime>>,
    activation: Arc<ActivationEndpoint>,
    peer_addr: Option<String>,
    iroh_endpoint_id: String,
    stage_index: Option<u32>,
    layer_start: u32,
    layer_end: u32,
    n_ctx: u32,
    memory_budget: MemoryBudget,
    model_probe: Option<ModelProbeMeta>,
    weight_sha256: Option<String>,
    pending_activation: Arc<Mutex<HashMap<Uuid, ActivationExpect>>>,
    upstream_jobs: Arc<Mutex<std::collections::HashMap<Uuid, Arc<UpstreamJobHandle>>>>,
    session_cache: Arc<SessionCache>,
    health: health::WorkerHealthState,
    inflight: Arc<inflight::InflightTracker>,
    job_cancels: Arc<JobCancels>,
}

#[derive(Clone)]
struct ActivationExpect {
    wire_auth: String,
}

struct LoadedJoin {
    runtime: Arc<StageRuntime>,
    mlx: Option<Arc<MlxRuntime>>,
    session_cache: Arc<SessionCache>,
    inflight: Arc<inflight::InflightTracker>,
    health: health::WorkerHealthState,
    worker_keys: WorkerKeys,
    loaded_model_id: Option<String>,
    model_probe: Option<ModelProbeMeta>,
    weight_sha256: Option<String>,
    package_manifest: Option<ModelPackageManifest>,
    layer_start: u32,
    layer_end: u32,
    n_ctx: u32,
    memory_budget: MemoryBudget,
    stage_index: Option<u32>,
    kv_cache_dtype: KvCacheDtype,
    iroh_relays: Option<bool>,
}

struct AttachedNetwork {
    control: Arc<ControlPlane>,
    activation: Arc<ActivationEndpoint>,
}

struct HotEnrollState {
    gateway: Mutex<Option<String>>,
    token: Mutex<String>,
    token_source: Option<Arc<dyn EnrollTokenSource>>,
    token_refresh_disabled: Mutex<bool>,
    loaded: LoadedJoin,
    session: Mutex<Option<AttachedNetwork>>,
    apply_lock: Mutex<()>,
    generation: AtomicU64,
    local_http: Mutex<Option<local_http::LocalHttpServer>>,
    local_listen: Mutex<Option<String>>,
    local_state: Option<local_http::LocalHttpState>,
    load_path: PathBuf,
    original_gguf: PathBuf,
    integrity_done: AtomicBool,
}

impl HotEnrollState {
    async fn apply(
        self: &Arc<Self>,
        req: hot_enroll::EnrollApplyRequest,
        detach: bool,
    ) -> Result<(), String> {
        self.apply_inner(req, detach)
            .await
            .map_err(|e| e.to_string())
    }

    async fn apply_inner(
        self: &Arc<Self>,
        req: hot_enroll::EnrollApplyRequest,
        detach: bool,
    ) -> Result<()> {
        let _guard = self.apply_lock.lock().await;
        let token = req.enroll_token.trim().to_string();
        if token.is_empty() {
            anyhow::bail!("enroll_token is required");
        }
        let gateway = {
            let mut current = self.gateway.lock().await;
            hot_enroll::pin_gateway_url(&mut current, req.gateway_url.as_deref())?
        };
        *self.token.lock().await = token;
        if detach {
            self.enroll_then_detach(&gateway).await
        } else if self.session.lock().await.is_some() {
            self.reenroll_attached(&gateway).await
        } else {
            self.attach(&gateway).await
        }
    }

    async fn apply_local(
        self: &Arc<Self>,
        req: hot_enroll::LocalListenApplyRequest,
        detach: bool,
    ) -> Result<Option<String>, String> {
        self.apply_local_inner(req, detach)
            .await
            .map_err(|e| e.to_string())
    }

    async fn apply_local_inner(
        self: &Arc<Self>,
        req: hot_enroll::LocalListenApplyRequest,
        detach: bool,
    ) -> Result<Option<String>> {
        if detach {
            self.unlisten().await;
            return Ok(None);
        }
        if self.loaded.stage_index.is_some() {
            anyhow::bail!(
                "--local-listen cannot be combined with --split (local /v1 needs a full model)"
            );
        }
        let listen = {
            let mut current = self.local_listen.lock().await;
            hot_enroll::pin_listen_addr(&mut current, req.listen.as_deref())?
        };
        if self.local_http.lock().await.is_some() {
            return Ok(Some(listen));
        }
        let state = self
            .local_state
            .clone()
            .context("local-listen requires a loaded model id")?;
        if !self.integrity_done.load(Ordering::Relaxed) {
            integrity::verify_local_integrity(
                &self.load_path,
                &self.original_gguf,
                self.loaded.stage_index,
            )?;
            self.integrity_done.store(true, Ordering::Relaxed);
        }
        let server = local_http::LocalHttpServer::bind(&listen, state).await?;
        let bound = server.listen().to_string();
        *self.local_listen.lock().await = Some(bound.clone());
        *self.local_http.lock().await = Some(server);
        self.loaded
            .health
            .set_local_listen(Some(bound.clone()))
            .await;
        info!(%bound, "applied local-listen");
        Ok(Some(bound))
    }

    async fn unlisten(&self) {
        if let Some(server) = self.local_http.lock().await.take() {
            server.shutdown().await;
            self.loaded.health.set_local_listen(None).await;
            info!("detached local-listen");
        }
    }

    async fn resolve_token_for_reenroll(&self) -> String {
        if let Some(source) = &self.token_source {
            let disabled = *self.token_refresh_disabled.lock().await;
            if !disabled {
                match source.fresh().await {
                    Ok(fresh) if !fresh.trim().is_empty() => {
                        let mut guard = self.token.lock().await;
                        *guard = fresh.clone();
                        return fresh;
                    }
                    Ok(_) => {
                        warn!("enroll token refresh returned empty token; keeping existing token");
                    }
                    Err(EnrollTokenRefreshError::Fatal(reason)) => {
                        warn!(%reason, "stopping enroll token refresh");
                        *self.token_refresh_disabled.lock().await = true;
                    }
                    Err(EnrollTokenRefreshError::Transient(err)) => {
                        warn!(%err, "enroll token refresh failed; keeping existing token");
                    }
                }
            }
        }
        self.token.lock().await.clone()
    }

    async fn enroll_with_current(
        &self,
        gateway: &str,
        iroh_endpoint_id: &str,
    ) -> Result<EnrollmentResponse> {
        let token = self.token.lock().await.clone();
        enroll_with_gateway(
            gateway,
            &token,
            &self.loaded.worker_keys,
            iroh_endpoint_id,
            self.loaded.stage_index,
            self.loaded.kv_cache_dtype,
        )
        .await
    }

    async fn reenroll_attached(self: &Arc<Self>, gateway: &str) -> Result<()> {
        let (iroh_endpoint_id, control) = {
            let session = self.session.lock().await;
            let attached = session.as_ref().context("network session missing")?;
            (
                attached.activation.endpoint_id().to_string(),
                attached.control.clone(),
            )
        };
        let enroll = self.enroll_with_current(gateway, &iroh_endpoint_id).await?;
        let _ = parse_gateway_verifying_key(&enroll)?;
        self.loaded
            .health
            .set_identity(
                enroll.worker_id,
                enroll.network_id,
                self.loaded.loaded_model_id.clone(),
            )
            .await;
        self.loaded.health.set_enrolled(true).await;
        control.rebind(enroll.control_addr.trim()).await;
        info!(
            worker_id = %enroll.worker_id,
            control_addr = %enroll.control_addr,
            "applied new enroll token"
        );
        Ok(())
    }

    async fn enroll_then_detach(self: &Arc<Self>, gateway: &str) -> Result<()> {
        if let Some(attached) = self.session.lock().await.as_ref() {
            let iroh = attached.activation.endpoint_id().to_string();
            if let Err(err) = self.enroll_with_current(gateway, &iroh).await {
                warn!(%err, "empty-pool enroll before detach failed; tearing down anyway");
            }
        }
        self.teardown().await;
        // Unpin so a later Team/Global enroll can target a different gateway
        // without restarting the worker (e.g. leave Local Team, keep Local).
        *self.gateway.lock().await = None;
        let worker_id = self.loaded.worker_keys.worker_id();
        self.loaded
            .health
            .set_identity(worker_id, Uuid::nil(), self.loaded.loaded_model_id.clone())
            .await;
        self.loaded.health.set_enrolled(true).await;
        self.loaded.health.set_control_connected(false).await;
        info!(%worker_id, "detached from network");
        Ok(())
    }

    async fn teardown(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
        if let Some(attached) = self.session.lock().await.take() {
            attached.control.shutdown().await;
            attached.activation.close().await;
        }
    }

    async fn attach(self: &Arc<Self>, gateway: &str) -> Result<()> {
        if self.session.lock().await.is_some() {
            return self.reenroll_attached(gateway).await;
        }
        let iroh_bind = resolve_worker_iroh_bind(gateway, self.loaded.iroh_relays);
        if !iroh_bind.use_relays() {
            info!(%gateway, ?iroh_bind, "iroh relays disabled (loopback/LAN/offline gateway)");
        }

        let activation = ActivationEndpoint::bind_mode(iroh_bind).await?;
        let peer_addr = activation.advertise_token()?;
        let iroh_endpoint_id = activation.endpoint_id().to_string();
        let enroll = self.enroll_with_current(gateway, &iroh_endpoint_id).await?;
        let worker_id = enroll.worker_id;
        let control_addr = rewrite_control_addr_for_gateway(enroll.control_addr.trim(), gateway);
        let gateway_key = parse_gateway_verifying_key(&enroll)?;

        let pending_activation = Arc::new(Mutex::new(HashMap::new()));
        let upstream_jobs = Arc::new(Mutex::new(std::collections::HashMap::new()));
        spawn_activation_acceptor(
            activation.clone(),
            pending_activation.clone(),
            upstream_jobs.clone(),
            gateway_key,
            self.loaded.inflight.clone(),
        );

        let ctx_slot: Arc<OnceCell<Arc<RwLock<WorkerContext>>>> = Arc::new(OnceCell::new());
        let ctx_for_tasks = ctx_slot.clone();
        let inflight_for_control = self.loaded.inflight.clone();
        let job_cancels = Arc::new(JobCancels::new());
        let job_cancels_for_control = job_cancels.clone();
        let mlx_for_cancel = self.loaded.mlx.clone();
        let reenroll_budget = Arc::new(Mutex::new(ReenrollBudget::default()));
        let hot = self.clone();
        let stage_index = self.loaded.stage_index;
        let cache_type = self.loaded.kv_cache_dtype;

        let on_dial_failure: OnDialFailure = {
            let hot = hot.clone();
            let ctx_slot = ctx_slot.clone();
            let reenroll_budget = reenroll_budget.clone();
            let gateway = gateway.to_string();
            let iroh_endpoint_id = iroh_endpoint_id.clone();
            Arc::new(move || {
                let hot = hot.clone();
                let ctx_slot = ctx_slot.clone();
                let reenroll_budget = reenroll_budget.clone();
                let gateway = gateway.clone();
                let iroh_endpoint_id = iroh_endpoint_id.clone();
                Box::pin(async move {
                    info!("control dial failed; re-enrolling to refresh control_addr");
                    let health = match ctx_slot.get() {
                        Some(ctx) => Some(ctx.read().await.health.clone()),
                        None => None,
                    };
                    let token = hot.resolve_token_for_reenroll().await;
                    let Some(enroll) = attempt_reenroll(
                        &reenroll_budget,
                        health.as_ref(),
                        &gateway,
                        &token,
                        &hot.loaded.worker_keys,
                        &iroh_endpoint_id,
                        stage_index,
                        cache_type,
                    )
                    .await?
                    else {
                        anyhow::bail!("re-enroll deferred");
                    };
                    let gateway_key = parse_gateway_verifying_key(&enroll)?;
                    if let Some(ctx) = ctx_slot.get() {
                        let mut c = ctx.write().await;
                        c.gateway_key = gateway_key;
                        c.network_id = enroll.network_id;
                    }
                    Ok(rewrite_control_addr_for_gateway(
                        enroll.control_addr.trim(),
                        &gateway,
                    ))
                })
            })
        };

        // The model id this worker advertises in heartbeats.
        let advertised_model = self
            .loaded
            .mlx
            .as_ref()
            .map(|m| m.model_id().to_string())
            .or_else(|| self.loaded.runtime.model_id().map(str::to_string));
        let introduction = match advertised_model.as_deref() {
            Some(model_id) => vec![manifest_announcement(
                &self.loaded.worker_keys,
                worker_id,
                enroll.network_id,
                model_id,
                self.loaded.package_manifest.as_ref(),
            )?],
            None => Vec::new(),
        };
        let control = ControlPlane::start_with_hooks(
            control_addr.clone(),
            ControlHello {
                worker_id,
                network_id: enroll.network_id,
                worker_public_key: self.loaded.worker_keys.public_key_b64(),
                iroh_endpoint_id: iroh_endpoint_id.clone(),
            },
            introduction,
            {
                let hot = hot.clone();
                let gateway = gateway.to_string();
                let iroh_endpoint_id = iroh_endpoint_id.clone();
                let mlx_for_cancel = mlx_for_cancel.clone();
                move |msg| {
                    if let ControlMessage::CancelJob { job_id } = msg {
                        job_cancels_for_control.cancel(job_id);
                        if let Some(mlx) = &mlx_for_cancel {
                            if let Err(err) = mlx.cancel_job(job_id) {
                                warn!(%err, %job_id, "mlx cancel failed");
                            }
                        }
                    } else if let ControlMessage::Task { task } = msg {
                        let ctx_for_tasks = ctx_for_tasks.clone();
                        let inflight_for_task = inflight_for_control.clone();
                        inflight_for_task.spawn(async move {
                            let Some(ctx) = ctx_for_tasks.get().cloned() else {
                                return;
                            };
                            if !task_matches_worker(&ctx, &task).await {
                                let c = ctx.read().await;
                                warn!(
                                    job_id = %task.envelope.job_id,
                                    task_stage = task.stage_index,
                                    worker_stage = ?c.stage_index,
                                    plan = ?task.envelope.plan_kind,
                                    "dropping task (stage_index or plan_kind does not match this worker)"
                                );
                                return;
                            }
                            if let Err(err) = handle_task(ctx.clone(), task.clone()).await {
                                let (control, worker_id) = {
                                    let c = ctx.read().await;
                                    (c.control.clone(), c.worker_id)
                                };
                                report_job_failed(
                                    &control,
                                    task.envelope.job_id,
                                    task.stage_index,
                                    worker_id,
                                    &err,
                                    0,
                                )
                                .await;
                            }
                        });
                    } else if let ControlMessage::WeightChallenge { challenge } = msg {
                        let ctx_for_tasks = ctx_for_tasks.clone();
                        let inflight_for_task = inflight_for_control.clone();
                        inflight_for_task.spawn(async move {
                            let Some(ctx) = ctx_for_tasks.get().cloned() else {
                                return;
                            };
                            if let Err(err) = handle_weight_challenge(ctx, challenge).await {
                                warn!(%err, "weight challenge failed");
                            }
                        });
                    } else if let ControlMessage::ReenrollRequired { reenroll } = msg {
                        let ctx_for_tasks = ctx_for_tasks.clone();
                        let inflight_for_task = inflight_for_control.clone();
                        let reenroll_budget = reenroll_budget.clone();
                        let hot = hot.clone();
                        let gateway = gateway.clone();
                        let iroh_endpoint_id = iroh_endpoint_id.clone();
                        inflight_for_task.spawn(async move {
                            let Some(ctx) = ctx_for_tasks.get().cloned() else {
                                return;
                            };
                            info!(reason = %reenroll.reason, "gateway requested re-enroll");
                            let health = ctx.read().await.health.clone();
                            let token = hot.resolve_token_for_reenroll().await;
                            let Ok(Some(enroll)) = attempt_reenroll(
                                &reenroll_budget,
                                Some(&health),
                                &gateway,
                                &token,
                                &hot.loaded.worker_keys,
                                &iroh_endpoint_id,
                                stage_index,
                                cache_type,
                            )
                            .await
                            else {
                                return;
                            };
                            let gateway_key = match parse_gateway_verifying_key(&enroll) {
                                Ok(key) => key,
                                Err(err) => {
                                    warn!(%err, "re-enroll returned invalid gateway key");
                                    health.set_enrolled(false).await;
                                    return;
                                }
                            };
                            let control = {
                                let mut c = ctx.write().await;
                                c.gateway_key = gateway_key;
                                c.network_id = enroll.network_id;
                                c.control.clone()
                            };
                            let new_addr = rewrite_control_addr_for_gateway(
                                enroll.control_addr.trim(),
                                &gateway,
                            );
                            info!(
                                control_addr = %new_addr,
                                worker_id = %enroll.worker_id,
                                "re-enrolled after gateway request"
                            );
                            control.rebind(new_addr).await;
                        });
                    }
                }
            },
            Some(on_dial_failure),
            iroh_bind,
        );

        health::spawn_control_connected_sync(self.loaded.health.clone(), control.connected_watch());
        self.loaded
            .health
            .set_identity(
                worker_id,
                enroll.network_id,
                self.loaded.loaded_model_id.clone(),
            )
            .await;
        self.loaded.health.set_enrolled(true).await;

        let ctx = Arc::new(RwLock::new(WorkerContext {
            network_id: enroll.network_id,
            worker_id,
            worker_keys: self.loaded.worker_keys.clone(),
            control: control.clone(),
            gateway_key,
            runtime: self.loaded.runtime.clone(),
            mlx: self.loaded.mlx.clone(),
            activation: activation.clone(),
            peer_addr: Some(peer_addr.clone()),
            iroh_endpoint_id,
            stage_index: self.loaded.stage_index,
            layer_start: self.loaded.layer_start,
            layer_end: self.loaded.layer_end,
            n_ctx: self.loaded.n_ctx,
            memory_budget: self.loaded.memory_budget,
            model_probe: self.loaded.model_probe.clone(),
            weight_sha256: self.loaded.weight_sha256.clone(),
            pending_activation,
            upstream_jobs,
            session_cache: self.loaded.session_cache.clone(),
            health: self.loaded.health.clone(),
            inflight: self.loaded.inflight.clone(),
            job_cancels,
        }));
        ctx_slot
            .set(ctx.clone())
            .map_err(|_| anyhow::anyhow!("worker context already initialized"))?;

        let gen = self.generation.fetch_add(1, Ordering::Relaxed) + 1;
        spawn_heartbeat_until(ctx, self.loaded.inflight.clone(), self.clone(), gen);

        *self.session.lock().await = Some(AttachedNetwork {
            control,
            activation,
        });

        info!(
            network_id = %enroll.network_id,
            %worker_id,
            %control_addr,
            peer_addr = %peer_addr,
            stage_index = ?self.loaded.stage_index,
            model = ?self.loaded.loaded_model_id,
            "worker joined network"
        );
        Ok(())
    }
}

fn spawn_heartbeat_until(
    ctx: Arc<RwLock<WorkerContext>>,
    inflight: Arc<inflight::InflightTracker>,
    hot: Arc<HotEnrollState>,
    generation: u64,
) {
    let inflight_loop = inflight.clone();
    let _ = inflight.spawn(async move {
        publish_heartbeat(&ctx).await;
        loop {
            if inflight_loop.is_shutting_down() {
                break;
            }
            if hot.generation.load(Ordering::Relaxed) != generation {
                break;
            }
            tokio::time::sleep(Duration::from_secs(5)).await;
            if inflight_loop.is_shutting_down()
                || hot.generation.load(Ordering::Relaxed) != generation
            {
                break;
            }
            publish_heartbeat(&ctx).await;
        }
    });
}

pub async fn run(config: WorkerConfig) -> Result<WorkerHandle> {
    validate_join_destinations(&config)?;
    let wants_network = join_wants_network(&config);

    let health = health::WorkerHealthState::new();
    let enroll_slot = health::EnrollApplySlot::new();
    let local_slot = health::LocalListenSlot::new();
    let health_server = if let Some(listen) = config.health_listen.as_deref() {
        Some(
            health::HealthServer::bind_with_apply(
                listen,
                health.clone(),
                enroll_slot.clone(),
                local_slot.clone(),
            )
            .await?,
        )
    } else {
        None
    };

    let identity_path = config.identity_file.as_deref().map(Path::new);
    let worker_keys =
        WorkerKeys::load_or_generate(identity_path).context("load worker identity")?;
    let worker_id = worker_keys.worker_id();

    let memory_budget = MemoryBudget::from_max_vram_gb(config.max_vram_gb);
    log_memory_budget(&memory_budget);
    health
        .set_memory_budget(memory_budget.detected_gb(), memory_budget.effective_gb())
        .await;

    let (model_path, layer_start, layer_end, expert_start, expert_end) =
        resolve_model_load(&config)?;

    let original_gguf = config.model_path.as_ref().context("model path required")?;
    let mlx_pkg = is_mlx_package(Path::new(&model_path))
        || sibling_manifest_path(Path::new(&model_path))
            .and_then(|path| ModelPackageManifest::from_file(path).ok())
            .is_some_and(|m| m.is_mlx());
    // The digest is a full-file SHA-256. Run it beside the weight load instead of
    // before it. A 21 GB GGUF is about 7s in CommonCrypto and about 4s to map.
    let hash_path = model_path.clone();
    let hash_original = original_gguf.clone();
    let hash_start = layer_start;
    let hash_end = layer_end;
    let hashing_mlx = mlx_pkg;
    let weight_hash = std::thread::spawn(move || -> Result<String> {
        let started = Instant::now();
        let digest = if hashing_mlx {
            hash_mlx_weights(Path::new(&hash_path))?
        } else {
            verify_and_hash_loaded_weights(
                Path::new(&hash_path),
                hash_start,
                hash_end,
                Path::new(&hash_original),
            )?
        };
        info!(
            secs = started.elapsed().as_secs_f64(),
            "hashed model weights"
        );
        Ok(digest)
    });
    if config.local_listen.is_some() && !mlx_pkg {
        integrity::verify_local_integrity(
            Path::new(&model_path),
            Path::new(original_gguf),
            config.stage_index,
        )?;
    }

    init_tuning_profile(
        Path::new(&model_path),
        config.model_id.as_deref(),
        mlx_pkg,
        (layer_start, layer_end),
    );

    let gguf_path = Path::new(&model_path);
    let (speculative, mtp) = if mlx_pkg {
        if config.with_draft {
            (load_speculative_draft_config(gguf_path), None)
        } else {
            info!("speculative draft disabled (--with-draft=false)");
            (None, None)
        }
    } else if config.with_draft {
        load_decode_accel_config(gguf_path)
    } else {
        info!("speculative draft disabled (--with-draft=false)");
        (None, load_mtp_config(gguf_path))
    };

    let n_ctx = resolve_n_ctx(
        config.n_ctx,
        &memory_budget,
        gguf_path,
        config.model_id.as_deref(),
        layer_start,
        layer_end,
        speculative.as_ref().map(|(path, _)| path.as_path()),
        config.kv_cache_dtype,
    )?;

    let mut required_bytes = estimate_load_bytes(
        gguf_path,
        config.model_id.as_deref(),
        layer_start,
        layer_end,
        n_ctx,
        config.kv_cache_dtype,
    )?;
    if let Some((draft_path, _)) = &speculative {
        let draft_bytes = if draft_path.is_file() {
            std::fs::metadata(draft_path)
                .with_context(|| format!("stat draft {}", draft_path.display()))?
                .len()
        } else {
            0
        };
        required_bytes = required_bytes.saturating_add(((draft_bytes as f64) * 1.12) as u64);
    }
    ensure_within_budget(required_bytes, &memory_budget).map_err(|msg| anyhow::anyhow!(msg))?;

    info!(cache_type = %config.kv_cache_dtype, "KV cache dtype");

    let runtime_cfg = RuntimeConfig {
        model_path: Some(model_path.clone()),
        model_id: config.model_id.clone(),
        n_ctx,
        n_gpu_layers: config.n_gpu_layers,
        n_threads: config.n_threads,
        layer_start,
        layer_end,
        expert_start,
        expert_end,
        draft_model_path: None,
        speculative_n_draft: None,
        draft_n_ctx: None,
        draft_gpu_layers: None,
        kv_cache_dtype: config.kv_cache_dtype,
        mtp_n_max: None,
    };
    let mlx = if mlx_pkg {
        Some(Arc::new(MlxRuntime::load(MlxRuntimeConfig {
            model_path: PathBuf::from(&model_path),
            model_id: config.model_id.clone(),
            layer_start,
            layer_end,
            draft_model_path: speculative.as_ref().map(|(path, _)| path.clone()),
            kv_bits: match config.kv_cache_dtype {
                KvCacheDtype::F16 => None,
                KvCacheDtype::Q8_0 => Some(8),
                KvCacheDtype::Q4_0 => Some(4),
            },
        })?))
    } else {
        None
    };
    let runtime = if mlx.is_some() {
        Arc::new(StageRuntime::without_gguf(&runtime_cfg))
    } else {
        Arc::new(StageRuntime::with_speculative_from_manifest(
            runtime_cfg,
            speculative.as_ref().map(|(_, s)| s),
            mtp.as_ref(),
        )?)
    };
    let weight_sha256 = weight_hash
        .join()
        .map_err(|_| anyhow::anyhow!("weight hash thread panicked"))??;
    if config.local_listen.is_some() && mlx_pkg {
        integrity::verify_mlx_known_digest(Path::new(original_gguf), &weight_sha256)?;
    }

    let loaded_model_id = mlx
        .as_ref()
        .map(|m| m.model_id().to_string())
        .or_else(|| runtime.model_id().map(str::to_string));

    let model_probe = config.model_path.as_ref().and_then(|path| {
        if mlx_pkg {
            build_mlx_probe_meta(path, mlx.as_ref(), layer_start, layer_end)
        } else {
            build_probe_meta(path, config.model_id.as_deref(), layer_start, layer_end)
        }
    });

    let inflight = inflight::InflightTracker::new();
    let session_cache = Arc::new(SessionCache::new());
    let job_cancels = Arc::new(JobCancels::new());
    let loaded_model_id = loaded_model_id.or_else(|| config.model_id.clone());
    let manifest = package_manifest_path(Path::new(&model_path))
        .and_then(|path| ModelPackageManifest::from_file(path).ok());
    let local_state = loaded_model_id
        .clone()
        .map(|model_id| local_http::LocalHttpState {
            runtime: runtime.clone(),
            mlx: mlx.clone(),
            session_cache: session_cache.clone(),
            model_id,
            n_ctx,
            manifest: manifest.clone(),
            inflight: inflight.clone(),
            job_cancels: job_cancels.clone(),
        });
    let local_http = if let Some(listen) = config.local_listen.as_deref() {
        let state = local_state
            .clone()
            .context("--local-listen requires a loaded model id")?;
        Some(local_http::LocalHttpServer::bind(listen, state).await?)
    } else {
        None
    };
    let local_listen = local_http.as_ref().map(|s| s.listen().to_string());
    if let Some(addr) = local_listen.as_ref() {
        health.set_local_listen(Some(addr.clone())).await;
    }

    let loaded = LoadedJoin {
        runtime,
        mlx,
        session_cache,
        inflight: inflight.clone(),
        health: health.clone(),
        worker_keys: worker_keys.clone(),
        loaded_model_id: loaded_model_id.clone(),
        model_probe,
        weight_sha256: Some(weight_sha256),
        package_manifest: manifest,
        layer_start,
        layer_end,
        n_ctx,
        memory_budget,
        stage_index: config.stage_index,
        kv_cache_dtype: config.kv_cache_dtype,
        iroh_relays: config.iroh_relays,
    };
    let pinned_gateway = {
        let raw = config.gateway_url.trim();
        if raw.is_empty() {
            None
        } else {
            Some(hot_enroll::normalize_gateway_url(raw))
        }
    };
    let pinned_listen = local_listen
        .as_deref()
        .map(hot_enroll::normalize_listen_addr)
        .transpose()?;
    let hot = Arc::new(HotEnrollState {
        gateway: Mutex::new(pinned_gateway),
        token: Mutex::new(config.enroll_token.clone()),
        token_source: config.enroll_token_source.clone(),
        token_refresh_disabled: Mutex::new(false),
        loaded,
        session: Mutex::new(None),
        apply_lock: Mutex::new(()),
        generation: AtomicU64::new(0),
        local_http: Mutex::new(local_http),
        local_listen: Mutex::new(pinned_listen),
        local_state,
        load_path: PathBuf::from(&model_path),
        original_gguf: PathBuf::from(original_gguf),
        integrity_done: AtomicBool::new(config.local_listen.is_some()),
    });
    {
        let hot_cb = hot.clone();
        enroll_slot
            .set(Arc::new(move |req, detach| {
                let hot_cb = hot_cb.clone();
                Box::pin(async move { hot_cb.apply(req, detach).await })
            }))
            .await;
    }
    {
        let hot_cb = hot.clone();
        local_slot
            .set(Arc::new(move |req, detach| {
                let hot_cb = hot_cb.clone();
                Box::pin(async move { hot_cb.apply_local(req, detach).await })
            }))
            .await;
    }

    if wants_network {
        let gateway = hot
            .gateway
            .lock()
            .await
            .clone()
            .context("network join requires --gateway-url")?;
        hot.attach(&gateway).await?;
    } else {
        health
            .set_identity(worker_id, Uuid::nil(), loaded_model_id.clone())
            .await;
        health.set_enrolled(true).await;
        info!(
            %worker_id,
            model = ?loaded_model_id,
            local_listen = ?local_listen,
            "worker serving local OpenAI HTTP (no network enroll)"
        );
    }

    let snap = health.snapshot().await;
    let mlx = hot.loaded.mlx.clone();
    Ok(WorkerHandle {
        network_id: snap.network_id.unwrap_or(Uuid::nil()),
        worker_id: snap.worker_id.unwrap_or(worker_id),
        model_id: loaded_model_id,
        local_listen,
        health,
        hot: Some(hot),
        health_server,
        inflight,
        mlx,
    })
}

fn package_manifest_path(path: &Path) -> Option<PathBuf> {
    if path.is_dir() {
        let nested = path.join(MANIFEST_FILENAME);
        if nested.is_file() {
            return Some(nested);
        }
    }
    sibling_manifest_path(path)
}

fn hash_mlx_weights(path: &Path) -> Result<String> {
    let file = resolve_mlx_weight_file(path)?;
    sha256_file(&file).with_context(|| format!("hash {}", file.display()))
}

/// `llama-gguf-split` storage parts (`*-split-00002-of-00002.gguf`) cannot load alone.
fn is_storage_part_gguf(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.contains("-split-") && n.contains("-of-"))
}

fn resolve_model_load(
    config: &WorkerConfig,
) -> Result<(String, u32, u32, Option<u32>, Option<u32>)> {
    let path = config.model_path.as_ref().context("model path required")?;
    let gguf = Path::new(path);
    let mut layer_start = 0u32;
    let mut layer_end = u32::MAX;
    let mut load_path = path.clone();

    if let Some(manifest_path) = package_manifest_path(gguf) {
        if manifest_path.is_file() {
            if let Ok(manifest) = ModelPackageManifest::from_file(&manifest_path) {
                if let Some(stage) = config.stage_index {
                    // Full packages index by pipeline stage. Probe-generated single-shard
                    // installs still use shards[0] regardless of stage_index.
                    let assignment = if manifest.shards.len() == 1 {
                        manifest.shards.first()
                    } else {
                        manifest.shards.get(stage as usize)
                    };
                    if let Some(assignment) = assignment {
                        layer_start = assignment.layer_start;
                        layer_end = assignment.layer_end;
                        let model_dir = manifest_path.parent().unwrap_or(gguf);
                        if let Some(shard) =
                            resolve_shard_path(&manifest, model_dir, layer_start, layer_end)
                        {
                            if shard.is_dir() || shard.is_file() {
                                if shard.is_file() && is_storage_part_gguf(shard.as_path()) {
                                    anyhow::bail!(
                                        "{} is one part of a multi-file GGUF and can't be loaded alone; \
                                             use the model's layer-slice shards \
                                             or its full GGUF",
                                        shard.display()
                                    );
                                }
                                load_path = shard.display().to_string();
                            }
                        }
                    } else {
                        anyhow::bail!(
                            "stage_index {stage} out of range for manifest ({} shards)",
                            manifest.shards.len()
                        );
                    }
                }
            }
        } else if config.stage_index.is_some() {
            anyhow::bail!("stage_index set but no {MANIFEST_FILENAME} in the model package");
        }
    } else if config.stage_index.is_some() {
        anyhow::bail!("stage_index set but no {MANIFEST_FILENAME} in the model package");
    }

    Ok((load_path, layer_start, layer_end, None, None))
}

fn verify_and_hash_loaded_weights(
    load_path: &Path,
    layer_start: u32,
    layer_end: u32,
    manifest_gguf: &Path,
) -> Result<String> {
    let digest = sha256_file(load_path)
        .with_context(|| format!("hash loaded GGUF {}", load_path.display()))?;
    if let Some(manifest_path) = package_manifest_path(manifest_gguf) {
        if manifest_path.is_file() {
            if let Ok(manifest) = ModelPackageManifest::from_file(&manifest_path) {
                let range_end = if layer_end == u32::MAX {
                    manifest.n_layers.saturating_sub(1)
                } else {
                    layer_end
                };
                if let Some(expected) = expected_weight_sha256(&manifest, layer_start, range_end) {
                    if digest != expected {
                        anyhow::bail!(
                            "GGUF weight digest mismatch for {}: expected {expected}, got {digest}",
                            load_path.display()
                        );
                    }
                    info!(path = %load_path.display(), %digest, "verified model weights against manifest");
                }
            }
        }
    }
    Ok(digest)
}

async fn handle_weight_challenge(
    ctx: Arc<RwLock<WorkerContext>>,
    challenge: WeightChallenge,
) -> Result<()> {
    let (path, worker_id, network_id, worker_keys, control) = {
        let c = ctx.read().await;
        let path = if let Some(mlx) = &c.mlx {
            mlx.weight_file().to_path_buf()
        } else {
            let path = c.runtime.model_path().to_path_buf();
            if path.as_os_str().is_empty() {
                anyhow::bail!("weight challenge: no model file loaded");
            }
            path
        };
        (
            path,
            c.worker_id,
            c.network_id,
            c.worker_keys.clone(),
            c.control.clone(),
        )
    };

    let chunk = tokio::task::spawn_blocking({
        let path = path.clone();
        move || read_file_chunk(&path, challenge.offset, challenge.len)
    })
    .await
    .context("weight challenge read task")?
    .with_context(|| format!("weight challenge read {}", path.display()))?;

    let chunk_sha256 = {
        use sha2::{Digest, Sha256};
        hex::encode(Sha256::digest(&chunk))
    };
    let attestation = attestation_hash(&chunk, &challenge.nonce);
    let model_id = challenge.model_id.clone();
    let response = worker_keys.sign_weight_challenge_response(WeightChallengeResponse {
        challenge_id: challenge.challenge_id,
        worker_id,
        network_id,
        model_id,
        offset: challenge.offset,
        len: u32::try_from(chunk.len()).context("weight challenge chunk length")?,
        chunk_sha256,
        attestation_hash: attestation,
        chunk,
        signature: String::new(),
    });

    control
        .send(ControlMessage::WeightChallengeResponse { response })
        .await
        .context("send weight challenge response")?;
    Ok(())
}

/// The announcement sent right after `Hello` on every control connection: this worker's package manifest for the
/// model it serves (weight samples stripped, keyed by the id it advertises), or why it has none. The gateway
/// plans splits from it; without one, the worker serves the model on its own only.
fn manifest_announcement(
    keys: &WorkerKeys,
    worker_id: Uuid,
    network_id: Uuid,
    model_id: &str,
    manifest: Option<&ModelPackageManifest>,
) -> Result<ControlMessage> {
    let (manifest_json, missing_reason) = match manifest {
        Some(manifest) => {
            let mut manifest = manifest.without_weight_samples();
            manifest.model_id = model_id.to_string();
            let json = serde_json::to_string(&manifest).context("serialize manifest")?;
            (Some(json), None)
        }
        None => (
            None,
            Some(format!("no {MANIFEST_FILENAME} beside the model weights")),
        ),
    };
    let announce = keys.sign_model_manifest(aqd_proto::ModelManifestAnnounce {
        worker_id,
        network_id,
        worker_public_key: keys.public_key_b64(),
        model_id: model_id.to_string(),
        manifest_json,
        missing_reason,
        signature: String::new(),
    });
    Ok(ControlMessage::ModelManifest { announce })
}

fn apply_stage_layer_count(
    mut meta: ModelProbeMeta,
    layer_start: u32,
    layer_end: u32,
) -> ModelProbeMeta {
    if layer_end != u32::MAX {
        meta.n_layers = layer_end.saturating_sub(layer_start) + 1;
    }
    meta
}

fn build_mlx_probe_meta(
    path: &str,
    mlx: Option<&Arc<MlxRuntime>>,
    layer_start: u32,
    layer_end: u32,
) -> Option<ModelProbeMeta> {
    let mlx = mlx?;
    let manifest = sibling_manifest_path(Path::new(path))
        .and_then(|sibling| ModelPackageManifest::from_file(&sibling).ok());
    let n_layers = if mlx.n_layers() > 0 {
        mlx.n_layers()
    } else {
        manifest.as_ref().map(|m| m.n_layers).unwrap_or(0)
    };
    Some(apply_stage_layer_count(
        ModelProbeMeta {
            n_layers,
            hidden_dim: mlx.hidden_dim(),
            n_kv_heads: manifest.as_ref().map(|m| m.n_kv_heads).unwrap_or(0),
            gguf_path: path.to_string(),
        },
        layer_start,
        layer_end,
    ))
}

fn build_probe_meta(
    path: &str,
    model_id: Option<&str>,
    layer_start: u32,
    layer_end: u32,
) -> Option<ModelProbeMeta> {
    let gguf = Path::new(path);
    if let Some(sibling) = sibling_manifest_path(gguf) {
        if sibling.is_file() {
            info!(path = %sibling.display(), "found {MANIFEST_FILENAME} beside GGUF");
        }
    }

    match probe_gguf(gguf, model_id) {
        Ok(p) => Some(apply_stage_layer_count(
            ModelProbeMeta {
                n_layers: p.n_layers,
                hidden_dim: p.hidden_dim,
                n_kv_heads: p.n_kv_heads,
                gguf_path: path.to_string(),
            },
            layer_start,
            layer_end,
        )),
        Err(err) => {
            warn!(%err, "GGUF probe failed; heartbeat will omit architecture metadata");
            None
        }
    }
}

fn spawn_activation_acceptor(
    endpoint: Arc<ActivationEndpoint>,
    pending: Arc<Mutex<HashMap<Uuid, ActivationExpect>>>,
    upstream_jobs: Arc<Mutex<std::collections::HashMap<Uuid, Arc<UpstreamJobHandle>>>>,
    gateway_key: VerifyingKey,
    inflight: Arc<inflight::InflightTracker>,
) {
    let inflight_loop = inflight.clone();
    let _ = inflight.spawn(async move {
        loop {
            if endpoint.is_closed() || inflight_loop.is_shutting_down() {
                break;
            }
            let conn = match endpoint.accept_connection().await {
                Ok(conn) => conn,
                Err(err) => {
                    if endpoint.is_closed() || err.to_string().contains("iroh endpoint closed") {
                        break;
                    }
                    if is_transient_iroh_accept_error(&err) {
                        debug!(%err, "iroh activation accept aborted");
                    } else {
                        warn!(%err, "iroh activation accept failed");
                    }
                    continue;
                }
            };

            let endpoint = endpoint.clone();
            let pending = pending.clone();
            let upstream_jobs = upstream_jobs.clone();
            let inflight_conn = inflight_loop.clone();
            inflight_conn.clone().spawn(async move {
                loop {
                    let frame = match ActivationEndpoint::accept_frame_on(&conn).await {
                        Ok(frame) => frame,
                        Err(err) => {
                            debug!(%err, "activation session uni-stream ended");
                            conn.close(0u8.into(), b"");
                            break;
                        }
                    };

                    if let Ok(handoff) = PrefillHandoff::decode(&frame.payload) {
                        if handoff.is_decode_channel() {
                            debug!(job_id = %frame.job_id, "registered decode session from upstream");
                            // Keep the connection open for cooperative decode.
                            endpoint.register_decode_session(frame.job_id, conn).await;
                            return;
                        }
                        if handoff.is_decode_request() {
                            if let Some(reply) = frame.reply_addr.clone() {
                                let jobs = upstream_jobs.lock().await;
                                if let Some(upstream) = jobs.get(&frame.job_id) {
                                    let Some(token) = handoff.prompt_tokens.first().copied() else {
                                        warn!(
                                            job_id = %frame.job_id,
                                            pos = handoff.chunk_start,
                                            "decode request missing token id"
                                        );
                                        continue;
                                    };
                                    let pos = handoff.chunk_start as i32;
                                    let endpoint = endpoint.clone();
                                    let wire_auth = frame.wire_auth.clone();
                                    let job_id = frame.job_id;
                                    let from_stage = frame.from_stage;
                                    let to_stage = frame.to_stage;
                                    let upstream = upstream.clone();
                                    let inflight_decode = inflight_conn.clone();
                                    inflight_decode.clone().spawn(async move {
                                        let result = inflight_decode
                                            .spawn_blocking(move || {
                                                upstream.decode_boundary_token(token, pos)
                                            })
                                            .await;
                                        match result {
                                            Ok(Ok(boundary)) => {
                                                let response = handoff_to_frame(
                                                    &boundary,
                                                    job_id,
                                                    to_stage,
                                                    from_stage,
                                                    false,
                                                    &wire_auth,
                                                    None,
                                                    None,
                                                );
                                                if let Err(err) =
                                                    send_activation(&endpoint, &reply, &response)
                                                        .await
                                                {
                                                    warn!(%err, "upstream decode reply failed");
                                                }
                                            }
                                            Ok(Err(err)) => {
                                                warn!(%err, "upstream decode boundary failed")
                                            }
                                            Err(err) => {
                                                warn!(%err, "upstream decode task join failed")
                                            }
                                        }
                                    });
                                }
                            }
                            continue;
                        }
                        if handoff.is_prefill_keepalive() {
                            let expect = pending.lock().await.get(&frame.job_id).cloned();
                            if let Some(expect) = &expect {
                                if !frame.wire_auth.is_empty() && frame.wire_auth != expect.wire_auth
                                {
                                    warn!(job_id = %frame.job_id, "keepalive wire_auth mismatch");
                                    continue;
                                }
                            }
                            debug!(
                                job_id = %frame.job_id,
                                tokens_prefilled = handoff.chunk_start,
                                prompt_tokens_total = handoff.seq_len,
                                "upstream prefill keepalive"
                            );
                            endpoint.touch_activation_activity(frame.job_id).await;
                            continue;
                        }
                    }

                    let expect = pending.lock().await.get(&frame.job_id).cloned();
                    if let Some(expect) = &expect {
                        if !frame.wire_auth.is_empty() && frame.wire_auth != expect.wire_auth {
                            warn!(job_id = %frame.job_id, "activation wire_auth mismatch");
                            continue;
                        }
                    } else {
                        debug_activation(&frame, &gateway_key);
                    }
                    // Buffer for wait_for_activation; keep the session open for more chunks.
                    endpoint.deliver_activation(frame).await;
                }
            });
        }
    });
}

fn debug_activation(frame: &ActivationFrame, _gateway_key: &VerifyingKey) {
    tracing::debug!(
        job_id = %frame.job_id,
        from = frame.from_stage,
        to = frame.to_stage,
        "received unsolicited activation"
    );
}

async fn clear_pending_activation(
    pending: &Mutex<HashMap<Uuid, ActivationExpect>>,
    activation: &ActivationEndpoint,
    job_id: Uuid,
) {
    pending.lock().await.remove(&job_id);
    activation.clear_activation_job(job_id).await;
}

async fn publish_heartbeat(ctx: &Arc<RwLock<WorkerContext>>) {
    let heartbeat = {
        let c = ctx.read().await;
        let layer_start = if c.layer_end != u32::MAX {
            Some(c.layer_start)
        } else {
            None
        };
        let layer_end = if c.layer_end != u32::MAX {
            Some(c.layer_end)
        } else {
            None
        };

        let inventory = if let Some(mlx) = &c.mlx {
            vec![ModelInventoryEntry {
                model_id: mlx.model_id().to_string(),
                bytes_loaded: mlx.model_bytes(),
                layer_start,
                layer_end,
                expert_start: None,
                expert_end: None,
                n_layers: c.model_probe.as_ref().map(|p| p.n_layers).or_else(|| {
                    let n = mlx.n_layers();
                    (n > 0).then_some(n)
                }),
                hidden_dim: Some(mlx.hidden_dim()),
                n_kv_heads: c
                    .model_probe
                    .as_ref()
                    .map(|p| p.n_kv_heads)
                    .filter(|n| *n > 0),
                gguf_path: None,
                shard_path: Some(mlx.weight_file().display().to_string()),
                weight_sha256: c.weight_sha256.clone(),
            }]
        } else if let Some(model_id) = c.runtime.model_id() {
            let (n_layers, hidden_dim, n_kv_heads, gguf_path) = if let Some(probe) = &c.model_probe
            {
                (
                    Some(probe.n_layers),
                    Some(probe.hidden_dim),
                    Some(probe.n_kv_heads),
                    Some(probe.gguf_path.clone()),
                )
            } else {
                (None, None, None, None)
            };
            vec![ModelInventoryEntry {
                model_id: model_id.to_string(),
                bytes_loaded: c.runtime.model_bytes(),
                layer_start,
                layer_end,
                expert_start: c.runtime.expert_start(),
                expert_end: c.runtime.expert_end(),
                n_layers,
                hidden_dim,
                n_kv_heads,
                gguf_path,
                shard_path: Some(c.runtime.model_path().display().to_string()),
                weight_sha256: c.weight_sha256.clone(),
            }]
        } else {
            vec![]
        };

        c.worker_keys.sign_heartbeat(WorkerHeartbeat {
            worker_id: c.worker_id,
            network_id: c.network_id,
            hostname: local_hostname(),
            available_bytes: c.memory_budget.effective_bytes,
            backend: detect_backend(),
            model_inventory: inventory,
            sent_at: chrono::Utc::now(),
            n_ctx_max: c.n_ctx,
            listen_addr: c.peer_addr.clone(),
            rtt_ms: None,
            pipeline_stage: c.stage_index,
            worker_public_key: c.worker_keys.public_key_b64(),
            iroh_endpoint_id: c.iroh_endpoint_id.clone(),
            signature: String::new(),
        })
    };

    let control = ctx.read().await.control.clone();
    let health = ctx.read().await.health.clone();
    match control.send_heartbeat(heartbeat).await {
        Ok(()) => health.record_heartbeat(true).await,
        Err(err) => {
            health.record_heartbeat(false).await;
            warn!(%err, "heartbeat send failed");
        }
    }
}

async fn task_matches_worker(ctx: &Arc<RwLock<WorkerContext>>, task: &WorkerTask) -> bool {
    let c = ctx.read().await;
    if !task_assigned_to_worker(&task, c.worker_id) {
        return false;
    }
    match c.stage_index {
        Some(expected) => task.stage_index == expected,
        None => task.envelope.plan_kind == PlanKind::SingleNode,
    }
}

async fn report_job_failed(
    control: &Arc<ControlPlane>,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    err: &anyhow::Error,
    decode_tokens: u32,
) {
    let error = err.to_string();
    warn!(%job_id, stage_index, %worker_id, %error, "reporting job failed to gateway");
    if let Err(send_err) = control
        .send_job_failed(JobFailed {
            job_id,
            stage_index,
            worker_id,
            error,
            decode_tokens,
        })
        .await
    {
        warn!(%job_id, %send_err, "failed to send job_failed to gateway");
    }
}

async fn verify_task(ctx: &WorkerContext, task: &WorkerTask) -> Result<()> {
    verify_envelope_with_key(&task.envelope, ctx.network_id, &ctx.gateway_key)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if task.signature.is_empty() {
        anyhow::bail!("unsigned worker task");
    }
    let mut unsigned = task.clone();
    unsigned.signature = String::new();
    let payload = serde_json::to_vec(&unsigned)?;
    let sig_bytes = base64::engine::general_purpose::STANDARD
        .decode(&task.signature)
        .context("decode task signature")?;
    let sig = ed25519_dalek::Signature::from_slice(&sig_bytes).context("parse task signature")?;
    ctx.gateway_key
        .verify(&payload, &sig)
        .map_err(|_| anyhow::anyhow!("invalid task signature"))?;
    if !task_assigned_to_worker(task, ctx.worker_id) {
        anyhow::bail!("task not assigned to this worker");
    }
    Ok(())
}

async fn handle_task(ctx: Arc<RwLock<WorkerContext>>, task: WorkerTask) -> Result<()> {
    let started = std::time::Instant::now();
    let (control, runtime, activation, peer_addr, pending, worker_id, inflight, job_cancels) = {
        let c = ctx.read().await;
        verify_task(&c, &task).await?;
        (
            c.control.clone(),
            c.runtime.clone(),
            c.activation.clone(),
            c.peer_addr.clone(),
            c.pending_activation.clone(),
            c.worker_id,
            c.inflight.clone(),
            c.job_cancels.clone(),
        )
    };

    let job_id = task.envelope.job_id;
    let stage_index = task.stage_index;
    let cancel = job_cancels.flag(job_id);
    let _cancel_guard = CancelFlagGuard {
        cancels: job_cancels,
        job_id,
    };
    job_was_cancelled(&cancel)?;

    match task.envelope.plan_kind {
        PlanKind::MoeSplit => {
            handle_moe_task(
                &control,
                &runtime,
                &task,
                job_id,
                stage_index,
                worker_id,
                started,
                &inflight,
                cancel.clone(),
            )
            .await?;
            return Ok(());
        }
        PlanKind::LayerSplit => {
            return handle_layer_split_task(
                ctx,
                task,
                job_id,
                stage_index,
                worker_id,
                control,
                runtime,
                activation,
                peer_addr,
                pending,
                started,
                inflight,
                cancel,
            )
            .await;
        }
        PlanKind::SingleNode => {}
    }

    let prefill = estimate_prefill_tokens(&task.messages);
    stream_task_generation(
        &control,
        &runtime,
        Some(&ctx),
        &task,
        job_id,
        stage_index,
        worker_id,
        prefill,
        started,
        &inflight,
        cancel,
    )
    .await?;
    Ok(())
}

async fn stream_task_generation(
    control: &Arc<ControlPlane>,
    runtime: &Arc<StageRuntime>,
    ctx: Option<&Arc<RwLock<WorkerContext>>>,
    task: &WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    prefill: u32,
    started: std::time::Instant,
    inflight: &Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let session_cache = if let Some(ctx) = ctx {
        Some(ctx.read().await.session_cache.clone())
    } else {
        None
    };
    let mlx = if let Some(ctx) = ctx {
        ctx.read().await.mlx.clone()
    } else {
        None
    };
    let task_clone = task.clone();
    let runtime_clone = runtime.clone();
    stream_generation_to_gateway(
        control,
        job_id,
        stage_index,
        worker_id,
        prefill,
        started,
        inflight,
        move |piece_tx, prefill_tx, before_free| {
            let pieces = std::sync::Arc::new(std::sync::Mutex::new(Some(piece_tx)));
            let pieces_cb = std::sync::Arc::clone(&pieces);
            let cancel_tokens = Arc::clone(&cancel);
            let mut callback = move |delta: aqd_proto::StreamDelta| {
                job_was_cancelled(&cancel_tokens)?;
                if !delta_visible(&delta) {
                    return Ok(());
                }
                if let Some(tx) = pieces_cb
                    .lock()
                    .unwrap_or_else(|err| err.into_inner())
                    .as_ref()
                {
                    tx.send(delta).ok();
                }
                Ok(())
            };
            let cancel_prefill = Arc::clone(&cancel);
            let mut prefill_callback = move |prefilled: u32, total: u32| {
                job_was_cancelled(&cancel_prefill)?;
                prefill_tx.send((prefilled, total)).ok();
                Ok(())
            };
            if let Some(mlx) = mlx {
                let pieces_done = std::sync::Arc::clone(&pieces);
                let mut before_done = move |output: &aqd_runtime_llama::GenerationOutput| {
                    pieces_done
                        .lock()
                        .unwrap_or_else(|err| err.into_inner())
                        .take();
                    before_free(output)
                };
                mlx.run_task_with_options(
                    &task_clone,
                    &mut callback,
                    session_cache.as_deref(),
                    Some(started),
                    Some(&mut prefill_callback),
                    Some(&mut before_done),
                )
            } else {
                let mut before_free = move |output: &aqd_runtime_llama::GenerationOutput| {
                    pieces.lock().unwrap_or_else(|err| err.into_inner()).take();
                    before_free(output)
                };
                runtime_clone.run_task_with_options(
                    &task_clone,
                    Some(&mut callback),
                    session_cache.as_deref(),
                    Some(started),
                    Some(&mut prefill_callback),
                    Some(&mut before_free),
                )
            }
        },
    )
    .await
}

fn spawn_prefill_progress_forwarder(
    control: Arc<ControlPlane>,
    job_id: Uuid,
    stage_index: u32,
    inflight: Arc<inflight::InflightTracker>,
) -> std::sync::mpsc::SyncSender<(u32, u32)> {
    let (tx, rx) = std::sync::mpsc::sync_channel(64);
    // Bridge blocking recv onto a std thread so we never park a Tokio worker
    // (which starved the token forwarder during cooperative decode).
    let (async_tx, mut async_rx) = mpsc::unbounded_channel::<(u32, u32)>();
    std::thread::spawn(move || {
        while let Ok(msg) = rx.recv() {
            if async_tx.send(msg).is_err() {
                break;
            }
        }
    });
    let _ = inflight.spawn(async move {
        while let Some((tokens_prefilled, prompt_tokens_total)) = async_rx.recv().await {
            let progress = PrefillProgress {
                job_id,
                stage_index,
                tokens_prefilled,
                prompt_tokens_total: Some(prompt_tokens_total),
            };
            if control.send_prefill_progress(progress).await.is_err() {
                break;
            }
        }
    });
    tx
}

/// Send a token chunk from a `spawn_blocking` / decode thread without waiting
/// for an async forwarder to be scheduled.
fn send_token_chunk_blocking(
    handle: &tokio::runtime::Handle,
    control: &ControlPlane,
    chunk: TokenChunk,
) -> Result<()> {
    handle
        .block_on(control.send_token_chunk(chunk))
        .context("stream token to gateway")
}

/// Refresh job activity during silent stalls (session export, waiting for decode
/// session, downstream context open/ingest) so the gateway watchdog does not
/// declare `worker heartbeat stale` while the worker is still making progress.
const PREFILL_ACTIVITY_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);

/// How often stage 0 pulses the activation wire while still computing prefill,
/// so stage 1's idle wait does not fire `timed out waiting for prefill activation chunk`.
const ACTIVATION_PREFILL_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(5);

struct PrefillActivityKeepalive {
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Drop for PrefillActivityKeepalive {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
    }
}

/// Wire keepalive that must be fully stopped before opening the decode session,
/// otherwise an in-flight dial races the decode handshake on stage 1's accept loop.
struct ActivationPrefillKeepalive {
    stop_tx: Option<tokio::sync::oneshot::Sender<()>>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl ActivationPrefillKeepalive {
    async fn stop(mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(join) = self.join.take() {
            let _ = join.await;
        }
    }
}

impl Drop for ActivationPrefillKeepalive {
    fn drop(&mut self) {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        if let Some(join) = self.join.take() {
            join.abort();
        }
    }
}

fn spawn_prefill_activity_keepalive(
    control: Arc<ControlPlane>,
    job_id: Uuid,
    stage_index: u32,
    tokens_prefilled: u32,
    prompt_tokens_total: u32,
    inflight: &Arc<inflight::InflightTracker>,
) -> PrefillActivityKeepalive {
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel();
    let progress = PrefillProgress {
        job_id,
        stage_index,
        tokens_prefilled,
        prompt_tokens_total: Some(prompt_tokens_total),
    };
    let _ = inflight.spawn(async move {
        if control
            .send_prefill_progress(progress.clone())
            .await
            .is_err()
        {
            return;
        }
        loop {
            tokio::select! {
                _ = &mut stop_rx => break,
                _ = tokio::time::sleep(PREFILL_ACTIVITY_KEEPALIVE_INTERVAL) => {
                    if control.send_prefill_progress(progress.clone()).await.is_err() {
                        break;
                    }
                }
            }
        }
    });
    PrefillActivityKeepalive {
        stop_tx: Some(stop_tx),
    }
}

/// Pulse empty keepalive frames on the shared activation session while stage 0
/// is still prefilling so stage 1's idle wait does not fire prematurely.
fn spawn_activation_prefill_keepalive(
    session: Arc<tokio::sync::Mutex<Option<ActivationSession>>>,
    job_id: Uuid,
    from_stage: u32,
    to_stage: u32,
    wire_auth: String,
    inflight: &Arc<inflight::InflightTracker>,
) -> Result<ActivationPrefillKeepalive> {
    let (stop_tx, mut stop_rx) = tokio::sync::oneshot::channel();
    let join = inflight
        .spawn(async move {
            loop {
                tokio::select! {
                    _ = &mut stop_rx => break,
                    _ = tokio::time::sleep(ACTIVATION_PREFILL_KEEPALIVE_INTERVAL) => {
                        let frame = build_prefill_keepalive_frame(
                            job_id,
                            from_stage,
                            to_stage,
                            &wire_auth,
                            0,
                            0,
                        );
                        let guard = session.lock().await;
                        let Some(session) = guard.as_ref() else {
                            break;
                        };
                        if let Err(err) = session.send_frame(&frame).await {
                            debug!(%err, %job_id, "activation prefill keepalive send failed");
                        }
                    }
                }
            }
        })
        .context("spawn activation prefill keepalive")?;
    Ok(ActivationPrefillKeepalive {
        stop_tx: Some(stop_tx),
        join: Some(join),
    })
}

fn is_transient_iroh_accept_error(err: &anyhow::Error) -> bool {
    is_transient_iroh_error(err)
}

/// Transient Iroh/QUIC failures worth retrying (connect, reset, timeout).
fn is_transient_iroh_error(err: &anyhow::Error) -> bool {
    let msg = err.to_string().to_lowercase();
    msg.contains("pto expired")
        || msg.contains("complete iroh handshake")
        || msg.contains("connection lost")
        || msg.contains("timed out")
        || msg.contains("timeout")
        || msg.contains("reset")
        || msg.contains("connect iroh")
        || msg.contains("write activation")
        || msg.contains("open activation")
        || msg.contains("connection closed")
        || msg.contains("broken pipe")
        || msg.contains("application closed")
        || msg.contains("stateless reset")
        || msg.contains("network unreachable")
}

const ACTIVATION_OPEN_ATTEMPTS: u32 = 3;
const ACTIVATION_SEND_ATTEMPTS: u32 = 2;
const ACTIVATION_RETRY_BASE: Duration = Duration::from_millis(200);

fn activation_retry_backoff(attempt: u32) -> Duration {
    let mult = 1u64 << attempt.min(3);
    ACTIVATION_RETRY_BASE.saturating_mul(mult as u32)
}

async fn open_activation_session_with_retry(
    activation: &ActivationEndpoint,
    downstream: &str,
    job_id: Uuid,
    inflight: &inflight::InflightTracker,
) -> Result<ActivationSession> {
    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..ACTIVATION_OPEN_ATTEMPTS {
        if inflight.is_shutting_down() {
            anyhow::bail!("shutdown during activation open");
        }
        match activation.open_activation_session(downstream).await {
            Ok(session) => return Ok(session),
            Err(err) => {
                let retryable =
                    is_transient_iroh_error(&err) && attempt + 1 < ACTIVATION_OPEN_ATTEMPTS;
                if retryable {
                    warn!(
                        %job_id,
                        attempt = attempt + 1,
                        max_attempts = ACTIVATION_OPEN_ATTEMPTS,
                        %err,
                        "transient activation open failure; retrying"
                    );
                    last_err = Some(err);
                    tokio::time::sleep(activation_retry_backoff(attempt)).await;
                    continue;
                }
                return Err(err).context("open activation session to downstream");
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("activation open failed")))
        .context("open activation session to downstream")
}

/// Send one prefill/keepalive frame with a short retry budget.
///
/// Reconnect is allowed only when `frames_sent == 0` (nothing committed downstream yet).
/// Mid-stream reconnect would skip already-delivered chunks, so those failures fail the job.
async fn send_activation_frame_with_retry(
    activation: &ActivationEndpoint,
    downstream: &str,
    session: &Arc<tokio::sync::Mutex<Option<ActivationSession>>>,
    frame: &ActivationFrame,
    job_id: Uuid,
    frames_sent: usize,
    inflight: &inflight::InflightTracker,
) -> Result<()> {
    let mut last_err: Option<anyhow::Error> = None;
    for attempt in 0..ACTIVATION_SEND_ATTEMPTS {
        if inflight.is_shutting_down() {
            anyhow::bail!("shutdown during activation write");
        }
        let send_result = {
            let guard = session.lock().await;
            let sess = guard
                .as_ref()
                .context("activation session closed during prefill")?;
            sess.send_frame(frame).await
        };
        match send_result {
            Ok(()) => return Ok(()),
            Err(err) => {
                let retryable =
                    is_transient_iroh_error(&err) && attempt + 1 < ACTIVATION_SEND_ATTEMPTS;
                if !retryable {
                    return Err(err).context("write activation frame");
                }
                warn!(
                    %job_id,
                    attempt = attempt + 1,
                    max_attempts = ACTIVATION_SEND_ATTEMPTS,
                    frames_sent,
                    %err,
                    "transient activation write failure; retrying"
                );
                last_err = Some(err);
                if frames_sent == 0 {
                    let new_session = open_activation_session_with_retry(
                        activation, downstream, job_id, inflight,
                    )
                    .await?;
                    *session.lock().await = Some(new_session);
                } else {
                    tokio::time::sleep(activation_retry_backoff(attempt)).await;
                }
            }
        }
    }
    Err(last_err.unwrap_or_else(|| anyhow::anyhow!("activation write failed")))
        .context("write activation frame")
}

async fn stream_generation_to_gateway(
    control: &Arc<ControlPlane>,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    prefill: u32,
    started: std::time::Instant,
    inflight: &Arc<inflight::InflightTracker>,
    run: impl FnOnce(
            mpsc::UnboundedSender<aqd_proto::StreamDelta>,
            mpsc::UnboundedSender<(u32, u32)>,
            &mut dyn FnMut(&aqd_runtime_llama::GenerationOutput) -> Result<()>,
        ) -> Result<aqd_runtime_llama::GenerationOutput>
        + Send
        + 'static,
) -> Result<()> {
    let (piece_tx, mut piece_rx) = mpsc::unbounded_channel::<aqd_proto::StreamDelta>();
    let (prefill_tx, mut prefill_rx) = mpsc::unbounded_channel::<(u32, u32)>();
    let (settled_tx, mut settled_rx) =
        tokio::sync::oneshot::channel::<aqd_runtime_llama::GenerationOutput>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    // Covers the silent KV save before the first token. `done` itself is sent
    // before the context free, so this does not have to span that free.
    let _keepalive = spawn_prefill_activity_keepalive(
        control.clone(),
        job_id,
        stage_index,
        0,
        prefill,
        inflight,
    );
    let mut gen = inflight.spawn_blocking_joinable(move || {
        let mut settled_tx = Some(settled_tx);
        let mut release_rx = Some(release_rx);
        let mut before_free = move |output: &aqd_runtime_llama::GenerationOutput| {
            if let Some(tx) = settled_tx.take() {
                let _ = tx.send(output.clone());
            }
            if let Some(rx) = release_rx.take() {
                let _ = rx.recv();
            }
            Ok(())
        };
        run(piece_tx, prefill_tx, &mut before_free)
    })?;

    let control_bg = control.clone();
    let forward_inflight = inflight.clone();
    let forward = forward_inflight.spawn(async move {
        while let Some(delta) = piece_rx.recv().await {
            let chunk = token_chunk_from_delta(job_id, stage_index, delta);
            if control_bg.send_token_chunk(chunk).await.is_err() {
                break;
            }
        }
    });

    let control_prefill = control.clone();
    let prefill_job_id = job_id;
    let prefill_stage = stage_index;
    let _ = inflight.spawn(async move {
        while let Some((tokens_prefilled, prompt_tokens_total)) = prefill_rx.recv().await {
            let progress = PrefillProgress {
                job_id: prefill_job_id,
                stage_index: prefill_stage,
                tokens_prefilled,
                prompt_tokens_total: Some(prompt_tokens_total),
            };
            if control_prefill
                .send_prefill_progress(progress)
                .await
                .is_err()
            {
                break;
            }
        }
    });

    // `settled` fires when the reply is finished and before the session snapshot
    // is written. Send `done`, then release the blocking thread to save the cache.
    // A path that never settles completes the join instead.
    let early = tokio::select! {
        joined = &mut gen => Err(joined),
        settled = &mut settled_rx => Ok(settled),
    };
    let send_done = |output: aqd_runtime_llama::GenerationOutput| async {
        if let Some(forward) = forward {
            let _ = forward.await;
        }
        finish_generation_job(
            control,
            job_id,
            stage_index,
            worker_id,
            prefill,
            started,
            output,
        )
        .await
    };
    match early {
        Ok(Ok(output)) => {
            let sent = send_done(output).await;
            let _ = release_tx.send(());
            let _ = gen.await;
            sent
        }
        // When the join won the `select!`, its result is already taken; awaiting `gen` again would panic.
        Ok(Err(_)) | Err(_) => {
            let joined = match early {
                Err(joined) => joined,
                Ok(_) => gen.await,
            };
            let output = match joined {
                Ok(Ok(output)) => output,
                Ok(Err(err)) => return Err(err),
                Err(err) if err.is_cancelled() => anyhow::bail!("worker shutting down"),
                Err(err) => return Err(err.into()),
            };
            send_done(output).await
        }
    }
}

fn token_chunk_from_delta(job_id: Uuid, stage_index: u32, delta: StreamDelta) -> TokenChunk {
    TokenChunk {
        job_id,
        stage_index,
        token: delta.content.unwrap_or_default(),
        reasoning: delta.reasoning,
        reasoning_content: delta.reasoning_content,
        tool_calls: delta.tool_calls,
        parsed: None,
        done: false,
        completion_tokens: None,
        prompt_tokens: None,
    }
}

fn done_token_chunk(
    job_id: Uuid,
    stage_index: u32,
    output: &aqd_runtime_llama::GenerationOutput,
) -> TokenChunk {
    TokenChunk {
        job_id,
        stage_index,
        token: String::new(),
        reasoning: None,
        reasoning_content: None,
        tool_calls: None,
        parsed: output.parsed.clone(),
        done: true,
        completion_tokens: Some(output.completion_tokens()),
        prompt_tokens: (output.prompt_tokens > 0).then_some(output.prompt_tokens),
    }
}

async fn finish_generation_job(
    control: &Arc<ControlPlane>,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    prefill: u32,
    started: std::time::Instant,
    output: aqd_runtime_llama::GenerationOutput,
) -> Result<()> {
    report_stage_complete(
        control,
        job_id,
        stage_index,
        worker_id,
        if output.prompt_tokens > 0 {
            output.prompt_tokens
        } else {
            prefill
        },
        output.completion_tokens(),
        0,
        started.elapsed().as_millis() as u64,
        output.first_token_ms,
    )
    .await?;
    control
        .send_token_chunk(done_token_chunk(job_id, stage_index, &output))
        .await?;
    Ok(())
}

async fn handle_moe_task(
    control: &Arc<ControlPlane>,
    runtime: &Arc<StageRuntime>,
    task: &WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    started: std::time::Instant,
    inflight: &Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    if !StageRuntime::is_final_stage_task(task) {
        info!(%job_id, stage_index, "moe expert shard ready (non-final stage)");
        return Ok(());
    }
    let prefill = estimate_prefill_tokens(&task.messages);
    stream_task_generation(
        control,
        runtime,
        None,
        task,
        job_id,
        stage_index,
        worker_id,
        prefill,
        started,
        inflight,
        cancel,
    )
    .await
}

async fn handle_layer_split_task(
    ctx: Arc<RwLock<WorkerContext>>,
    task: WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    control: Arc<ControlPlane>,
    runtime: Arc<StageRuntime>,
    activation: Arc<ActivationEndpoint>,
    _peer_addr: Option<String>,
    pending: Arc<Mutex<HashMap<Uuid, ActivationExpect>>>,
    started: std::time::Instant,
    inflight: Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    job_was_cancelled(&cancel)?;
    let worker_keys = ctx.read().await.worker_keys.clone();
    let mlx = ctx.read().await.mlx.clone();
    let is_final = StageRuntime::is_final_stage_task(&task);
    let prefill = estimate_prefill_tokens(&task.messages);
    let physical = mlx
        .as_ref()
        .map(|m| m.is_physical_upstream() || m.is_physical_downstream())
        .unwrap_or_else(|| {
            runtime
                .engine()
                .map(|e| e.is_physical_upstream() || e.is_physical_downstream())
                .unwrap_or(false)
        });

    let wire_auth = task
        .wire
        .as_ref()
        .and_then(|w| w.wire_auth.clone())
        .unwrap_or_default();
    let chunk_size = task
        .wire
        .as_ref()
        .map(|w| w.prefill_chunk_tokens)
        .unwrap_or(64)
        .max(1);

    if is_final && stage_index > 0 {
        pending.lock().await.insert(
            job_id,
            ActivationExpect {
                wire_auth: wire_auth.clone(),
            },
        );
    }

    let cached_prefix_tokens = local_stage_cached_prefix(ctx.clone(), &runtime, &task).await;
    {
        let listen_addr = activation.advertise_token()?;
        let ready = StageReady {
            job_id,
            stage_index,
            worker_id,
            listen_addr: listen_addr.clone(),
            worker_public_key: worker_keys.public_key_b64(),
            cached_prefix_tokens,
        };
        control.send_stage_ready(ready).await?;
    }

    if is_final {
        if stage_index > 0 {
            if physical {
                if let Some(mlx) = mlx.clone() {
                    let result = handle_physical_downstream_mlx(
                        ctx,
                        task,
                        job_id,
                        stage_index,
                        worker_id,
                        control,
                        mlx,
                        activation.clone(),
                        pending.clone(),
                        started,
                        prefill,
                        wire_auth,
                        chunk_size,
                        inflight,
                        cancel.clone(),
                    )
                    .await;
                    clear_pending_activation(&pending, &activation, job_id).await;
                    return result;
                }
                let result = handle_physical_downstream(
                    ctx,
                    task,
                    job_id,
                    stage_index,
                    worker_id,
                    control,
                    runtime,
                    activation.clone(),
                    pending.clone(),
                    started,
                    prefill,
                    wire_auth,
                    chunk_size,
                    inflight,
                    cancel.clone(),
                )
                .await;
                clear_pending_activation(&pending, &activation, job_id).await;
                return result;
            }

            let incoming = match activation
                .wait_for_activation(job_id, Duration::from_secs(90))
                .await
            {
                Ok(frame) => frame,
                Err(err) => {
                    clear_pending_activation(&pending, &activation, job_id).await;
                    return Err(err).context("timed out waiting for upstream activation");
                }
            };
            if incoming.job_id != job_id {
                clear_pending_activation(&pending, &activation, job_id).await;
                anyhow::bail!(
                    "activation job_id mismatch: got {}, expected {job_id}",
                    incoming.job_id
                );
            }
            if !wire_auth.is_empty() && incoming.wire_auth != wire_auth {
                clear_pending_activation(&pending, &activation, job_id).await;
                anyhow::bail!("activation wire_auth rejected");
            }
            clear_pending_activation(&pending, &activation, job_id).await;

            let task_clone = task.clone();
            let runtime_clone = runtime.clone();
            let session_cache = ctx.read().await.session_cache.clone();
            let cancel_downstream = cancel.clone();
            stream_generation_to_gateway(
                &control,
                job_id,
                stage_index,
                worker_id,
                prefill,
                started,
                &inflight,
                move |piece_tx, _prefill_tx, _before_free| {
                    let mut callback = |delta: aqd_proto::StreamDelta| {
                        job_was_cancelled(&cancel_downstream)?;
                        if !delta_visible(&delta) {
                            return Ok(());
                        }
                        piece_tx.send(delta).ok();
                        Ok(())
                    };
                    runtime_clone.continue_from_activation_with_options(
                        &task_clone,
                        &incoming,
                        Some(&mut callback),
                        Some(started),
                        Some(session_cache.as_ref()),
                    )
                },
            )
            .await?;
            return Ok(());
        }

        stream_task_generation(
            &control,
            &runtime,
            Some(&ctx),
            &task,
            job_id,
            stage_index,
            worker_id,
            prefill,
            started,
            &inflight,
            cancel.clone(),
        )
        .await?;
        return Ok(());
    }

    if physical {
        if let Some(mlx) = mlx {
            return handle_physical_upstream_mlx(
                ctx,
                task,
                job_id,
                stage_index,
                worker_id,
                control,
                mlx,
                activation,
                started,
                prefill,
                wire_auth,
                chunk_size,
                inflight,
                cancel,
            )
            .await;
        }
        return handle_physical_upstream(
            ctx,
            task,
            job_id,
            stage_index,
            worker_id,
            control,
            runtime,
            activation,
            started,
            prefill,
            wire_auth,
            chunk_size,
            inflight,
            cancel,
        )
        .await;
    }

    let downstream = task
        .wire
        .as_ref()
        .and_then(|w| w.downstream_addr.clone())
        .context("layer split stage missing downstream_addr")?;

    let to_stage = stage_index + 1;
    let session_cache = ctx.read().await.session_cache.clone();
    let frame = inflight
        .spawn_blocking({
            let task = task.clone();
            move || {
                runtime.export_stage_activation(
                    &task,
                    job_id,
                    to_stage,
                    Some(session_cache.as_ref()),
                )
            }
        })
        .await??;

    let frame = ActivationFrame { wire_auth, ..frame };

    send_activation(&activation, &downstream, &frame).await?;
    info!(%job_id, stage_index, "sent activation to downstream");
    report_stage_complete(
        &control,
        job_id,
        stage_index,
        worker_id,
        prefill,
        0,
        frame.payload.len() as u64,
        started.elapsed().as_millis() as u64,
        None,
    )
    .await?;
    Ok(())
}

async fn handle_physical_upstream_mlx(
    _ctx: Arc<RwLock<WorkerContext>>,
    task: WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    control: Arc<ControlPlane>,
    mlx: Arc<MlxRuntime>,
    activation: Arc<ActivationEndpoint>,
    started: std::time::Instant,
    prefill: u32,
    wire_auth: String,
    chunk_size: u32,
    inflight: Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let downstream = task
        .wire
        .as_ref()
        .and_then(|w| w.downstream_addr.clone())
        .context("physical upstream missing downstream_addr")?;
    let to_stage = stage_index + 1;
    let session =
        open_activation_session_with_retry(&activation, &downstream, job_id, &inflight).await?;
    let session = Arc::new(tokio::sync::Mutex::new(Some(session)));
    let listen_addr = activation.advertise_token()?;
    let (handoff_tx, handoff_rx) = std::sync::mpsc::sync_channel::<PrefillHandoff>(2);
    let (async_handoff_tx, mut async_handoff_rx) = mpsc::unbounded_channel::<PrefillHandoff>();
    std::thread::spawn(move || {
        while let Ok(handoff) = handoff_rx.recv() {
            if async_handoff_tx.send(handoff).is_err() {
                break;
            }
        }
    });
    let mlx_prefill = mlx.clone();
    let task_prefill = task.clone();
    let prefill_tx =
        spawn_prefill_progress_forwarder(control.clone(), job_id, stage_index, inflight.clone());
    let cancel_prefill = Arc::clone(&cancel);
    let prefill_job = inflight.spawn_blocking_joinable(move || {
        mlx_prefill.export_upstream_prefill_streaming(&task_prefill, chunk_size, |handoff| {
            job_was_cancelled(&cancel_prefill)?;
            let tokens_prefilled = handoff.chunk_start.saturating_add(handoff.chunk_len);
            // every chunk carries its own ids (stage 1 primes MTP with them); only the final one has the prompt
            let total = if handoff.prompt_tokens.is_empty() || !handoff.is_prefill_final() {
                handoff.seq_len
            } else {
                handoff.prompt_tokens.len() as u32
            };
            let _ = prefill_tx.send((tokens_prefilled, total.max(tokens_prefilled)));
            handoff_tx.send(handoff).ok();
            Ok(())
        })
    })?;
    let mut bytes_out = 0u64;
    let mut chunks = 0usize;
    let mut cancelled = false;
    while let Some(handoff) = async_handoff_rx.recv().await {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        let done = handoff.is_prefill_final();
        let frame = handoff_to_frame(
            &handoff,
            job_id,
            stage_index,
            to_stage,
            done,
            &wire_auth,
            None,
            Some(listen_addr.clone()),
        );
        bytes_out += frame.payload.len() as u64;
        if let Some(sim) = netsim::get() {
            // chunks queue on the uplink; the first also pays the one-way latency (later ones pipeline behind it)
            if chunks == 0 {
                netsim::wait_until(tokio::time::Instant::now() + sim.half_rtt).await;
            }
            sim.up(frame.payload.len() + 128, false).await;
        }
        send_activation_frame_with_retry(
            &activation,
            &downstream,
            &session,
            &frame,
            job_id,
            chunks,
            &inflight,
        )
        .await?;
        chunks += 1;
    }
    if cancelled {
        drop(async_handoff_rx);
        let _ = prefill_job.await;
        anyhow::bail!("job cancelled");
    }
    let _ = prefill_job.await??;

    let mlx_decode = mlx.clone();
    let inflight_decode = inflight.clone();
    let session_for_decode = session.clone();
    let wire_auth_decode = wire_auth.clone();
    inflight_decode.clone().spawn(async move {
        let handshake =
            build_decode_channel_frame(job_id, stage_index, to_stage, &wire_auth_decode);
        let owned = {
            let mut guard = session_for_decode.lock().await;
            guard.take()
        };
        let Some(owned) = owned else {
            return;
        };
        if let Ok(session) = owned.into_decode_session(&handshake).await {
            let mlx = mlx_decode.clone();
            let inflight_session = inflight_decode.clone();
            let serve = ActivationEndpoint::serve_decode_session(session, move |frame| {
                let mlx = mlx.clone();
                let inflight_boundary = inflight_session.clone();
                async move {
                    let handoff = PrefillHandoff::decode(&frame.payload)?;
                    if handoff.prompt_tokens.is_empty() {
                        anyhow::bail!("decode request missing token id");
                    }
                    // one id = classic decode; several = sampled token + MTP drafts (stage 0 rolls back rows the
                    // previous round rejected, seen from `pos`)
                    let tokens = handoff.prompt_tokens.clone();
                    let pos = handoff.chunk_start;
                    let job_key = frame.job_id.to_string();
                    let boundary = inflight_boundary
                        .spawn_blocking(move || {
                            let t0 = std::time::Instant::now();
                            let rows = mlx.decode_rows(&tokens, pos, Some(&job_key));
                            split_trace_stage0(t0.elapsed());
                            rows
                        })
                        .await
                        .context("decode boundary join")??;
                    Ok(handoff_to_frame(
                        &boundary,
                        frame.job_id,
                        frame.to_stage,
                        frame.from_stage,
                        false,
                        &frame.wire_auth,
                        None,
                        None,
                    ))
                }
            });
            let _ = serve.await;
        }
    });

    report_stage_complete(
        &control,
        job_id,
        stage_index,
        worker_id,
        prefill,
        0,
        bytes_out,
        started.elapsed().as_millis() as u64,
        None,
    )
    .await?;
    Ok(())
}

/// Test-only network simulation for split runs on one machine: AQD_NETSIM="RTT_MS:MBPS". Each direction is a link
/// that carries one message at a time (bytes / rate, queued behind earlier sends); a message arrives RTT/2 after it
/// has crossed. Stage 1 applies it to its decode requests (down) and the rows coming back (up); stage 0 to prefill
/// chunks (up). Applies to the MLX and GGUF split paths. Unset: no effect.
mod netsim {
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;
    use tokio::time::Instant;

    pub struct Sim {
        pub half_rtt: Duration,
        bytes_per_s: f64,
        up: Mutex<Option<Instant>>,
        down: Mutex<Option<Instant>>,
    }

    pub fn get() -> Option<&'static Sim> {
        static SIM: OnceLock<Option<Sim>> = OnceLock::new();
        SIM.get_or_init(|| {
            let spec = aqd_profile::dev_var("AQD_NETSIM").ok()?;
            let (rtt, mbps) = spec.split_once(':')?;
            let rtt: f64 = rtt.trim().parse().ok()?;
            let mbps: f64 = mbps.trim().parse().ok()?;
            tracing::info!(rtt_ms = rtt, mbps, "AQD_NETSIM: simulated network on split hops");
            Some(Sim {
                half_rtt: Duration::from_secs_f64(rtt / 2e3),
                bytes_per_s: mbps * 1e6 / 8.0,
                up: Mutex::new(None),
                down: Mutex::new(None),
            })
        })
        .as_ref()
    }

    impl Sim {
        fn cross(&self, link: &Mutex<Option<Instant>>, bytes: usize) -> Instant {
            let now = Instant::now();
            let mut free = link.lock().unwrap_or_else(|e| e.into_inner());
            let start = free.map_or(now, |f| f.max(now));
            let done = start + Duration::from_secs_f64(bytes as f64 / self.bytes_per_s);
            *free = Some(done);
            done
        }

        /// Wait until a stage-0 -> stage-1 message of `bytes` has crossed (and arrived, if `arrive`).
        pub async fn up(&self, bytes: usize, arrive: bool) {
            let t = self.cross(&self.up, bytes);
            wait_until(if arrive { t + self.half_rtt } else { t }).await;
        }

        /// Wait until a stage-1 -> stage-0 message of `bytes` has crossed and arrived.
        pub async fn down(&self, bytes: usize) {
            let t = self.cross(&self.down, bytes);
            wait_until(t + self.half_rtt).await;
        }
    }

    /// The tokio timer rounds up to whole milliseconds; sleep to 2 ms short, then spin (callers run on their
    /// own relay thread or once per prefill chunk).
    pub async fn wait_until(t: Instant) {
        let slack = Duration::from_millis(2);
        if t > Instant::now() + slack {
            tokio::time::sleep_until(t - slack).await;
        }
        while Instant::now() < t {
            std::hint::spin_loop();
        }
    }

}

/// AQD_SPLIT_TRACE=1: stage 0 logs its mean decode_rows sidecar time every 64 requests.
fn split_trace_stage0(elapsed: Duration) {
    use std::sync::atomic::AtomicU64;
    static SUM_US: AtomicU64 = AtomicU64::new(0);
    static COUNT: AtomicU64 = AtomicU64::new(0);
    if aqd_profile::dev_var("AQD_SPLIT_TRACE").map(|v| v != "1").unwrap_or(true) {
        return;
    }
    let sum = SUM_US.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed) + elapsed.as_micros() as u64;
    let n = COUNT.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 64 == 0 {
        info!(requests = n, stage0_sidecar_ms = sum as f64 / n as f64 / 1e3, "split stage 0 decode_rows");
    }
}

async fn handle_physical_downstream_mlx(
    _ctx: Arc<RwLock<WorkerContext>>,
    task: WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    control: Arc<ControlPlane>,
    mlx: Arc<MlxRuntime>,
    activation: Arc<ActivationEndpoint>,
    pending: Arc<Mutex<HashMap<Uuid, ActivationExpect>>>,
    started: std::time::Instant,
    prefill: u32,
    wire_auth: String,
    _chunk_size: u32,
    inflight: Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let max_tokens = task.envelope.max_tokens.max(1);
    let (frame_tx, mut frame_rx) = mpsc::channel::<ActivationFrame>(2);
    type DecodeReqTx = std::sync::mpsc::Sender<(Vec<u32>, u32, std::sync::mpsc::Sender<PrefillHandoff>)>;
    let (decode_ready_tx, decode_ready_rx) = std::sync::mpsc::channel::<DecodeReqTx>();
    let sampling = aqd_proto::SamplingParams::from_task(&task);
    let tools = aqd_proto::ToolCallParams::from_task(&task);
    let mlx_job = mlx.clone();
    let control_stream = control.clone();
    let runtime_handle = tokio::runtime::Handle::current();
    let job_key = job_id.to_string();
    let cancel_decode = Arc::clone(&cancel);
    let output_handle = inflight.spawn_blocking_joinable(
        move || -> Result<aqd_runtime_llama::GenerationOutput> {
            let mut seq_pos = 0u32;
            while let Some(frame) = frame_rx.blocking_recv() {
                job_was_cancelled(&cancel_decode)?;
                let done = frame.done;
                let handoff = PrefillHandoff::decode(&frame.payload)?;
                seq_pos = handoff.seq_len;
                mlx_job.ingest_prefill(&handoff, Some(&job_key))?;
                if done {
                    break;
                }
            }
            let decode_req_tx = decode_ready_rx
                .recv()
                .context("decode session was never handed to ingest worker")?;
            let mut output = aqd_runtime_llama::GenerationOutput::default();
            // One round per network round trip: stage 1 verifies the rows stage 0 returned, emits 1..k+1 tokens and
            // names the ids to send next (sampled token + MTP drafts; one id without an MTP head).
            let trace = aqd_profile::dev_var("AQD_SPLIT_TRACE").map(|v| v == "1").unwrap_or(false);
            let (mut t_round, mut t_wire, mut rounds) = (Duration::ZERO, Duration::ZERO, 0u32);
            let mut boundary: Option<PrefillHandoff> = None;
            // Everything streamed, kept for the final message: non-streamed responses take tool calls from it.
            let mut parsed = aqd_proto::ParsedAssistantMessage::default();
            loop {
                job_was_cancelled(&cancel_decode)?;
                let remaining = max_tokens.saturating_sub(output.tokens_sampled).max(1);
                let t0 = std::time::Instant::now();
                // Tools go with the first round only; stage 1 keeps the job's tool-call splitter.
                let round_tools = boundary.is_none().then_some(&tools);
                let round =
                    mlx_job.split_round(boundary.as_ref(), &sampling, remaining, Some(&job_key), round_tools)?;
                t_round += t0.elapsed();
                rounds += 1;
                let (text, reasoning, stop) = (round.text, round.reasoning, round.stop);
                if let Some(tool_calls) = round.tool_calls {
                    output.emitted_chunks += 1;
                    let delta = StreamDelta {
                        tool_calls: Some(tool_calls),
                        ..Default::default()
                    };
                    parsed.merge_stream_delta(&delta);
                    send_token_chunk_blocking(
                        &runtime_handle,
                        &control_stream,
                        token_chunk_from_delta(job_id, stage_index, delta),
                    )?;
                }
                if round.tokens.is_empty() && stop {
                    if !text.is_empty() {
                        let delta = StreamDelta {
                            content: Some(text),
                            ..Default::default()
                        };
                        parsed.merge_stream_delta(&delta);
                        send_token_chunk_blocking(
                            &runtime_handle,
                            &control_stream,
                            token_chunk_from_delta(job_id, stage_index, delta),
                        )?;
                    }
                    break;
                }
                output.tokens_sampled = output.tokens_sampled.saturating_add(round.tokens.len() as u32);
                if output.first_token_ms.is_none() {
                    output.first_token_ms = Some(started.elapsed().as_millis() as u64);
                }
                if !reasoning.is_empty() {
                    output.emitted_chunks += 1;
                    let delta = StreamDelta {
                        reasoning: Some(reasoning.clone()),
                        reasoning_content: Some(reasoning),
                        ..Default::default()
                    };
                    parsed.merge_stream_delta(&delta);
                    send_token_chunk_blocking(
                        &runtime_handle,
                        &control_stream,
                        token_chunk_from_delta(job_id, stage_index, delta),
                    )?;
                }
                if !text.is_empty() {
                    output.emitted_chunks += 1;
                    let delta = StreamDelta {
                        content: Some(text),
                        ..Default::default()
                    };
                    parsed.merge_stream_delta(&delta);
                    send_token_chunk_blocking(
                        &runtime_handle,
                        &control_stream,
                        token_chunk_from_delta(job_id, stage_index, delta),
                    )?;
                }
                if stop || output.tokens_sampled >= max_tokens || round.send.is_empty() {
                    break;
                }
                let t1 = std::time::Instant::now();
                let (tx, rx) = std::sync::mpsc::channel();
                decode_req_tx
                    .send((round.send, round.pos, tx))
                    .context("decode request channel")?;
                let rows = rx.recv().context("decode boundary response")?;
                seq_pos = rows.seq_len;
                boundary = Some(rows);
                t_wire += t1.elapsed();
            }
            if trace && rounds > 0 {
                info!(
                    rounds,
                    tokens = output.tokens_sampled,
                    seq_pos,
                    stage1_ms_per_round = t_round.as_secs_f64() * 1e3 / rounds as f64,
                    wire_and_stage0_ms_per_round =
                        t_wire.as_secs_f64() * 1e3 / rounds.saturating_sub(1).max(1) as f64,
                    "split decode rounds"
                );
            }
            // Only a reply with tool calls needs the parsed message (finish_reason "tool_calls"); without, the
            // coordinator assembles content and reasoning from the stream as before.
            if parsed.tool_calls.is_some() {
                aqd_proto::think_prefill::sanitize_parsed_message(&mut parsed);
                output.parsed = Some(parsed);
            }
            Ok(output)
        },
    )?;

    let recv_result: Result<()> = async {
        loop {
            let frame = activation
                .wait_for_activation(job_id, Duration::from_secs(120))
                .await
                .context("timed out waiting for upstream activation")?;
            if !wire_auth.is_empty() && frame.wire_auth != wire_auth {
                anyhow::bail!("activation wire_auth rejected");
            }
            let done = frame.done;
            frame_tx
                .send(frame)
                .await
                .context("downstream ingest channel closed")?;
            if done {
                break;
            }
        }
        Ok(())
    }
    .await;
    drop(frame_tx);
    clear_pending_activation(&pending, &activation, job_id).await;
    recv_result?;

    let from_stage = stage_index.saturating_sub(1);
    let decode_session = activation
        .wait_for_decode_session(job_id, Duration::from_secs(120))
        .await
        .context("timed out waiting for upstream decode session")?;
    let (decode_req_tx, decode_req_rx) =
        std::sync::mpsc::channel::<(Vec<u32>, u32, std::sync::mpsc::Sender<PrefillHandoff>)>();
    let activation_send = activation.clone();
    let wire_auth_bg = wire_auth.clone();
    let decode_session = Arc::new(decode_session);
    let handle = tokio::runtime::Handle::current();
    let relay = std::thread::spawn(move || {
        while let Ok((tokens, pos, reply)) = decode_req_rx.recv() {
            let result = handle.block_on(async {
                let request = build_decode_rows_frame(
                    job_id,
                    stage_index,
                    from_stage,
                    &tokens,
                    pos,
                    &wire_auth_bg,
                    String::new(),
                );
                if let Some(sim) = netsim::get() {
                    sim.down(request.payload.len() + 128).await;
                }
                let resp = activation_send
                    .decode_session_roundtrip(decode_session.as_ref(), &request)
                    .await?;
                if let Some(sim) = netsim::get() {
                    sim.up(resp.payload.len() + 128, true).await;
                }
                PrefillHandoff::decode(&resp.payload)
            });
            match result {
                Ok(boundary) => {
                    let _ = reply.send(boundary);
                }
                Err(err) => {
                    warn!(%err, "mlx decode relay failed");
                    break;
                }
            }
        }
    });
    if decode_ready_tx.send(decode_req_tx).is_err() {
        let _ = relay.join();
        anyhow::bail!("mlx downstream decode worker exited before decode session was ready");
    }

    let output = output_handle.await??;
    let _ = relay.join();
    report_stage_complete(
        &control,
        job_id,
        stage_index,
        worker_id,
        if output.prompt_tokens > 0 {
            output.prompt_tokens
        } else {
            prefill
        },
        output.completion_tokens(),
        0,
        started.elapsed().as_millis() as u64,
        output.first_token_ms,
    )
    .await?;
    control
        .send_token_chunk(done_token_chunk(job_id, stage_index, &output))
        .await?;
    Ok(())
}

async fn handle_physical_upstream(
    ctx: Arc<RwLock<WorkerContext>>,
    task: WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    control: Arc<ControlPlane>,
    runtime: Arc<StageRuntime>,
    activation: Arc<ActivationEndpoint>,
    started: std::time::Instant,
    prefill: u32,
    wire_auth: String,
    chunk_size: u32,
    inflight: Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let downstream = task
        .wire
        .as_ref()
        .and_then(|w| w.downstream_addr.clone())
        .context("physical upstream missing downstream_addr")?;
    let to_stage = stage_index + 1;
    let model_path = runtime.model_path();
    match gguf_has_output_norm(model_path) {
        Ok(true) => warn!(
            path = %model_path.display(),
            %job_id,
            "upstream shard has output_norm; re-split so stage 0 omits output_norm"
        ),
        Ok(false) => debug!(
            path = %model_path.display(),
            %job_id,
            "upstream shard output_norm check OK"
        ),
        Err(err) => warn!(
            %err,
            path = %model_path.display(),
            %job_id,
            "upstream shard output_norm check failed"
        ),
    }
    let engine = runtime
        .shared_engine()
        .context("physical upstream requires loaded engine")?;
    // Batched split stage: session-less requests share one multi-sequence context (decode rows of concurrent jobs
    // run as one batch). Session-scoped requests keep their own context (the stage KV cache is per context).
    let batcher = SessionCache::task_cache_scope(&task)
        .is_none()
        .then(|| runtime.split_batcher(aqd_runtime_llama::StageRole::Upstream))
        .flatten();
    let upstream = Arc::new(match batcher {
        Some(b) => {
            let reserve = prefill as usize + task.envelope.max_tokens as usize + 2;
            let seq = tokio::task::spawn_blocking(move || b.open(reserve, None))
                .await
                .context("split batch open join")??;
            UpstreamJobHandle::shared(seq)
        }
        None => UpstreamJobHandle::spawn(engine)?,
    });
    ctx.read()
        .await
        .upstream_jobs
        .lock()
        .await
        .insert(job_id, upstream.clone());

    let _messages = task.messages.clone();
    let session_cache = ctx.read().await.session_cache.clone();
    let progress_tx =
        spawn_prefill_progress_forwarder(control.clone(), job_id, stage_index, inflight.clone());
    // One outbound Iroh session carries streamed prefill chunks, keepalives, and
    // the decode-channel handshake — avoids per-chunk dials / PTO races.
    let session =
        open_activation_session_with_retry(&activation, &downstream, job_id, &inflight).await?;
    let session = Arc::new(tokio::sync::Mutex::new(Some(session)));
    let activation_keepalive = spawn_activation_prefill_keepalive(
        session.clone(),
        job_id,
        stage_index,
        to_stage,
        wire_auth.clone(),
        &inflight,
    )?;

    let (handoff_tx, handoff_rx) = std::sync::mpsc::sync_channel::<PrefillHandoff>(2);
    let (async_handoff_tx, mut async_handoff_rx) = mpsc::unbounded_channel::<PrefillHandoff>();
    std::thread::spawn(move || {
        while let Ok(handoff) = handoff_rx.recv() {
            if async_handoff_tx.send(handoff).is_err() {
                break;
            }
        }
    });

    let prefill_job = inflight.spawn_blocking_joinable({
        let upstream = upstream.clone();
        let runtime = runtime.clone();
        let messages = task.messages.clone();
        let reasoning = aqd_proto::ReasoningOptions::from_task(&task);
        let tools = aqd_proto::ToolCallParams::from_task(&task);
        let task_for_cache = task.clone();
        let progress_tx = progress_tx.clone();
        move || -> Result<_> {
            let engine = runtime.engine().context("engine")?;
            let tokens = engine.tokenize_messages(&messages, &reasoning, &tools)?;
            let token_ids: Vec<u32> = tokens.iter().map(|t| t.0 as u32).collect();
            let cached = session_cache.lookup_stage(
                &engine.model_id,
                &task_for_cache,
                task_for_cache.stage_index,
                &token_ids,
            );
            let downstream_cached_prefix = task_for_cache
                .wire
                .as_ref()
                .map(|w| w.downstream_cached_prefix as usize)
                .unwrap_or(0);
            // GGUF stages decode each prefill chunk as one batch: the gateway's 64-token chunks would re-read the
            // stage's weights every 64 tokens. The `split_prefill_chunk` setting (never below the gateway's value).
            let gguf_chunk = aqd_profile::value::<u32>("split_prefill_chunk")
                .expect("split_prefill_chunk has a GGUF default")
                .max(chunk_size)
                .max(1);
            export_upstream_prefill_streaming(
                &upstream,
                &tokens,
                gguf_chunk,
                cached,
                downstream_cached_prefix,
                handoff_tx,
                Some(progress_tx),
            )?;
            Ok((tokens, engine.model_id.clone()))
        }
    })?;

    let listen_addr = activation.advertise_token()?;
    let mut bytes_out = 0u64;
    let mut chunks = 0usize;
    let mut cancelled = false;
    while let Some(handoff) = async_handoff_rx.recv().await {
        if cancel.load(Ordering::SeqCst) {
            cancelled = true;
            break;
        }
        let done = handoff.is_prefill_final();
        let frame = handoff_to_frame(
            &handoff,
            job_id,
            stage_index,
            to_stage,
            done,
            &wire_auth,
            None,
            Some(listen_addr.clone()),
        );
        bytes_out += frame.payload.len() as u64;
        if let Some(sim) = netsim::get() {
            // chunks queue on the uplink; the first also pays the one-way latency (later ones pipeline behind it)
            if chunks == 0 {
                netsim::wait_until(tokio::time::Instant::now() + sim.half_rtt).await;
            }
            sim.up(frame.payload.len() + 128, false).await;
        }
        send_activation_frame_with_retry(
            &activation,
            &downstream,
            &session,
            &frame,
            job_id,
            chunks,
            &inflight,
        )
        .await?;
        chunks += 1;
    }
    if cancelled {
        drop(async_handoff_rx);
        let _ = prefill_job.await;
        anyhow::bail!("job cancelled");
    }
    let (prompt_tokens, model_id) = prefill_job.await??;
    activation_keepalive.stop().await;

    info!(%job_id, stage_index, chunks, "sent chunked prefill to downstream");

    // Snapshot KV for the local session cache before decode mutates the context.
    // Keepalives refresh job activity while state_save can stall for long prompts.
    {
        let prompt_total = prompt_tokens.len() as u32;
        let _keepalive = spawn_prefill_activity_keepalive(
            control.clone(),
            job_id,
            stage_index,
            prompt_total,
            prompt_total,
            &inflight,
        );
        let session_cache = ctx.read().await.session_cache.clone();
        let task_for_cache = task.clone();
        let upstream = upstream.clone();
        match inflight
            .spawn_blocking(move || -> Result<()> {
                let kv_state = export_upstream_session_state(&upstream, &prompt_tokens)?;
                session_cache.store_stage(
                    &model_id,
                    &task_for_cache,
                    task_for_cache.stage_index,
                    &prompt_tokens,
                    kv_state,
                );
                Ok(())
            })
            .await
        {
            Ok(Ok(())) => {}
            Ok(Err(err)) | Err(err) => {
                warn!(%err, %job_id, "session cache export failed; continuing without store");
            }
        }
    }

    let wire_auth_decode = wire_auth.clone();
    let upstream_decode = upstream.clone();
    let ctx_decode = ctx.clone();
    let inflight_decode = inflight.clone();
    let session_for_decode = session.clone();
    inflight_decode.clone().spawn(async move {
        let handshake =
            build_decode_channel_frame(job_id, stage_index, to_stage, &wire_auth_decode);
        let owned = {
            let mut guard = session_for_decode.lock().await;
            guard.take()
        };
        let Some(owned) = owned else {
            warn!(%job_id, "activation session missing; cannot open decode session");
            return;
        };
        match owned.into_decode_session(&handshake).await {
            Ok(session) => {
                let upstream = upstream_decode.clone();
                let inflight_session = inflight_decode.clone();
                let serve = ActivationEndpoint::serve_decode_session(session, move |frame| {
                    let upstream = upstream.clone();
                    let inflight_boundary = inflight_session.clone();
                    async move {
                        let handoff = PrefillHandoff::decode(&frame.payload)?;
                        if !handoff.is_decode_request() {
                            anyhow::bail!("expected decode request on decode session");
                        }
                        // one id, or the sampled token plus MTP drafts (several rows back)
                        let tokens = handoff.prompt_tokens.clone();
                        anyhow::ensure!(!tokens.is_empty(), "decode request missing token id");
                        debug!(
                            %job_id,
                            token_id = tokens[0],
                            rows = tokens.len(),
                            pos = handoff.chunk_start,
                            "upstream decode request"
                        );
                        let pos = handoff.chunk_start as i32;
                        let boundary = inflight_boundary
                            .spawn_blocking(move || upstream.decode_boundary_rows(&tokens, pos))
                            .await
                            .context("decode boundary join")??;
                        Ok(handoff_to_frame(
                            &boundary,
                            frame.job_id,
                            frame.to_stage,
                            frame.from_stage,
                            false,
                            &frame.wire_auth,
                            None,
                            None,
                        ))
                    }
                });
                if let Err(err) = serve.await {
                    warn!(%err, %job_id, "upstream decode session ended");
                }
            }
            Err(err) => warn!(%err, %job_id, "failed to promote activation session to decode"),
        }
        ctx_decode
            .read()
            .await
            .upstream_jobs
            .lock()
            .await
            .remove(&job_id);
    });

    report_stage_complete(
        &control,
        job_id,
        stage_index,
        worker_id,
        prefill,
        0,
        bytes_out,
        started.elapsed().as_millis() as u64,
        None,
    )
    .await?;
    Ok(())
}

async fn handle_physical_downstream(
    ctx: Arc<RwLock<WorkerContext>>,
    task: WorkerTask,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    control: Arc<ControlPlane>,
    runtime: Arc<StageRuntime>,
    activation: Arc<ActivationEndpoint>,
    pending: Arc<Mutex<HashMap<Uuid, ActivationExpect>>>,
    started: std::time::Instant,
    prefill: u32,
    wire_auth: String,
    _chunk_size: u32,
    inflight: Arc<inflight::InflightTracker>,
    cancel: Arc<AtomicBool>,
) -> Result<()> {
    let reasoning = ReasoningOptions::from_task(&task);
    let tools = aqd_proto::ToolCallParams::from_task(&task);
    let prompt_total = runtime
        .engine()
        .context("downstream engine")?
        .tokenize_messages(&task.messages, &reasoning, &tools)
        .map(|tokens| tokens.len() as u32)
        .unwrap_or(prefill);

    let max_tokens = {
        let engine = runtime.engine().context("downstream engine")?;
        let prompt_len = engine
            .tokenize_messages(&task.messages, &reasoning, &tools)
            .map(|tokens| tokens.len())
            .unwrap_or(0);
        clamp_max_tokens(engine.n_ctx(), prompt_len, task.envelope.max_tokens)
    };
    let from_stage = stage_index.saturating_sub(1);

    // Ingest each streamed activation as it arrives so stage 1 overlaps with
    // stage 0's remaining prefill chunks (and later KV export / decode open).
    let (frame_tx, mut frame_rx) = mpsc::channel::<ActivationFrame>(2);
    type DecodeReqTx = std::sync::mpsc::Sender<(Vec<u32>, u32, std::sync::mpsc::Sender<PrefillHandoff>)>;
    let (decode_ready_tx, decode_ready_rx) = std::sync::mpsc::channel::<DecodeReqTx>();

    // Cover silent gaps until the first streamed token (KV export, decode open,
    // context open + ingest of early chunks).
    let mut pre_token_keepalive = Some(spawn_prefill_activity_keepalive(
        control.clone(),
        job_id,
        stage_index,
        prompt_total,
        prompt_total,
        &inflight,
    ));

    debug!(%job_id, max_tokens, "downstream opening inference context");
    let control_stream = control.clone();
    let runtime_handle = tokio::runtime::Handle::current();
    let keepalive = std::sync::Arc::new(std::sync::Mutex::new(pre_token_keepalive.take()));
    let first_token_ms = std::sync::Arc::new(std::sync::Mutex::new(None::<u64>));
    let first_token_ms_blocking = first_token_ms.clone();
    let keepalive_blocking = keepalive.clone();
    let session_cache = ctx.read().await.session_cache.clone();
    let task_for_cache = task.clone();
    let progress_tx =
        spawn_prefill_progress_forwarder(control.clone(), job_id, stage_index, inflight.clone());
    let stream_job_id = job_id;
    let stream_stage = stage_index;
    let cancel_decode = Arc::clone(&cancel);
    let (settled_tx, mut settled_rx) =
        tokio::sync::oneshot::channel::<aqd_runtime_llama::GenerationOutput>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let mut output_handle = inflight.spawn_blocking_joinable({
        let mut settled_tx = Some(settled_tx);
        let mut release_rx = Some(release_rx);
        let progress_tx = progress_tx.clone();
        move || -> Result<aqd_runtime_llama::GenerationOutput> {
            let engine = runtime.engine().context("downstream engine")?;
            let reasoning = aqd_proto::ReasoningOptions::from_task(&task_for_cache);
            let tools = aqd_proto::ToolCallParams::from_task(&task_for_cache);
            let (prompt_tokens, mut parsed_gen, _) = ParsedGeneration::from_model(
                engine.model(),
                &task_for_cache.messages,
                &reasoning,
                &tools,
            )?;
            let token_ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
            let cached = session_cache.lookup_stage(
                &engine.model_id,
                &task_for_cache,
                task_for_cache.stage_index,
                &token_ids,
            );
            let sampling = aqd_proto::SamplingParams::from_task(&task_for_cache);
            let shared = (cached.is_none() && SessionCache::task_cache_scope(&task_for_cache).is_none())
                .then(|| runtime.split_batcher(aqd_runtime_llama::StageRole::Downstream))
                .flatten();
            let mut job = match shared {
                Some(b) => {
                    let reserve = prompt_tokens.len() + max_tokens as usize + 2;
                    PhysicalDownstreamJob::open_shared(engine, max_tokens, b.open(reserve, Some(sampling))?)
                }
                None => PhysicalDownstreamJob::open_with_cache(engine, max_tokens, cached.as_ref(), &sampling)?,
            };

            let mut frames = 0usize;
            let mut payload_bytes = 0usize;
            while let Some(frame) = frame_rx.blocking_recv() {
                job_was_cancelled(&cancel_decode)?;
                frames += 1;
                payload_bytes += frame.payload.len();
                let done = frame.done;
                job.ingest_prefill_frame(&frame)?;
                if let Ok(handoff) = PrefillHandoff::decode(&frame.payload) {
                    let tokens_prefilled = handoff.chunk_start + handoff.chunk_len;
                    let _ = progress_tx.send((tokens_prefilled, prompt_total));
                }
                if done {
                    break;
                }
            }
            info!(
                %job_id,
                prefill_frames = frames,
                payload_bytes,
                "downstream ingested streamed prefill"
            );

            // Snapshot KV at the prefill boundary, before decode mutates the context.
            // A post-decode snapshot still lists the prompt tokens but keeps generated
            // slots, so turn 2+ suffix inject hits `n_tokens == 0`.
            if let Ok(kv_state) = job.export_session_state(&prompt_tokens) {
                session_cache.store_stage(
                    &engine.model_id,
                    &task_for_cache,
                    task_for_cache.stage_index,
                    &prompt_tokens,
                    kv_state,
                );
            }

            let decode_req_tx = decode_ready_rx
                .recv()
                .context("decode session was never handed to ingest worker")?;
            let mut output = {
                job.run_with_upstream_and_callback(
                    |tokens: &[u32], pos| {
                        debug!(token_id = tokens[0], rows = tokens.len(), pos, "downstream decode request");
                        let (tx, rx) = std::sync::mpsc::channel();
                        decode_req_tx
                            .send((tokens.to_vec(), pos, tx))
                            .context("decode request channel")?;
                        Ok(rx.recv().context("decode boundary response")?)
                    },
                    Some(|piece: &str| {
                        job_was_cancelled(&cancel_decode)?;
                        if let Ok(mut slot) = first_token_ms_blocking.lock() {
                            if slot.is_none() {
                                *slot = Some(started.elapsed().as_millis() as u64);
                            }
                        }
                        // Stop prefill keepalives once tokens are on the wire.
                        if let Ok(mut slot) = keepalive_blocking.lock() {
                            slot.take();
                        }
                        // Send immediately from this blocking thread so the gateway
                        // sees each sample before the next upstream round-trip.
                        let mut on_delta = |delta: StreamDelta| {
                            send_token_chunk_blocking(
                                &runtime_handle,
                                &control_stream,
                                token_chunk_from_delta(stream_job_id, stream_stage, delta),
                            )
                        };
                        let mut on_delta_opt: Option<&mut dyn FnMut(StreamDelta) -> Result<()>> =
                            Some(&mut on_delta);
                        parsed_gen.push_piece(piece, &mut on_delta_opt, &mut None)
                    }),
                )?
            };
            output.parsed = Some(parsed_gen.finish(&mut None, &mut None)?);
            if let Some(tx) = settled_tx.take() {
                let _ = tx.send(output.clone());
            }
            if let Some(rx) = release_rx.take() {
                let _ = rx.recv();
            }
            Ok(output)
        }
    })?;

    let recv_result: Result<()> = async {
        loop {
            let frame = activation
                .wait_for_activation(job_id, Duration::from_secs(120))
                .await
                .context("timed out waiting for prefill activation chunk")?;
            if frame.job_id != job_id {
                anyhow::bail!("prefill activation job_id mismatch");
            }
            if !wire_auth.is_empty() && frame.wire_auth != wire_auth {
                anyhow::bail!("prefill activation wire_auth rejected");
            }
            if let Ok(handoff) = PrefillHandoff::decode(&frame.payload) {
                let tokens_prefilled = handoff.chunk_start + handoff.chunk_len;
                let progress = PrefillProgress {
                    job_id,
                    stage_index,
                    tokens_prefilled,
                    prompt_tokens_total: Some(prompt_total),
                };
                let _ = control.send_prefill_progress(progress).await;
            }
            let done = frame.done;
            frame_tx
                .send(frame)
                .await
                .context("downstream ingest channel closed")?;
            if done {
                break;
            }
        }
        Ok(())
    }
    .await;
    drop(frame_tx);
    clear_pending_activation(&pending, &activation, job_id).await;
    if let Err(err) = recv_result {
        // Ingest worker drop is what closes this channel; prefer that error
        // (e.g. `inject boundary ... n_tokens == 0`) over the send failure.
        return Err(match output_handle.await {
            Ok(Err(ingest_err)) => ingest_err,
            Ok(Ok(_)) => err,
            Err(join_err) => err.context(join_err),
        });
    }

    let decode_session = activation
        .wait_for_decode_session(job_id, Duration::from_secs(120))
        .await
        .context("timed out waiting for upstream decode session")?;
    debug!(%job_id, "decode session ready for cooperative decode");

    let (decode_req_tx, decode_req_rx) =
        std::sync::mpsc::channel::<(Vec<u32>, u32, std::sync::mpsc::Sender<PrefillHandoff>)>();
    let activation_send = activation.clone();
    let wire_auth_bg = wire_auth.clone();
    let decode_session = Arc::new(decode_session);
    let handle = tokio::runtime::Handle::current();
    let relay = std::thread::spawn(move || {
        while let Ok((tokens, pos, reply)) = decode_req_rx.recv() {
            let result = handle.block_on(async {
                let request = build_decode_rows_frame(
                    job_id,
                    stage_index,
                    from_stage,
                    &tokens,
                    pos,
                    &wire_auth_bg,
                    String::new(),
                );
                if let Some(sim) = netsim::get() {
                    sim.down(request.payload.len() + 128).await;
                }
                let resp = activation_send
                    .decode_session_roundtrip(decode_session.as_ref(), &request)
                    .await?;
                if resp.job_id != job_id {
                    anyhow::bail!("decode response job_id mismatch");
                }
                if let Some(sim) = netsim::get() {
                    sim.up(resp.payload.len() + 128, true).await;
                }
                PrefillHandoff::decode(&resp.payload)
            });
            match result {
                Ok(boundary) => {
                    let _ = reply.send(boundary);
                }
                Err(err) => {
                    warn!(%err, "decode relay failed");
                    break;
                }
            }
        }
    });

    if decode_ready_tx.send(decode_req_tx).is_err() {
        let _ = relay.join();
        return Err(match output_handle.await {
            Ok(Err(ingest_err)) => ingest_err,
            _ => anyhow::anyhow!("downstream decode worker exited before decode session was ready"),
        });
    }

    let early = tokio::select! {
        joined = &mut output_handle => Err(joined),
        settled = &mut settled_rx => Ok(settled),
    };
    let mut output_handle = Some(output_handle);
    let (output, release_before_join) = match early {
        Ok(Ok(output)) => (output, true),
        // the job thread finished first (e.g. cancelled): its handle already completed, never poll it again
        Err(joined) => {
            output_handle = None;
            let output = match joined {
                Ok(Ok(output)) => output,
                Ok(Err(err)) => return Err(err),
                Err(err) if err.is_cancelled() => anyhow::bail!("worker shutting down"),
                Err(err) => return Err(err.into()),
            };
            (output, false)
        }
        Ok(Err(_)) => {
            let output = match output_handle.take().expect("join handle").await {
                Ok(Ok(output)) => output,
                Ok(Err(err)) => return Err(err),
                Err(err) if err.is_cancelled() => anyhow::bail!("worker shutting down"),
                Err(err) => return Err(err.into()),
            };
            (output, false)
        }
    };
    if let Ok(mut slot) = keepalive.lock() {
        slot.take();
    }

    info!(%job_id, tokens = output.completion_tokens(), "downstream finished decode");
    report_stage_complete(
        &control,
        job_id,
        stage_index,
        worker_id,
        if output.prompt_tokens > 0 {
            output.prompt_tokens
        } else {
            prefill
        },
        output.completion_tokens(),
        0,
        started.elapsed().as_millis() as u64,
        first_token_ms.lock().ok().and_then(|v| *v),
    )
    .await?;
    control
        .send_token_chunk(done_token_chunk(job_id, stage_index, &output))
        .await?;
    if release_before_join {
        let _ = release_tx.send(());
        if let Some(handle) = output_handle.take() {
            let _ = handle.await;
        }
    }
    let _ = relay.join();
    Ok(())
}

fn estimate_prefill_tokens(messages: &[ChatMessage]) -> u32 {
    let chars: usize = messages.iter().map(|m| m.content_len()).sum();
    (chars / 4).max(1) as u32
}

/// Local session-cache coverage for this stage's prompt, reported on StageReady so
/// upstream only skips wire prefill through a prefix downstream can actually use.
async fn local_stage_cached_prefix(
    ctx: Arc<RwLock<WorkerContext>>,
    runtime: &Arc<StageRuntime>,
    task: &WorkerTask,
) -> u32 {
    let Some(engine) = runtime.engine() else {
        return 0;
    };
    let reasoning = ReasoningOptions::from_task(task);
    let tools = aqd_proto::ToolCallParams::from_task(task);
    let Ok(tokens) = engine.tokenize_messages(&task.messages, &reasoning, &tools) else {
        return 0;
    };
    let token_ids: Vec<u32> = tokens.iter().map(|t| t.0 as u32).collect();
    let session_cache = ctx.read().await.session_cache.clone();
    session_cache
        .lookup_stage(&engine.model_id, task, task.stage_index, &token_ids)
        .map(|hit| hit.prompt_tokens.len() as u32)
        .unwrap_or(0)
}

async fn report_stage_complete(
    control: &Arc<ControlPlane>,
    job_id: Uuid,
    stage_index: u32,
    worker_id: Uuid,
    prefill_tokens_equiv: u32,
    decode_tokens: u32,
    activation_bytes_out: u64,
    wall_ms: u64,
    ttft_ms: Option<u64>,
) -> Result<()> {
    control
        .send_stage_complete(StageComplete {
            job_id,
            stage_index,
            worker_id,
            prefill_tokens_equiv,
            decode_tokens,
            activation_bytes_out,
            wall_ms,
            ttft_ms,
            signature: String::new(),
        })
        .await
}

/// Caps how hard we hit `/v1/enroll` after gateway restart / dial failure.
const REENROLL_GIVE_UP: Duration = Duration::from_secs(10 * 60);
const REENROLL_BACKOFF_BASE: Duration = Duration::from_secs(5);
const REENROLL_BACKOFF_MAX: Duration = Duration::from_secs(60);

#[derive(Default)]
struct ReenrollBudget {
    failing_since: Option<Instant>,
    next_attempt_at: Option<Instant>,
    failures: u32,
    exhausted: bool,
    warned_exhausted: bool,
}

enum ReenrollGate {
    Proceed,
    Skip,
    Exhausted,
}

impl ReenrollBudget {
    fn before_attempt(&mut self) -> ReenrollGate {
        if self.exhausted {
            return ReenrollGate::Exhausted;
        }
        if self.next_attempt_at.is_some_and(|at| Instant::now() < at) {
            return ReenrollGate::Skip;
        }
        ReenrollGate::Proceed
    }

    fn on_success(&mut self) {
        *self = Self::default();
    }

    fn on_failure(&mut self) -> bool {
        let now = Instant::now();
        let start = *self.failing_since.get_or_insert(now);
        self.failures = self.failures.saturating_add(1);
        if now.duration_since(start) >= REENROLL_GIVE_UP {
            self.exhausted = true;
            return true;
        }
        let shift = self.failures.saturating_sub(1).min(4);
        let backoff = REENROLL_BACKOFF_BASE
            .saturating_mul(1u32 << shift)
            .min(REENROLL_BACKOFF_MAX);
        self.next_attempt_at = Some(now + backoff);
        false
    }
}

/// Shared re-enroll for dial-failure and `ReenrollRequired`.
///
/// Returns `Ok(None)` when skipped (backoff) or exhausted (caller should mint+restart).
/// Sets `health.enrolled = false` on failure/exhaust so the app that started the worker can refresh the token.
async fn attempt_reenroll(
    budget: &Mutex<ReenrollBudget>,
    health: Option<&health::WorkerHealthState>,
    gateway: &str,
    enroll_token: &str,
    worker_keys: &WorkerKeys,
    iroh_endpoint_id: &str,
    pipeline_stage: Option<u32>,
    kv_cache_dtype: KvCacheDtype,
) -> Result<Option<EnrollmentResponse>> {
    let mut budget = budget.lock().await;
    match budget.before_attempt() {
        ReenrollGate::Skip => {
            debug!("re-enroll skipped (backoff)");
            return Ok(None);
        }
        ReenrollGate::Exhausted => {
            if !budget.warned_exhausted {
                warn!(
                    "re-enroll gave up after {}s; mint a fresh enroll token and restart",
                    REENROLL_GIVE_UP.as_secs()
                );
                budget.warned_exhausted = true;
            }
            if let Some(h) = health {
                h.set_enrolled(false).await;
            }
            return Ok(None);
        }
        ReenrollGate::Proceed => {}
    }

    match enroll_with_gateway(
        gateway,
        enroll_token,
        worker_keys,
        iroh_endpoint_id,
        pipeline_stage,
        kv_cache_dtype,
    )
    .await
    {
        Ok(enroll) => {
            budget.on_success();
            if let Some(h) = health {
                h.set_enrolled(true).await;
            }
            Ok(Some(enroll))
        }
        Err(err) => {
            let exhausted = budget.on_failure();
            if let Some(h) = health {
                h.set_enrolled(false).await;
            }
            if exhausted {
                if !budget.warned_exhausted {
                    warn!(
                        %err,
                        "re-enroll failed; giving up after {}s (mint a fresh token and restart)",
                        REENROLL_GIVE_UP.as_secs()
                    );
                    budget.warned_exhausted = true;
                }
            } else {
                warn!(%err, "re-enroll failed");
            }
            Err(err)
        }
    }
}

#[cfg(test)]
mod reenroll_budget_tests {
    use super::*;

    #[test]
    fn backs_off_then_exhausts_after_give_up_window() {
        let mut b = ReenrollBudget::default();
        assert!(matches!(b.before_attempt(), ReenrollGate::Proceed));
        assert!(!b.on_failure());
        assert!(matches!(b.before_attempt(), ReenrollGate::Skip));

        b.next_attempt_at = Some(Instant::now() - Duration::from_secs(1));
        assert!(matches!(b.before_attempt(), ReenrollGate::Proceed));

        b.failing_since = Some(Instant::now() - REENROLL_GIVE_UP - Duration::from_secs(1));
        assert!(b.on_failure());
        assert!(matches!(b.before_attempt(), ReenrollGate::Exhausted));
    }

    #[test]
    fn success_resets_budget() {
        let mut b = ReenrollBudget::default();
        let _ = b.on_failure();
        b.on_success();
        assert!(matches!(b.before_attempt(), ReenrollGate::Proceed));
        assert!(!b.exhausted);
        assert_eq!(b.failures, 0);
    }
}

#[cfg(test)]
mod loopback_gateway_tests {
    use super::{
        gateway_host_is_private_lan, gateway_url_is_loopback, join_wants_network,
        resolve_worker_iroh_bind, rewrite_control_addr_for_gateway, validate_join_destinations,
        WorkerConfig,
    };
    use aqd_stage_wire::IrohBind;

    #[test]
    fn detects_loopback_gateway_urls() {
        assert!(gateway_url_is_loopback("http://127.0.0.1:3716"));
        assert!(gateway_url_is_loopback("http://localhost:8080"));
        assert!(gateway_url_is_loopback("http://[::1]:8080"));
        assert!(gateway_url_is_loopback("http://127.0.0.1"));
        assert!(!gateway_url_is_loopback("https://gateway.example.com"));
        assert!(!gateway_url_is_loopback("http://192.168.1.10:8080"));
    }

    #[test]
    fn detects_private_lan_gateway_urls() {
        assert!(gateway_host_is_private_lan("http://192.168.1.10:8080"));
        assert!(gateway_host_is_private_lan("http://10.0.0.5:3716"));
        assert!(gateway_host_is_private_lan("http://172.16.0.2:8080"));
        assert!(gateway_host_is_private_lan("http://169.254.1.1:8080"));
        assert!(!gateway_host_is_private_lan("http://127.0.0.1:8080"));
        assert!(!gateway_host_is_private_lan(
            "https://gateway.example.com"
        ));
        assert!(!gateway_host_is_private_lan("http://8.8.8.8:8080"));
        // Hostname invites are not parsed as LAN — joiners would fall back to Relays.
        assert!(!gateway_host_is_private_lan("http://macbook.local:3716"));
        assert!(!gateway_host_is_private_lan("http://hub.lan:8080"));
    }

    #[test]
    fn resolve_iroh_bind_from_gateway_url() {
        assert_eq!(
            resolve_worker_iroh_bind("http://127.0.0.1:3716", None),
            IrohBind::Loopback
        );
        assert_eq!(
            resolve_worker_iroh_bind("http://192.168.1.10:8080", None),
            IrohBind::Lan
        );
        assert_eq!(
            resolve_worker_iroh_bind("https://gateway.example.com", None),
            IrohBind::Relays
        );
        assert_eq!(
            resolve_worker_iroh_bind("http://192.168.1.10:8080", Some(true)),
            IrohBind::Relays
        );
        assert_eq!(
            resolve_worker_iroh_bind("http://192.168.1.10:8080", Some(false)),
            IrohBind::Lan
        );
        assert_eq!(
            resolve_worker_iroh_bind("https://gateway.example.com", Some(false)),
            IrohBind::Loopback
        );
        assert_eq!(
            resolve_worker_iroh_bind("http://127.0.0.1:3716", Some(false)),
            IrohBind::Loopback
        );
        assert_eq!(
            resolve_worker_iroh_bind("http://macbook.local:3716", None),
            IrohBind::Relays,
            "mDNS / DNS hostnames must not silently select Lan"
        );
    }

    #[test]
    fn rewrite_skips_public_gateway_host() {
        let token = "iroh:not-a-real-token";
        let rewritten = rewrite_control_addr_for_gateway(token, "http://8.8.8.8:3716");
        assert_eq!(rewritten, token);
    }

    #[test]
    fn rewrite_loopback_control_addr_to_private_gateway() {
        use aqd_stage_wire::encode_endpoint_addr;
        use iroh::{EndpointAddr, SecretKey, TransportAddr};

        let secret = SecretKey::generate();
        let mut addr = EndpointAddr::from(secret.public());
        addr.addrs
            .insert(TransportAddr::Ip("127.0.0.1:52889".parse().unwrap()));
        let token = encode_endpoint_addr(&addr).unwrap();
        let rewritten = rewrite_control_addr_for_gateway(&token, "http://192.168.1.20:3716");
        assert_ne!(rewritten, token);
        let back = aqd_stage_wire::decode_endpoint_addr(&rewritten).unwrap();
        let ips: Vec<_> = back.ip_addrs().copied().collect();
        assert_eq!(ips, vec!["192.168.1.20:52889".parse().unwrap()]);
    }

    #[test]
    fn local_listen_alone_is_a_valid_join() {
        let mut config = WorkerConfig::default();
        config.gateway_url.clear();
        config.enroll_token.clear();
        config.local_listen = Some("127.0.0.1:3716".into());
        config.model_path = Some("/tmp/model.gguf".into());
        assert!(validate_join_destinations(&config).is_ok());
        assert!(!join_wants_network(&config));
    }

    #[test]
    fn network_join_requires_both_url_and_token() {
        let mut config = WorkerConfig::default();
        config.gateway_url = "https://gateway.example.com".into();
        config.enroll_token.clear();
        config.local_listen = Some("127.0.0.1:3716".into());
        assert!(validate_join_destinations(&config).is_err());
    }

    #[test]
    fn local_listen_rejects_split_stage() {
        let mut config = WorkerConfig::default();
        config.gateway_url.clear();
        config.enroll_token.clear();
        config.local_listen = Some("127.0.0.1:3716".into());
        config.stage_index = Some(0);
        assert!(validate_join_destinations(&config).is_err());
    }
}

async fn enroll_with_gateway(
    gateway: &str,
    enroll_token: &str,
    worker_keys: &WorkerKeys,
    iroh_endpoint_id: &str,
    pipeline_stage: Option<u32>,
    kv_cache_dtype: KvCacheDtype,
) -> Result<EnrollmentResponse> {
    let enroll: EnrollmentResponse = http_post(
        &format!("{}/v1/enroll", gateway.trim_end_matches('/')),
        &EnrollmentRequest {
            token: enroll_token.to_string(),
            hostname: local_hostname(),
            worker_public_key: worker_keys.public_key_b64(),
            iroh_endpoint_id: iroh_endpoint_id.to_string(),
            pipeline_stage,
            cache_type: Some(kv_cache_dtype.to_string()),
        },
    )
    .await
    .context("enroll with gateway")?;

    if enroll.worker_id != worker_keys.worker_id() {
        anyhow::bail!(
            "gateway worker_id {} does not match node identity {}",
            enroll.worker_id,
            worker_keys.worker_id()
        );
    }
    if enroll.control_addr.trim().is_empty() {
        anyhow::bail!("enrollment returned no control_addr");
    }
    if enroll.gateway_public_key.trim().is_empty() {
        anyhow::bail!("enrollment returned no gateway_public_key");
    }
    Ok(enroll)
}

fn parse_gateway_verifying_key(enroll: &EnrollmentResponse) -> Result<VerifyingKey> {
    let key_bytes = base64::engine::general_purpose::STANDARD
        .decode(enroll.gateway_public_key.trim())
        .context("decode gateway public key")?;
    let key_arr: [u8; 32] = key_bytes
        .try_into()
        .map_err(|_| anyhow::anyhow!("public key must be 32 bytes"))?;
    VerifyingKey::from_bytes(&key_arr).context("invalid public key")
}

async fn http_post<T: serde::de::DeserializeOwned, B: serde::Serialize>(
    url: &str,
    body: &B,
) -> Result<T> {
    let client = reqwest::Client::new();
    let resp = client.post(url).json(body).send().await?;
    let status = resp.status();
    if !status.is_success() {
        let body_text = resp.text().await.unwrap_or_default();
        let detail = body_text.trim();
        if detail.is_empty() {
            anyhow::bail!("HTTP {status} from {url}");
        }
        anyhow::bail!("HTTP {status} from {url}: {detail}");
    }
    Ok(resp.json().await?)
}

fn local_hostname() -> String {
    hostname::get()
        .ok()
        .and_then(|h| h.into_string().ok())
        .unwrap_or_else(|| "worker".into())
}

/// Prefer rewriting loopback `control_addr` to the private gateway host so LAN
/// joiners dial the hub they already reached over HTTP.
fn rewrite_control_addr_for_gateway(control_addr: &str, gateway_url: &str) -> String {
    let Some(host) = gateway_url_host(gateway_url) else {
        return control_addr.to_string();
    };
    let Ok(ip) = host.parse::<std::net::IpAddr>() else {
        return control_addr.to_string();
    };
    // Only rewrite toward private / link-local hosts (reject public rewrite targets).
    if !ip_is_private_or_link_local(ip) && !ip.is_loopback() {
        warn!(%gateway_url, "refusing control_addr rewrite to non-private gateway host");
        return control_addr.to_string();
    }
    match rewrite_loopback_endpoint_token(control_addr, ip) {
        Ok(rewritten) if rewritten != control_addr => {
            info!(
                old = %control_addr,
                new = %rewritten,
                %gateway_url,
                "rewrote loopback control_addr to gateway host"
            );
            rewritten
        }
        Ok(same) => same,
        Err(err) => {
            warn!(%err, "failed to rewrite loopback control_addr");
            control_addr.to_string()
        }
    }
}

/// Infer Iroh transport from gateway URL and optional CLI override.
///
/// Loopback stays [`IrohBind::Loopback`]. Private LAN URLs select [`IrohBind::Lan`].
/// Forced no-relays (`iroh_relays: Some(false)`) only upgrades to Lan for private hosts.
fn resolve_worker_iroh_bind(gateway_url: &str, iroh_relays: Option<bool>) -> IrohBind {
    match iroh_relays {
        Some(true) => IrohBind::Relays,
        Some(false) => {
            if gateway_url_is_loopback(gateway_url) {
                IrohBind::Loopback
            } else if gateway_host_is_private_lan(gateway_url) {
                IrohBind::Lan
            } else {
                warn!(
                    %gateway_url,
                    "iroh_relays=false with non-private gateway; keeping Loopback bind"
                );
                IrohBind::Loopback
            }
        }
        None => {
            if gateway_url_is_loopback(gateway_url) {
                IrohBind::Loopback
            } else if gateway_host_is_private_lan(gateway_url) {
                IrohBind::Lan
            } else {
                IrohBind::Relays
            }
        }
    }
}

/// Loopback `--gateway-url` means local serve: Iroh relays are not required.
fn gateway_url_is_loopback(url: &str) -> bool {
    gateway_url_host(url).is_some_and(|host| {
        host.eq_ignore_ascii_case("localhost")
            || host == "::1"
            || host == "0:0:0:0:0:0:0:1"
            || host
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    })
}

/// Private / link-local LAN hosts should mesh without n0 relays (air-gap).
fn gateway_host_is_private_lan(url: &str) -> bool {
    gateway_url_host(url).is_some_and(|host| {
        host.parse::<std::net::IpAddr>()
            .is_ok_and(ip_is_private_or_link_local)
    })
}

fn gateway_url_host(url: &str) -> Option<&str> {
    let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
    let hostport = rest.split('/').next().unwrap_or(rest);
    let host = if let Some(inside) = hostport.strip_prefix('[') {
        inside.split(']').next().unwrap_or(inside)
    } else {
        hostport
            .rsplit_once(':')
            .map(|(h, _)| h)
            .unwrap_or(hostport)
    };
    if host.is_empty() {
        None
    } else {
        Some(host)
    }
}

fn ip_is_private_or_link_local(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4.is_private() || v4.is_link_local(),
        std::net::IpAddr::V6(v6) => {
            // Unique local (fc00::/7) or link-local (fe80::/10).
            (v6.segments()[0] & 0xfe00) == 0xfc00 || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Load `speculative_draft` from sibling `model-package.json` when present and on disk.
fn load_speculative_draft_config(target_gguf: &Path) -> Option<(PathBuf, SpeculativeDraftConfig)> {
    let manifest_path = package_manifest_path(target_gguf)?;
    let manifest = ModelPackageManifest::from_file(&manifest_path).ok()?;
    let spec = manifest
        .speculative_draft
        .filter(|s| !s.draft_model_path.is_empty())?;
    let draft_path = resolve_speculative_draft_path(target_gguf, &spec.draft_model_path);
    let present = draft_path.is_file() || (draft_path.is_dir() && is_mlx_package(&draft_path));
    if !present {
        warn!(
            draft = %draft_path.display(),
            "speculative_draft configured but draft weights missing; skipping"
        );
        return None;
    }
    info!(
        target = %target_gguf.display(),
        draft = %draft_path.display(),
        n_draft = ?spec.n_draft,
        "speculative draft configured"
    );
    Some((draft_path, spec))
}

/// Load this package's tuning profile (`~/.aqd/profiles/<package>.toml`) before any engine starts. The package
/// is the sibling `model-package.json`'s model id, else the id aqd passed; with neither, engine defaults run. The
/// profile must have been tuned with the same weights: the manifest's digest for the loaded layer range.
fn init_tuning_profile(
    model_path: &Path,
    config_model_id: Option<&str>,
    mlx_pkg: bool,
    layers: (u32, u32),
) {
    let model_id = sibling_manifest_path(model_path)
        .and_then(|path| ModelPackageManifest::from_file(path).ok())
        .map(|m| m.model_id)
        .or_else(|| config_model_id.map(str::to_string));
    match model_id {
        Some(id) => {
            // A full-model load marks its end layer as u32::MAX: hash the whole model then.
            let range = (layers.1 != u32::MAX).then_some(layers);
            let weights = aqd_profile::manifest_weights_sha256(model_path, range);
            if weights.is_none() {
                info!("package declares no weights digest for this load; profile not checked against weights");
            }
            let family = if mlx_pkg {
                aqd_profile::model_type(model_path)
            } else {
                aqd_runtime_llama::architecture_from_gguf(model_path).ok()
            };
            aqd_profile::init(&id, if mlx_pkg { "mlx" } else { "gguf" }, weights.as_deref(), family.as_deref());
        }
        None => info!("no model id for a tuning profile; engine defaults"),
    }
    if !mlx_pkg {
        aqd_runtime_llama::apply_kernel_settings();
    }
}

fn load_mtp_config(target_gguf: &Path) -> Option<MtpConfig> {
    let manifest_path = sibling_manifest_path(target_gguf)?;
    let manifest = ModelPackageManifest::from_file(&manifest_path).ok()?;
    let mut mtp = manifest.mtp.filter(|m| m.enabled)?;
    if let Some(n) = aqd_profile::mtp_n_max() {
        mtp.n_max = Some(n);
    }
    info!(
        target = %target_gguf.display(),
        n_max = ?mtp.n_max,
        "native MTP configured"
    );
    Some(mtp)
}

fn load_decode_accel_config(
    target_gguf: &Path,
) -> (Option<(PathBuf, SpeculativeDraftConfig)>, Option<MtpConfig>) {
    (
        load_speculative_draft_config(target_gguf),
        load_mtp_config(target_gguf),
    )
}

fn resolve_n_ctx(
    override_ctx: Option<u32>,
    budget: &MemoryBudget,
    gguf_path: &Path,
    model_id: Option<&str>,
    layer_start: u32,
    layer_end: u32,
    draft_path: Option<&Path>,
    kv_cache_dtype: KvCacheDtype,
) -> Result<u32> {
    if let Some(n) = override_ctx {
        let n = n.max(MIN_N_CTX);
        info!(n_ctx = n, "using explicit --ctx override");
        return Ok(n);
    }

    let layer_end_inclusive = if layer_end == u32::MAX {
        None
    } else {
        Some(layer_end)
    };

    let manifest = if let Some(manifest_path) = package_manifest_path(gguf_path) {
        if manifest_path.is_file() {
            ModelPackageManifest::from_file(&manifest_path)?
        } else {
            manifest_from_probe(gguf_path, model_id, layer_start, layer_end_inclusive)?
        }
    } else {
        manifest_from_probe(gguf_path, model_id, layer_start, layer_end_inclusive)?
    };

    let extra_bytes = draft_path
        .and_then(|path| std::fs::metadata(path).ok())
        .map(|meta| ((meta.len() as f64) * 1.12) as u64)
        .unwrap_or(0);

    let last = layer_end_inclusive.unwrap_or(manifest.n_layers.saturating_sub(1));
    let n_ctx = max_n_ctx_for_budget_with_dtype(
        &manifest,
        layer_start,
        last,
        budget.effective_bytes,
        extra_bytes,
        kv_cache_dtype,
    );
    info!(
        n_ctx,
        cache_type = %kv_cache_dtype,
        effective_gb = budget.effective_gb(),
        "auto-selected context size from memory budget"
    );
    Ok(n_ctx)
}

fn manifest_from_probe(
    gguf_path: &Path,
    model_id: Option<&str>,
    _layer_start: u32,
    _layer_end_inclusive: Option<u32>,
) -> Result<ModelPackageManifest> {
    let probe = probe_gguf(gguf_path, model_id)
        .with_context(|| format!("probe GGUF for auto-ctx {}", gguf_path.display()))?;
    Ok(synthesize_minimal(
        probe
            .model_id
            .unwrap_or_else(|| model_id.unwrap_or("model").to_string()),
        probe.total_bytes,
        probe.n_layers,
        probe.hidden_dim,
        probe.n_kv_heads,
        probe.n_attn_heads,
        probe.head_dim,
        probe.head_dim_v,
        probe.kv_layers,
        probe.gguf_filename,
    ))
}

fn estimate_load_bytes(
    gguf_path: &Path,
    model_id: Option<&str>,
    layer_start: u32,
    layer_end: u32,
    n_ctx: u32,
    kv_cache_dtype: KvCacheDtype,
) -> Result<u64> {
    let layer_end_inclusive = if layer_end == u32::MAX {
        None
    } else {
        Some(layer_end)
    };

    if let Some(manifest_path) = package_manifest_path(gguf_path) {
        if manifest_path.is_file() {
            let manifest = ModelPackageManifest::from_file(&manifest_path)?;
            let last = layer_end_inclusive.unwrap_or(manifest.n_layers.saturating_sub(1));
            return Ok(manifest.required_bytes_for_stage_with_dtype(
                layer_start,
                last,
                n_ctx,
                kv_cache_dtype,
            ));
        }
    }

    let probe = probe_gguf(gguf_path, model_id)
        .with_context(|| format!("probe GGUF for memory estimate {}", gguf_path.display()))?;
    let last = layer_end_inclusive.unwrap_or(probe.n_layers.saturating_sub(1));
    let manifest = synthesize_minimal(
        probe
            .model_id
            .unwrap_or_else(|| model_id.unwrap_or("model").to_string()),
        probe.total_bytes,
        probe.n_layers,
        probe.hidden_dim,
        probe.n_kv_heads,
        probe.n_attn_heads,
        probe.head_dim,
        probe.head_dim_v,
        probe.kv_layers,
        probe.gguf_filename,
    );
    Ok(manifest.required_bytes_for_stage_with_dtype(layer_start, last, n_ctx, kv_cache_dtype))
}

fn detect_backend() -> String {
    #[cfg(target_os = "macos")]
    {
        "metal".into()
    }
    #[cfg(not(target_os = "macos"))]
    {
        "cpu".into()
    }
}

#[cfg(test)]
mod resolve_model_load_tests {
    use super::*;

    #[test]
    fn finds_mlx_manifest_above_layer_shard() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let shard_dir = root.join("layers-0-14");
        std::fs::create_dir(&shard_dir).unwrap();
        let weights = shard_dir.join("model.safetensors");
        std::fs::write(&weights, b"mlx").unwrap();
        std::fs::write(
            root.join("model-package.json"),
            r#"{
              "model_id": "meta-llama/llama-3.2-3b-instruct",
              "family": "llama",
              "total_bytes": 3,
              "n_layers": 28,
              "hidden_dim": 3072,
              "n_kv_heads": 8,
              "vocab_size": 128256,
              "engine": "mlx",
              "package_format": "mlx-package-v1",
              "shards": [
                {
                  "path": "layers-0-14/model.safetensors",
                  "layer_start": 0,
                  "layer_end": 13,
                  "bytes": 3,
                  "shard_kind": "layer_slice"
                },
                {
                  "path": "layers-14-28/model.safetensors",
                  "layer_start": 14,
                  "layer_end": 27,
                  "bytes": 3,
                  "shard_kind": "layer_slice"
                }
              ],
              "valid_split_layers": [14]
            }"#,
        )
        .unwrap();

        let mut config = WorkerConfig::default();
        config.model_path = Some(weights.display().to_string());
        config.stage_index = Some(0);
        let (load_path, layer_start, layer_end, _, _) = resolve_model_load(&config).unwrap();
        assert_eq!(Path::new(&load_path), weights.as_path());
        assert_eq!(layer_start, 0);
        assert_eq!(layer_end, 13);
    }
}
