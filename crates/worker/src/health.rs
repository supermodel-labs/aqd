//! Loopback HTTP health surface for integrators (`GET /health`).

use axum::extract::State;
use axum::http::StatusCode;
use axum::{routing::get, routing::post, Json, Router};
use chrono::{DateTime, Utc};
use serde::Serialize;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::RwLock;
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::hot_enroll::{
    EnrollApplyRequest, EnrollApplyResponse, LocalListenApplyRequest, LocalListenApplyResponse,
};

pub type EnrollApplyFuture = Pin<Box<dyn Future<Output = Result<(), String>> + Send>>;
pub type EnrollApplyHandler =
    Arc<dyn Fn(EnrollApplyRequest, bool) -> EnrollApplyFuture + Send + Sync>;
pub type LocalListenFuture = Pin<Box<dyn Future<Output = Result<Option<String>, String>> + Send>>;
pub type LocalListenHandler =
    Arc<dyn Fn(LocalListenApplyRequest, bool) -> LocalListenFuture + Send + Sync>;

#[derive(Clone, Default)]
pub struct EnrollApplySlot {
    inner: Arc<RwLock<Option<EnrollApplyHandler>>>,
}

impl EnrollApplySlot {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn set(&self, handler: EnrollApplyHandler) {
        *self.inner.write().await = Some(handler);
    }
}

#[derive(Clone, Default)]
pub struct LocalListenSlot {
    inner: Arc<RwLock<Option<LocalListenHandler>>>,
}

impl LocalListenSlot {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn set(&self, handler: LocalListenHandler) {
        *self.inner.write().await = Some(handler);
    }
}

#[derive(Clone, Default)]
pub struct WorkerHealthState {
    inner: Arc<RwLock<HealthSnapshot>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct HealthSnapshot {
    pub worker_id: Option<uuid::Uuid>,
    pub network_id: Option<uuid::Uuid>,
    pub model_id: Option<String>,
    pub control_connected: bool,
    /// False after gateway-requested re-enroll fails (e.g. expired enroll token).
    /// Integrators should mint a fresh token and restart the worker.
    pub enrolled: bool,
    pub last_heartbeat_ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_heartbeat_at: Option<DateTime<Utc>>,
    /// Host OS for integrator snapshots: `apple`, `windows`, or `linux`.
    pub operating_system: String,
    /// Detected usable memory in decimal GB (`MemoryBudget::detected_gb`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detected_gb: Option<f64>,
    /// Share cap after `--max-vram` in decimal GB (`MemoryBudget::effective_gb`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_gb: Option<f64>,
    /// Bound `--local-listen` address when in-process `/v1` is up.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_listen: Option<String>,
}

impl Default for HealthSnapshot {
    fn default() -> Self {
        Self {
            worker_id: None,
            network_id: None,
            model_id: None,
            control_connected: false,
            enrolled: true,
            last_heartbeat_ok: false,
            last_heartbeat_at: None,
            operating_system: operating_system().to_string(),
            detected_gb: None,
            effective_gb: None,
            local_listen: None,
        }
    }
}

/// Integrator-facing OS label (`apple` instead of `macos`).
fn operating_system() -> &'static str {
    match std::env::consts::OS {
        "macos" => "apple",
        other => other,
    }
}

impl WorkerHealthState {
    pub fn new() -> Self {
        Self::default()
    }

    pub async fn set_identity(
        &self,
        worker_id: uuid::Uuid,
        network_id: uuid::Uuid,
        model_id: Option<String>,
    ) {
        let mut snap = self.inner.write().await;
        snap.worker_id = Some(worker_id);
        snap.network_id = Some(network_id);
        snap.model_id = model_id;
    }

    pub async fn set_memory_budget(&self, detected_gb: f64, effective_gb: f64) {
        let mut snap = self.inner.write().await;
        snap.detected_gb = Some(detected_gb);
        snap.effective_gb = Some(effective_gb);
    }

    pub async fn set_control_connected(&self, connected: bool) {
        self.inner.write().await.control_connected = connected;
    }

    pub async fn set_enrolled(&self, enrolled: bool) {
        self.inner.write().await.enrolled = enrolled;
    }

    pub async fn set_local_listen(&self, listen: Option<String>) {
        self.inner.write().await.local_listen = listen;
    }

    pub async fn record_heartbeat(&self, ok: bool) {
        let mut snap = self.inner.write().await;
        snap.last_heartbeat_ok = ok;
        if ok {
            snap.last_heartbeat_at = Some(Utc::now());
        }
    }

    pub async fn snapshot(&self) -> HealthSnapshot {
        self.inner.read().await.clone()
    }
}

pub struct HealthServer {
    task: JoinHandle<()>,
}

#[derive(Clone)]
struct HealthRouterState {
    health: WorkerHealthState,
    enroll: EnrollApplySlot,
    local: LocalListenSlot,
}

impl HealthServer {
    pub async fn bind(listen: &str, state: WorkerHealthState) -> anyhow::Result<Self> {
        Self::bind_with_apply(
            listen,
            state,
            EnrollApplySlot::new(),
            LocalListenSlot::new(),
        )
        .await
    }

    pub async fn bind_with_apply(
        listen: &str,
        state: WorkerHealthState,
        enroll: EnrollApplySlot,
        local: LocalListenSlot,
    ) -> anyhow::Result<Self> {
        let addr: SocketAddr = listen
            .parse()
            .map_err(|e| anyhow::anyhow!("invalid health listen {listen:?}: {e}"))?;

        let router_state = HealthRouterState {
            health: state,
            enroll,
            local,
        };
        let app = Router::new()
            .route("/health", get(health_handler))
            .route("/healthz", get(health_handler))
            .route("/enroll", post(enroll_handler))
            .route("/unenroll", post(unenroll_handler))
            .route("/local-listen", post(local_listen_handler))
            .route("/local-unlisten", post(local_unlisten_handler))
            .with_state(router_state);

        let listener = tokio::net::TcpListener::bind(addr).await?;
        info!(%addr, "worker health listening");

        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                warn!(%err, "worker health server exited");
            }
        });

        Ok(Self { task })
    }

    pub async fn shutdown(self) {
        self.task.abort();
    }
}

async fn health_handler(State(state): State<HealthRouterState>) -> Json<HealthSnapshot> {
    Json(state.health.snapshot().await)
}

async fn enroll_handler(
    State(state): State<HealthRouterState>,
    Json(req): Json<EnrollApplyRequest>,
) -> Result<Json<EnrollApplyResponse>, (StatusCode, Json<EnrollApplyResponse>)> {
    apply_enroll(state, req, false).await
}

async fn unenroll_handler(
    State(state): State<HealthRouterState>,
    Json(req): Json<EnrollApplyRequest>,
) -> Result<Json<EnrollApplyResponse>, (StatusCode, Json<EnrollApplyResponse>)> {
    apply_enroll(state, req, true).await
}

async fn apply_enroll(
    state: HealthRouterState,
    req: EnrollApplyRequest,
    detach: bool,
) -> Result<Json<EnrollApplyResponse>, (StatusCode, Json<EnrollApplyResponse>)> {
    let handler = state.enroll.inner.read().await.clone();
    let Some(handler) = handler else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(EnrollApplyResponse {
                ok: false,
                error: Some("worker is not ready to apply enroll".into()),
            }),
        ));
    };
    match handler(req, detach).await {
        Ok(()) => Ok(Json(EnrollApplyResponse {
            ok: true,
            error: None,
        })),
        Err(error) => Err((
            StatusCode::BAD_REQUEST,
            Json(EnrollApplyResponse {
                ok: false,
                error: Some(error),
            }),
        )),
    }
}

async fn local_listen_handler(
    State(state): State<HealthRouterState>,
    Json(req): Json<LocalListenApplyRequest>,
) -> Result<Json<LocalListenApplyResponse>, (StatusCode, Json<LocalListenApplyResponse>)> {
    apply_local_listen(state, req, false).await
}

async fn local_unlisten_handler(
    State(state): State<HealthRouterState>,
    Json(req): Json<LocalListenApplyRequest>,
) -> Result<Json<LocalListenApplyResponse>, (StatusCode, Json<LocalListenApplyResponse>)> {
    apply_local_listen(state, req, true).await
}

async fn apply_local_listen(
    state: HealthRouterState,
    req: LocalListenApplyRequest,
    detach: bool,
) -> Result<Json<LocalListenApplyResponse>, (StatusCode, Json<LocalListenApplyResponse>)> {
    let handler = state.local.inner.read().await.clone();
    let Some(handler) = handler else {
        return Err((
            StatusCode::SERVICE_UNAVAILABLE,
            Json(LocalListenApplyResponse {
                ok: false,
                listen: None,
                error: Some("worker is not ready to apply local-listen".into()),
            }),
        ));
    };
    match handler(req, detach).await {
        Ok(listen) => Ok(Json(LocalListenApplyResponse {
            ok: true,
            listen,
            error: None,
        })),
        Err(error) => Err((
            StatusCode::BAD_REQUEST,
            Json(LocalListenApplyResponse {
                ok: false,
                listen: None,
                error: Some(error),
            }),
        )),
    }
}

pub fn spawn_control_connected_sync(
    health: WorkerHealthState,
    mut connected_rx: tokio::sync::watch::Receiver<bool>,
) {
    tokio::spawn(async move {
        loop {
            let connected = *connected_rx.borrow();
            health.set_control_connected(connected).await;
            if connected_rx.changed().await.is_err() {
                break;
            }
        }
    });
}

pub const DEFAULT_HEALTH_LISTEN: &str = "127.0.0.1:9477";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_snapshot_has_operating_system() {
        let snap = HealthSnapshot::default();
        assert!(!snap.operating_system.is_empty());
        assert!(snap.detected_gb.is_none());
        assert!(snap.effective_gb.is_none());
        #[cfg(target_os = "macos")]
        assert_eq!(snap.operating_system, "apple");
        #[cfg(target_os = "windows")]
        assert_eq!(snap.operating_system, "windows");
        #[cfg(target_os = "linux")]
        assert_eq!(snap.operating_system, "linux");
    }
}
