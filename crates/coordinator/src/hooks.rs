//! What a hub adds around the coordinator: who the caller is, where session pins live, and what happens to job
//! records and worker reports. The coordinator plans, admits, schedules and streams; it calls these hooks at
//! the points a hub needs to see.
//!
//! [`NoHooks`] is the plain behaviour (every caller is local, pins in memory, nothing recorded); [`LanHooks`]
//! adds one shared API key for a LAN. A hub with
//! accounts, audit or shared state implements [`Hooks`] and passes it to [`crate::run`].

use std::collections::HashMap;
use std::sync::Arc;

use aqd_control_wire::ControlHub;
use aqd_model_package::ModelCatalog;
use aqd_proto::usage::JobOutcome;
use aqd_proto::{ModelInventoryEntry, PlanKind, StageAssignment, StageComplete, WorkerHeartbeat};
use async_trait::async_trait;
use axum::http::HeaderMap;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use uuid::Uuid;

use crate::state::GatewayState;

/// The caller of an inference request, as the hub established it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Caller {
    /// Who is calling, as the hub names them. Session pins and job ownership key on it.
    pub caller_ref: String,
    /// The hub's own data about this request (a hosted hub: the account). Carried to the hub's hooks with the job;
    /// the coordinator never reads it.
    pub hub: serde_json::Value,
}

impl Caller {
    /// The one caller of a LAN or loopback coordinator.
    pub fn local() -> Self {
        Self {
            caller_ref: "local".to_string(),
            hub: serde_json::Value::Null,
        }
    }
}

/// Why a request was turned away before it reached the planner.
#[derive(Debug, Clone)]
pub enum Rejection {
    /// 401.
    Unauthorized(String),
    /// 404: this hostname does not serve inference.
    NotServedHere(String),
}

/// Keeps a conversation on the workers that already hold its KV cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionPin {
    pub worker_id: Uuid,
    pub model_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pipeline_stages: Option<Vec<Uuid>>,
}

impl SessionPin {
    pub fn single_node(model_id: impl Into<String>, worker_id: Uuid) -> Self {
        Self {
            worker_id,
            model_id: model_id.into(),
            pipeline_stages: None,
        }
    }

    pub fn layer_split(model_id: impl Into<String>, stages: &[Uuid]) -> Self {
        let worker_id = *stages.last().unwrap_or(&Uuid::nil());
        Self {
            worker_id,
            model_id: model_id.into(),
            pipeline_stages: Some(stages.to_vec()),
        }
    }

    pub fn covers_worker(&self, worker_id: Uuid) -> bool {
        self.worker_id == worker_id
            || self
                .pipeline_stages
                .as_ref()
                .is_some_and(|stages| stages.contains(&worker_id))
    }
}

/// A job the coordinator just planned, before any worker has it.
#[derive(Debug, Clone)]
pub struct JobStart {
    pub job_id: Uuid,
    pub network_id: Uuid,
    pub model_id: String,
    pub plan_kind: PlanKind,
    pub prompt_hash: String,
    pub max_tokens: u32,
    pub stages: Vec<StageAssignment>,
    pub caller_ref: String,
    /// [`Caller::hub`] of the request that started the job.
    pub hub: serde_json::Value,
    pub prompt_tokens: u32,
}

/// Who a running job belongs to and where it runs.
#[derive(Debug, Clone)]
pub struct JobInfo {
    pub job_id: Uuid,
    pub model_id: String,
    pub caller_ref: String,
    /// [`Caller::hub`] of the request that started the job.
    pub hub: serde_json::Value,
    pub stages: Vec<StageAssignment>,
}

/// How a job ended, with the numbers the coordinator measured itself.
#[derive(Debug, Clone)]
pub struct JobEnd {
    pub job: JobInfo,
    pub outcome: JobOutcome,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Prompt tokens the workers reported prefilling (falls back to `prompt_tokens` when they produced output).
    pub prefill_tokens: u32,
    pub wall_ms: u64,
    /// Coordinator start → first token toward the client.
    pub ttft_ms: Option<u64>,
    /// First → last token toward the client.
    pub decode_ms: Option<u64>,
    pub result_text: Option<String>,
    pub error: Option<String>,
}

#[async_trait]
pub trait Hooks: Send + Sync + 'static {
    /// Whether this request may run inference here at all (e.g. only on some hostnames).
    fn check_host(&self, _headers: &HeaderMap) -> Result<(), Rejection> {
        Ok(())
    }

    /// Who is calling. `Err` turns the request away.
    async fn caller(&self, headers: &HeaderMap) -> Result<Caller, Rejection>;

    /// Session pin for a caller's conversation.
    async fn session_pin(&self, caller_ref: &str, session_id: &str) -> Option<SessionPin>;
    async fn set_session_pin(&self, caller_ref: &str, session_id: &str, pin: SessionPin);
    /// A worker left: drop pins that point at it.
    async fn clear_session_pins_for_worker(&self, worker_id: Uuid);

    /// A job is about to run here (a hub with several coordinator instances claims it in its shared store).
    async fn claim_job(&self, _job_id: Uuid) {}

    /// A job was planned. `Err` aborts it before dispatch.
    fn job_created(&self, _job: &JobStart) -> Result<(), String> {
        Ok(())
    }
    /// The first stage accepted the job.
    fn job_running(&self, _job_id: Uuid) {}
    /// The job ended (completed, failed, timed out or cancelled).
    async fn job_finished(&self, _state: &GatewayState, _end: JobEnd) {}

    /// A worker's signed heartbeat was accepted. `control` reaches workers (a hosted hub sends weight
    /// challenges through it).
    async fn worker_heartbeat(
        &self,
        _control: &ControlHub,
        _network_id: Uuid,
        _heartbeat: &WorkerHeartbeat,
    ) {
    }
    /// A control message from a worker that the coordinator itself does not handle (a hosted hub: answers to
    /// the weight challenges it sent).
    async fn worker_message(&self, _network_id: Uuid, _message: aqd_proto::ControlMessage) {}
    /// A worker disconnected or went stale.
    fn worker_left(&self, _worker_id: Uuid) {}

    /// The hub's curated model packages. Hosted hubs use them as the trusted source for planning and weight
    /// attestation. `None` (a LAN): plan from the manifests workers announce, as when serving locally.
    fn curated_catalog(&self) -> Option<Arc<ModelCatalog>> {
        None
    }
    /// Whether `worker` may serve the model in `entry`. Hosted hubs check its weights against the curated
    /// package and a recent attestation; on a LAN every enrolled worker is trusted.
    fn worker_trusted(&self, _worker: &WorkerHeartbeat, _entry: &ModelInventoryEntry) -> bool {
        true
    }
    /// Whether `caller` may use `worker` at all (a hosted hub: pools from the worker's enroll claims).
    /// Asked for every candidate worker on every request, so keep it cheap. On a LAN everyone may use every worker.
    fn worker_eligible(&self, _caller: &Caller, _worker: &crate::state::RegisteredWorker) -> bool {
        true
    }
    /// A stage's report of its own work (`StageComplete`), already matched to its assignment.
    async fn stage_complete(
        &self,
        _state: &GatewayState,
        _job: &JobInfo,
        _complete: &StageComplete,
        _assignment: &StageAssignment,
    ) {
    }

    /// Startup: settle jobs a previous run left in flight.
    async fn recover(&self, _state: &GatewayState) {}
}

/// Plain coordinator: every caller is local, session pins live in memory, nothing is recorded.
#[derive(Default)]
pub struct NoHooks {
    pins: Mutex<HashMap<(String, String), SessionPin>>,
}

#[async_trait]
impl Hooks for NoHooks {
    async fn caller(&self, _headers: &HeaderMap) -> Result<Caller, Rejection> {
        Ok(Caller::local())
    }

    async fn session_pin(&self, caller_ref: &str, session_id: &str) -> Option<SessionPin> {
        self.pins
            .lock()
            .await
            .get(&(caller_ref.to_string(), session_id.to_string()))
            .cloned()
    }

    async fn set_session_pin(&self, caller_ref: &str, session_id: &str, pin: SessionPin) {
        self.pins
            .lock()
            .await
            .insert((caller_ref.to_string(), session_id.to_string()), pin);
    }

    async fn clear_session_pins_for_worker(&self, worker_id: Uuid) {
        self.pins
            .lock()
            .await
            .retain(|_, pin| !pin.covers_worker(worker_id));
    }
}

/// LAN gateway: callers share one API key (`Authorization: Bearer <key>`) and all count as local; session pins live
/// in memory and nothing is recorded. The gateway holds only the key's SHA-256, never the key. With no hash every
/// caller is let in (loopback only).
pub struct LanHooks {
    api_key_sha256: Option<[u8; 32]>,
    pins: NoHooks,
}

impl LanHooks {
    /// `api_key_sha256`: [`api_key_sha256`] of the key callers must send.
    pub fn new(api_key_sha256: Option<[u8; 32]>) -> Self {
        Self {
            api_key_sha256,
            pins: NoHooks::default(),
        }
    }
}

/// SHA-256 of an API key, as the LAN gateway stores and compares it.
pub fn api_key_sha256(key: &str) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    Sha256::digest(key.as_bytes()).into()
}

/// Compare digests in constant time, so a wrong key takes the same time whatever its length or prefix.
fn key_matches(expected: &[u8; 32], got: &str) -> bool {
    let got = api_key_sha256(got);
    expected.iter().zip(got.iter()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[async_trait]
impl Hooks for LanHooks {
    async fn caller(&self, headers: &HeaderMap) -> Result<Caller, Rejection> {
        let Some(expected) = self.api_key_sha256.as_ref() else {
            return Ok(Caller::local());
        };
        let got = headers
            .get(axum::http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.strip_prefix("Bearer "))
            .ok_or_else(|| {
                Rejection::Unauthorized("missing Authorization: Bearer API key".into())
            })?;
        if key_matches(expected, got.trim()) {
            Ok(Caller::local())
        } else {
            Err(Rejection::Unauthorized("invalid API key".into()))
        }
    }

    async fn session_pin(&self, caller_ref: &str, session_id: &str) -> Option<SessionPin> {
        self.pins.session_pin(caller_ref, session_id).await
    }

    async fn set_session_pin(&self, caller_ref: &str, session_id: &str, pin: SessionPin) {
        self.pins
            .set_session_pin(caller_ref, session_id, pin)
            .await
    }

    async fn clear_session_pins_for_worker(&self, worker_id: Uuid) {
        self.pins.clear_session_pins_for_worker(worker_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lan_hooks_require_the_shared_key() {
        let hooks = LanHooks::new(Some(api_key_sha256("k3y")));
        let mut headers = HeaderMap::new();
        assert!(hooks.caller(&headers).await.is_err());
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer nope".parse().unwrap(),
        );
        assert!(hooks.caller(&headers).await.is_err());
        headers.insert(
            axum::http::header::AUTHORIZATION,
            "Bearer k3y".parse().unwrap(),
        );
        assert_eq!(hooks.caller(&headers).await.unwrap(), Caller::local());
        let open = LanHooks::new(None);
        assert_eq!(
            open.caller(&HeaderMap::new()).await.unwrap(),
            Caller::local()
        );
    }

    #[tokio::test]
    async fn no_hooks_pins_round_trip_and_clear_by_worker() {
        let hooks = NoHooks::default();
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        hooks
            .set_session_pin(
                "local:account:0",
                "s1",
                SessionPin::layer_split("m", &[a, b]),
            )
            .await;
        assert_eq!(
            hooks
                .session_pin("local:account:0", "s1")
                .await
                .unwrap()
                .worker_id,
            b
        );
        hooks.clear_session_pins_for_worker(a).await;
        assert!(hooks.session_pin("local:account:0", "s1").await.is_none());
        assert_eq!(
            hooks.caller(&HeaderMap::new()).await.unwrap(),
            Caller::local()
        );
    }
}
