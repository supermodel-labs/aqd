use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::hooks::Hooks;
use std::sync::Arc;
use std::time::{Duration, Instant};

use aqd_control_wire::ControlHub;
use aqd_crypto::{EnrollmentIssuer, GatewayKeys};
use aqd_proto::{StageAssignment, WorkerHeartbeat};
use serde::{Deserialize, Serialize};
use tracing::{info, warn};
use uuid::Uuid;

fn default_cache_type() -> String {
    aqd_model_package::DEFAULT_KV_CACHE_DTYPE.to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegisteredWorker {
    pub iroh_endpoint_id: String,
    pub pipeline_stage: Option<u32>,
    /// The hub's claims from the enroll token (a hosted hub: account, worker pools). Opaque to the coordinator;
    /// [`crate::Hooks::worker_eligible`] reads it.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub claims: serde_json::Value,
    /// KV cache dtype from enroll (`q8_0` / `q4_0` / `f16`). Fixed at join; default Q8.
    #[serde(default = "default_cache_type")]
    pub cache_type: String,
}

impl RegisteredWorker {
    pub fn kv_cache_dtype(&self) -> aqd_model_package::KvCacheDtype {
        self.cache_type
            .parse()
            .unwrap_or(aqd_model_package::DEFAULT_KV_CACHE_DTYPE)
    }
}

/// Sidecar next to `ctrl.identity.json` so enrollments survive restarts and redeploys.
pub fn registered_workers_path(identity_path: &Path) -> PathBuf {
    identity_path.with_file_name("registered-workers.json")
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PersistedRegistry {
    workers: HashMap<Uuid, RegisteredWorker>,
}

pub fn load_registered_workers(identity_path: &Path) -> HashMap<Uuid, RegisteredWorker> {
    let path = registered_workers_path(identity_path);
    match std::fs::read_to_string(&path) {
        Ok(text) => match serde_json::from_str::<PersistedRegistry>(&text) {
            Ok(reg) => {
                info!(
                    path = %path.display(),
                    count = reg.workers.len(),
                    "loaded persisted worker registry"
                );
                reg.workers
            }
            Err(err) => {
                warn!(%err, path = %path.display(), "failed to parse worker registry; starting empty");
                HashMap::new()
            }
        },
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => HashMap::new(),
        Err(err) => {
            warn!(%err, path = %path.display(), "failed to read worker registry; starting empty");
            HashMap::new()
        }
    }
}

pub fn save_registered_workers(
    identity_path: &Path,
    registered: &HashMap<Uuid, RegisteredWorker>,
) -> Result<(), std::io::Error> {
    let path = registered_workers_path(identity_path);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let reg = PersistedRegistry {
        workers: registered.clone(),
    };
    let text = serde_json::to_string_pretty(&reg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

pub struct CoordinatorConfig {
    pub listen: String,
    pub model: String,
    /// Persisted coordinator identity (network id, signing keys, enrollment epoch).
    pub gateway_identity_path: Option<PathBuf>,
    pub enroll_ttl: Duration,
    pub n_ctx: u32,
    pub force_split: bool,
    /// Ceiling on worker round-trip time for the stages of one split; `None` = no limit.
    pub max_stage_rtt_ms: Option<u32>,
    /// How the control plane binds Iroh: `Lan` / `Loopback` for a LAN (see [`crate::lan_iroh_bind`]), `Relays`
    /// for a hub workers reach across networks.
    pub iroh_bind: aqd_control_wire::IrohBind,
}

impl Default for CoordinatorConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".into(),
            model: String::new(),
            gateway_identity_path: None,
            enroll_ttl: Duration::from_secs(86400),
            n_ctx: 4096,
            force_split: false,
            max_stage_rtt_ms: Some(crate::DEFAULT_MAX_STAGE_RTT_MS),
            iroh_bind: aqd_control_wire::IrohBind::Loopback,
        }
    }
}

impl CoordinatorConfig {
    pub fn gateway_identity_path(&self) -> PathBuf {
        self.gateway_identity_path
            .clone()
            .unwrap_or_else(|| aqd_crypto::worker_data_dir().join("ctrl").join("ctrl.identity.json"))
    }
}

pub struct GatewayHandle {
    pub network_id: Uuid,
    pub enroll_token: String,
    pub enrollment_epoch: u64,
    pub control_addr: String,
    control_hub: Arc<ControlHub>,
}

impl GatewayHandle {
    pub fn new(
        network_id: Uuid,
        enroll_token: String,
        enrollment_epoch: u64,
        control_addr: String,
        control_hub: Arc<ControlHub>,
    ) -> Self {
        Self {
            network_id,
            enroll_token,
            enrollment_epoch,
            control_addr,
            control_hub,
        }
    }

    pub async fn shutdown(self) {
        self.control_hub.close().await;
    }
}

#[derive(Debug, Clone)]
pub struct ActiveJob {
    pub model_id: String,
    pub stages: Vec<StageAssignment>,
    pub caller_ref: String,
    /// [`crate::Caller::hub`] of the request that started the job.
    pub hub: serde_json::Value,
    pub prompt_tokens: u32,
    pub started_at: std::time::Instant,
    pub streaming: bool,
    /// From final stage `StageComplete.ttft_ms` (worker-local first token).
    pub worker_ttft_ms: Option<u64>,
}

pub struct GatewayState {
    pub network_id: Uuid,
    pub gateway_identity_path: PathBuf,
    pub identity: aqd_crypto::GatewayIdentity,
    pub enrollment_epoch: u64,
    pub enroll_ttl: Duration,
    pub keys: GatewayKeys,
    pub issuer: EnrollmentIssuer,
    pub control_addr: String,
    pub default_model: String,
    pub workers: HashMap<Uuid, WorkerHeartbeat>,
    /// Gateway-local time of the last accepted heartbeat per worker.
    pub worker_last_seen: HashMap<Uuid, Instant>,
    pub registered: HashMap<Uuid, RegisteredWorker>,
    /// Package manifests workers announced for the models they serve.
    pub announced: crate::catalog::Announced,
    /// Workers that answered they have no manifest for a model: single-machine only, not asked again.
    pub no_manifest: std::collections::HashSet<(Uuid, String)>,
    pub max_stage_rtt_ms: Option<u32>,
    pub n_ctx: u32,
    pub force_split: bool,
    pub control_hub: Arc<ControlHub>,
    pub hooks: Arc<dyn Hooks>,
    pub active_jobs: HashMap<Uuid, ActiveJob>,
}

impl GatewayState {
    /// Models the coordinator can plan: the hub's curated catalog, then what workers announced.
    pub fn models_with<'a>(
        &'a self,
        curated: Option<&'a aqd_model_package::ModelCatalog>,
    ) -> crate::catalog::Models<'a> {
        crate::catalog::Models {
            curated,
            announced: &self.announced,
        }
    }

    /// Forget everything about a worker that left.
    pub fn forget_worker(&mut self, worker_id: Uuid) {
        self.announced.remove(&worker_id);
        self.no_manifest.retain(|(w, _)| *w != worker_id);
        self.hooks.worker_left(worker_id);
    }
}

impl GatewayState {
    /// Upsert enrollment and persist so workers survive gateway process restart.
    pub fn register_worker(&mut self, worker_id: Uuid, worker: RegisteredWorker) {
        self.registered.insert(worker_id, worker);
        if let Err(err) = save_registered_workers(&self.gateway_identity_path, &self.registered) {
            warn!(%err, %worker_id, "failed to persist worker registry");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registered_workers_roundtrip() {
        let dir = std::env::temp_dir().join(format!("aqd-reg-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let identity = dir.join("ctrl.identity.json");
        let mut map = HashMap::new();
        let id = Uuid::new_v4();
        map.insert(
            id,
            RegisteredWorker {
                iroh_endpoint_id: "abc".into(),
                pipeline_stage: Some(0),
                claims: serde_json::json!({"worker_pools": ["public"]}),
                cache_type: "q8_0".into(),
            },
        );
        save_registered_workers(&identity, &map).unwrap();
        let loaded = load_registered_workers(&identity);
        assert_eq!(loaded.len(), 1);
        let w = loaded.get(&id).unwrap();
        assert_eq!(w.iroh_endpoint_id, "abc");
        assert_eq!(w.claims, serde_json::json!({"worker_pools": ["public"]}));
        assert_eq!(w.cache_type, "q8_0");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn registered_workers_default_cache_type_when_missing() {
        let dir = std::env::temp_dir().join(format!("aqd-reg-legacy-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let identity = dir.join("ctrl.identity.json");
        let path = registered_workers_path(&identity);
        let id = Uuid::new_v4();
        std::fs::write(
            &path,
            format!(r#"{{"workers":{{"{id}":{{"iroh_endpoint_id":"x","pipeline_stage":null}}}}}}"#),
        )
        .unwrap();
        let loaded = load_registered_workers(&identity);
        assert_eq!(loaded.get(&id).unwrap().cache_type, "q8_0");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
