//! Coordinator: OpenAI-compatible HTTP front and Iroh control hub for a pool of workers. Plans single-node or
//! layer-split jobs, admits them against worker memory, keeps sessions on warm workers, and streams results.
//!
//! A hub wraps it with [`Hooks`] (who the caller is, where session pins live, what happens to job records and
//! worker reports) and may add its own HTTP routes.

mod admission;
mod api;
mod catalog;
mod control;
pub mod hooks;
mod job_activity;
mod job_watchdog;
mod planner;
mod scheduler;
mod state;
mod wire;
mod workers;

pub use api::AppError;
pub use hooks::{
    api_key_sha256, Caller, Hooks, JobEnd, JobInfo, JobStart, LanHooks, NoHooks, Rejection, SessionPin,
};
pub use planner::DEFAULT_MAX_STAGE_RTT_MS;
pub use scheduler::abort_job;
pub use state::{ActiveJob, CoordinatorConfig, GatewayHandle, GatewayState, RegisteredWorker};

/// Coordinator state shared by every handler.
pub type SharedState = Arc<RwLock<GatewayState>>;

use std::sync::Arc;

use anyhow::Result;
use aqd_control_wire::{ControlHub, IrohBind};
use aqd_crypto::GatewayIdentity;
use axum::Router;
use tokio::sync::RwLock;
use tracing::info;
use uuid::Uuid;

/// Start the coordinator. `extra_routes` adds the hub's own HTTP routes beside the coordinator's.
pub async fn run(
    config: CoordinatorConfig,
    hooks: Arc<dyn Hooks>,
    extra_routes: impl FnOnce(SharedState) -> Router,
) -> Result<GatewayHandle> {
    let identity_path = config.gateway_identity_path();
    let identity = GatewayIdentity::load_or_create(&identity_path, None)?;
    let network_id = identity.network_id;
    let enrollment_epoch = identity.enrollment_epoch;
    let keys = identity.keys().clone();
    let issuer = aqd_crypto::EnrollmentIssuer::from_gateway(&keys);
    let enroll_token = issuer.mint(network_id, enrollment_epoch, config.enroll_ttl);

    let control_secret_path = identity_path.with_extension("control.iroh.key");
    let iroh_bind = config.iroh_bind;
    if !iroh_bind.use_relays() {
        info!(?iroh_bind, "iroh relays disabled");
    }
    let control_hub =
        ControlHub::bind_with_secret_key(Some(control_secret_path.as_path()), iroh_bind).await?;
    let gateway_identity_path = identity_path.clone();
    let registered = state::load_registered_workers(&identity_path);
    let state = Arc::new(RwLock::new(GatewayState {
        network_id,
        gateway_identity_path,
        identity,
        enrollment_epoch,
        enroll_ttl: config.enroll_ttl,
        keys,
        issuer,
        control_addr: control_hub.control_addr().await,
        default_model: config.model.clone(),
        workers: Default::default(),
        worker_last_seen: Default::default(),
        registered,
        announced: Default::default(),
        no_manifest: Default::default(),
        max_stage_rtt_ms: config.max_stage_rtt_ms,
        n_ctx: config.n_ctx,
        force_split: config.force_split,
        control_hub: control_hub.clone(),
        hooks: hooks.clone(),
        active_jobs: Default::default(),
    }));

    {
        let s = state.read().await;
        hooks.recover(&s).await;
    }

    control::spawn_control_listener(state.clone(), control_hub.clone());
    job_watchdog::spawn_job_watchdog(state.clone());

    {
        let state = state.clone();
        tokio::spawn(async move {
            let interval = std::time::Duration::from_secs(60);
            loop {
                tokio::time::sleep(interval).await;
                let mut s = state.write().await;
                let before: std::collections::HashSet<Uuid> = s.workers.keys().copied().collect();
                let mut workers = std::mem::take(&mut s.workers);
                let mut last_seen = std::mem::take(&mut s.worker_last_seen);
                workers::purge_stale_workers(&mut workers, &mut last_seen);
                let after: std::collections::HashSet<Uuid> = workers.keys().copied().collect();
                let purged: Vec<Uuid> = before.difference(&after).copied().collect();
                s.workers = workers;
                s.worker_last_seen = last_seen;
                for worker_id in &purged {
                    s.forget_worker(*worker_id);
                }
                let hooks = s.hooks.clone();
                drop(s);
                for worker_id in purged {
                    hooks.clear_session_pins_for_worker(worker_id).await;
                }
            }
        });
    }

    let listen = config.listen.clone();
    let app_state = state.clone();
    let app = api::router(app_state.clone()).merge(extra_routes(app_state));
    tokio::spawn(async move {
        if let Err(err) = api::serve(listen, app).await {
            tracing::error!(%err, "gateway http server exited");
        }
    });

    info!(
        %network_id,
        enrollment_epoch,
        identity = %identity_path.display(),
        listen = %config.listen,
        control = %control_hub.control_addr().await,
        "gateway started"
    );
    info!(enroll_token = %enroll_token, enrollment_epoch, "share this enrollment token with workers");

    Ok(GatewayHandle::new(
        network_id,
        enroll_token,
        enrollment_epoch,
        control_hub.control_addr().await,
        control_hub,
    ))
}

/// Iroh binding for a LAN coordinator: loopback when it listens on loopback, else LAN (no relays either way).
pub fn lan_iroh_bind(listen: &str) -> IrohBind {
    if listen_host_is_loopback(listen) {
        IrohBind::Loopback
    } else {
        IrohBind::Lan
    }
}

/// Whether a listen address binds loopback only.
pub fn listen_host_is_loopback(listen: &str) -> bool {
    let host = if let Some(inside) = listen.strip_prefix('[') {
        inside.split(']').next().unwrap_or(inside)
    } else {
        listen.rsplit_once(':').map(|(h, _)| h).unwrap_or(listen)
    };
    host.eq_ignore_ascii_case("localhost")
        || host == "::1"
        || host == "0:0:0:0:0:0:0:1"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

#[cfg(test)]
mod iroh_bind_tests {
    use super::{lan_iroh_bind, listen_host_is_loopback};
    use aqd_control_wire::IrohBind;

    #[test]
    fn listen_loopback_detection() {
        assert!(listen_host_is_loopback("127.0.0.1:8080"));
        assert!(listen_host_is_loopback("localhost:3716"));
        assert!(listen_host_is_loopback("[::1]:8080"));
        assert!(!listen_host_is_loopback("0.0.0.0:8080"));
        assert!(!listen_host_is_loopback("192.168.1.10:8080"));
        assert!(!listen_host_is_loopback("[::]:8080"));
    }

    #[test]
    fn lan_listen_selects_bind() {
        assert_eq!(lan_iroh_bind("127.0.0.1:8080"), IrohBind::Loopback);
        assert_eq!(lan_iroh_bind("0.0.0.0:8080"), IrohBind::Lan);
    }
}
