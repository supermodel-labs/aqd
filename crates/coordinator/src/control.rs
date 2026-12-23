//! Iroh control-plane message routing into gateway state.

use std::sync::Arc;

use aqd_control_wire::{ControlDisconnectHandler, ControlHub, ControlMessageHandler};
use aqd_crypto::{verify_worker_heartbeat, verify_worker_model_manifest};
use aqd_model_package::ModelPackageManifest;
use aqd_proto::{ControlMessage, ModelManifestAnnounce, ReenrollRequired};
use tracing::{info, warn};
use uuid::Uuid;

use crate::hooks::JobInfo;
use crate::scheduler;

use crate::SharedState;

pub fn spawn_control_listener(state: SharedState, hub: Arc<ControlHub>) {
    let handler_state = state.clone();
    let handler: ControlMessageHandler = Arc::new(move |msg| {
        let state = handler_state.clone();
        Box::pin(async move {
            handle_control_message(state, msg).await;
        })
    });
    let disconnect_state = state;
    let on_disconnect: ControlDisconnectHandler = Arc::new(move |worker_id| {
        let state = disconnect_state.clone();
        Box::pin(async move {
            state.write().await.forget_worker(worker_id);
            scheduler::fail_jobs_for_worker(
                &state,
                worker_id,
                "worker disconnected from control plane",
            )
            .await;
        })
    });
    hub.spawn_acceptor(handler, Some(on_disconnect));
}

async fn request_reenroll(state: &SharedState, worker_id: Uuid, reason: &str) {
    warn!(%worker_id, %reason, "requesting worker re-enroll");
    let hub = {
        let s = state.read().await;
        s.control_hub.clone()
    };
    let msg = ControlMessage::ReenrollRequired {
        reenroll: ReenrollRequired {
            reason: reason.to_string(),
        },
    };
    if let Err(err) = hub.send_message(worker_id, msg).await {
        warn!(%worker_id, %err, "failed to send reenroll_required");
    }
}

async fn handle_control_message(state: SharedState, msg: ControlMessage) {
    match msg {
        ControlMessage::Hello { hello } => {
            let registered = {
                let s = state.read().await;
                s.registered.contains_key(&hello.worker_id)
            };
            if !registered {
                request_reenroll(
                    &state,
                    hello.worker_id,
                    "worker connected but not enrolled (gateway may have restarted)",
                )
                .await;
            }
        }
        ControlMessage::Heartbeat { heartbeat } => {
            let (network_id, hooks) = {
                let s = state.read().await;
                (s.network_id, s.hooks.clone())
            };
            if verify_worker_heartbeat(&heartbeat, network_id).is_err() {
                warn!(worker_id = %heartbeat.worker_id, "rejected unsigned heartbeat");
                return;
            }
            let worker_id = heartbeat.worker_id;
            let hb_for_hub = heartbeat.clone();
            // Refresh liveness first under a short-lived lock. The event bus is
            // published off this control read loop below: a slow/stalled publish
            // must never delay `worker_last_seen` (or reading the worker's next
            // token chunks on this same connection), or an actively-working
            // worker would be declared "heartbeat stale".
            let hub = {
                let mut s = state.write().await;
                if !s.registered.contains_key(&worker_id) {
                    drop(s);
                    request_reenroll(&state, worker_id, "heartbeat from unregistered worker").await;
                    return;
                }
                s.workers.insert(worker_id, heartbeat);
                s.worker_last_seen
                    .insert(worker_id, std::time::Instant::now());
                s.control_hub.clone()
            };
            tokio::spawn(async move {
                hooks.worker_heartbeat(&hub, network_id, &hb_for_hub).await;
            });
        }
        ControlMessage::ModelManifest { announce } => {
            accept_model_manifest(&state, announce).await;
        }
        ControlMessage::StageReady { ready } => {
            scheduler::dispatch_stage_ready(ready).await;
        }
        ControlMessage::TokenChunk { chunk } => {
            scheduler::dispatch_token_chunk(chunk).await;
        }
        ControlMessage::PrefillProgress { progress } => {
            scheduler::dispatch_prefill_progress(progress).await;
        }
        ControlMessage::StageComplete { complete } => {
            let (job, assignment) = {
                let s = state.read().await;
                let Some(active) = s.active_jobs.get(&complete.job_id) else {
                    warn!(job_id = %complete.job_id, "stage complete for unknown job");
                    return;
                };
                let assignment = active.stages.get(complete.stage_index as usize).cloned();
                let job = JobInfo {
                    job_id: complete.job_id,
                    model_id: active.model_id.clone(),
                    caller_ref: active.caller_ref.clone(),
                    hub: active.hub.clone(),
                    stages: active.stages.clone(),
                };
                (job, assignment)
            };
            let Some(assignment) = assignment else {
                warn!(
                    job_id = %complete.job_id,
                    stage = complete.stage_index,
                    "stage complete missing assignment"
                );
                return;
            };
            if complete.worker_id != assignment.worker_id {
                warn!(job_id = %complete.job_id, "stage complete worker mismatch");
                return;
            }
            {
                let s = state.read().await;
                let hooks = s.hooks.clone();
                hooks.stage_complete(&s, &job, &complete, &assignment).await;
            }
            let mut s = state.write().await;
            if let Some(job) = s.active_jobs.get_mut(&complete.job_id) {
                if complete.ttft_ms.is_some() {
                    job.worker_ttft_ms = complete.ttft_ms;
                }
            }
        }
        ControlMessage::JobFailed { failed } => {
            scheduler::handle_worker_job_failed(&state, failed).await;
        }
        // Anything else is the hub's (e.g. answers to weight challenges a hosted hub sent).
        message => {
            let (network_id, hooks) = {
                let s = state.read().await;
                (s.network_id, s.hooks.clone())
            };
            hooks.worker_message(network_id, message).await;
        }
    }
}

/// Store the signed manifest an enrolled worker announces right after `Hello`. It arrives before the worker's first
/// heartbeat, so it carries its own key; planning only uses it while the worker's heartbeat lists that model.
async fn accept_model_manifest(state: &crate::SharedState, announce: ModelManifestAnnounce) {
    let mut s = state.write().await;
    let worker_id = announce.worker_id;
    if !s.registered.contains_key(&worker_id) {
        // `Hello` already asked this worker to re-enroll; it announces again on its next connection.
        return;
    }
    if let Err(err) = verify_worker_model_manifest(&announce, s.network_id) {
        warn!(%worker_id, %err, "rejected model manifest");
        return;
    }
    let Some(manifest_json) = announce.manifest_json.as_deref() else {
        info!(
            %worker_id,
            model_id = %announce.model_id,
            reason = announce.missing_reason.as_deref().unwrap_or("not given"),
            "worker has no model manifest; it serves this model single-machine only"
        );
        s.no_manifest.insert((worker_id, announce.model_id));
        return;
    };
    let manifest: ModelPackageManifest = match serde_json::from_str(manifest_json) {
        Ok(m) => m,
        Err(err) => {
            warn!(%worker_id, %err, "unreadable model manifest");
            return;
        }
    };
    if manifest.model_id != announce.model_id || manifest.n_layers == 0 {
        warn!(%worker_id, model_id = %announce.model_id, "model manifest does not describe the model");
        return;
    }
    info!(
        %worker_id,
        model_id = %announce.model_id,
        split_layers = ?manifest.valid_split_layers,
        "model manifest announced"
    );
    s.announced
        .entry(worker_id)
        .or_default()
        .insert(announce.model_id, manifest);
}
