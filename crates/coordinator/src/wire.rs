use std::time::Duration;

use aqd_crypto::{build_wire_edge, GatewayKeys};
use aqd_proto::{StageAssignment, StageWireConfig, WireEdge};
use uuid::Uuid;

use crate::state::GatewayState;

const IROH_ADDR_PREFIX: &str = "iroh:";

fn worker_iroh_id(state: &GatewayState, worker_id: Uuid) -> Option<String> {
    let from_registered = state
        .registered
        .get(&worker_id)
        .map(|w| w.iroh_endpoint_id.clone())
        .filter(|s| !s.is_empty());
    if from_registered.is_some() {
        return from_registered;
    }
    let from_hb = state
        .workers
        .get(&worker_id)
        .map(|w| w.iroh_endpoint_id.clone())
        .filter(|s| !s.is_empty());
    if from_hb.is_some() {
        return from_hb;
    }
    state.workers.get(&worker_id).and_then(|w| {
        w.listen_addr
            .as_ref()
            .filter(|addr| addr.starts_with(IROH_ADDR_PREFIX))
            .cloned()
    })
}

/// Stage 0 (sender): use the same [`WireEdge`] minted once for this hop (see `wire_edges_for_stages`).
pub fn downstream_wire_from_edge(
    edge: &WireEdge,
    downstream_listen_addr: &str,
    hidden_dim: u32,
    downstream_cached_prefix: u32,
) -> StageWireConfig {
    StageWireConfig {
        downstream_addr: Some(downstream_listen_addr.to_string()),
        upstream_addr: None,
        hidden_dim,
        prefill_chunk_tokens: 64,
        is_final_stage: false,
        upstream_worker_id: None,
        downstream_worker_id: Some(edge.receiver_worker_id),
        wire_auth: Some(edge.wire_auth.clone()),
        wire_edges: vec![edge.clone()],
        downstream_cached_prefix,
    }
}

/// Final stage receiver: same hop token as upstream sender so activation `wire_auth` matches.
pub fn final_wire_from_edge(
    edge: &WireEdge,
    hidden_dim: u32,
    all_edges: Vec<WireEdge>,
) -> StageWireConfig {
    StageWireConfig {
        downstream_addr: None,
        upstream_addr: None,
        hidden_dim,
        prefill_chunk_tokens: 64,
        is_final_stage: true,
        upstream_worker_id: Some(edge.sender_worker_id),
        downstream_worker_id: None,
        wire_auth: Some(edge.wire_auth.clone()),
        wire_edges: all_edges,
        downstream_cached_prefix: 0,
    }
}

pub fn wire_edges_for_stages(
    keys: &GatewayKeys,
    job_id: Uuid,
    stages: &[StageAssignment],
    state: &GatewayState,
    ttl: Duration,
) -> Vec<WireEdge> {
    let mut edges = Vec::new();
    for i in 0..stages.len().saturating_sub(1) {
        let from = &stages[i];
        let to = &stages[i + 1];
        let Some(from_iroh) = worker_iroh_id(state, from.worker_id) else {
            continue;
        };
        let Some(to_iroh) = worker_iroh_id(state, to.worker_id) else {
            continue;
        };
        edges.push(build_wire_edge(
            keys,
            job_id,
            i as u32,
            (i + 1) as u32,
            from.worker_id,
            to.worker_id,
            &from_iroh,
            &to_iroh,
            ttl,
        ));
    }
    edges
}
