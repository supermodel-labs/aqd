//! Topology planner: single-node-first, RTT-aware layer-split, N-way, and MoE placement.

use std::collections::HashMap;

use aqd_model_package::{
    KvCacheDtype, ModelPackageManifest, DEFAULT_KV_CACHE_DTYPE,
};
use aqd_proto::{PlanKind, StageAssignment, WorkerHeartbeat};

use crate::state::{ActiveJob, RegisteredWorker};
use crate::catalog::Trust;
use uuid::Uuid;

/// Default ceiling on worker round-trip time for the stages of one split (a LAN is well under it).
pub const DEFAULT_MAX_STAGE_RTT_MS: u32 = 80;

#[derive(Debug, Clone)]
pub enum InferencePlan {
    SingleNode {
        worker_id: Uuid,
    },
    LayerSplit {
        stages: Vec<StageAssignment>,
        plan_kind: PlanKind,
    },
    MoeSplit {
        stages: Vec<StageAssignment>,
    },
}

#[derive(Debug, Clone)]
pub struct PlannerConfig {
    pub n_ctx: u32,
    pub force_split: bool,
    pub max_stages: u32,
    /// Ceiling on worker round-trip time for the stages of one split; `None` = no limit.
    pub max_stage_rtt_ms: Option<u32>,
    /// B1: prefer this worker when it still fits and is alive.
    pub preferred_worker_id: Option<Uuid>,
    /// B1: prefer this pipeline (stage index → worker) for layer splits when workers still fit.
    pub preferred_pipeline: Option<Vec<Uuid>>,
    /// F1: distribute experts across workers (requires expert_shards artifacts).
    pub force_moe_split: bool,
}

impl Default for PlannerConfig {
    fn default() -> Self {
        Self {
            n_ctx: 4096,
            force_split: false,
            max_stages: 4,
            max_stage_rtt_ms: Some(DEFAULT_MAX_STAGE_RTT_MS),
            preferred_worker_id: None,
            preferred_pipeline: None,
            force_moe_split: false,
        }
    }
}

fn eligible_workers<'a>(
    workers: &'a HashMap<Uuid, WorkerHeartbeat>,
    registered: &HashMap<Uuid, RegisteredWorker>,
    packages: &[ModelPackageManifest],
    trusted: Trust<'_>,
) -> Vec<&'a WorkerHeartbeat> {
    workers
        .values()
        .filter(|w| {
            w.model_inventory.iter().any(|entry| {
                // The hub decides trust (hosted hubs: weight integrity and attestation; LAN: everyone).
                packages
                    .iter()
                    .any(|manifest| entry.model_id == manifest.model_id)
                    && trusted(w, entry)
            }) && registered.contains_key(&w.worker_id)
        })
        .collect()
}

/// In-flight stage assignments per worker (from gateway `active_jobs`).
pub fn worker_load_counts(active_jobs: &HashMap<Uuid, ActiveJob>) -> HashMap<Uuid, usize> {
    let mut counts = HashMap::new();
    for job in active_jobs.values() {
        for stage in &job.stages {
            *counts.entry(stage.worker_id).or_insert(0) += 1;
        }
    }
    counts
}

fn compare_workers_for_planning(
    a: &WorkerHeartbeat,
    b: &WorkerHeartbeat,
    worker_load: &HashMap<Uuid, usize>,
) -> std::cmp::Ordering {
    let la = worker_load.get(&a.worker_id).copied().unwrap_or(0);
    let lb = worker_load.get(&b.worker_id).copied().unwrap_or(0);
    match lb.cmp(&la) {
        std::cmp::Ordering::Equal => {}
        other => return other,
    }
    a.available_bytes.cmp(&b.available_bytes)
}

fn best_worker(
    candidates: &[&WorkerHeartbeat],
    worker_load: &HashMap<Uuid, usize>,
) -> Option<Uuid> {
    candidates
        .iter()
        .max_by(|a, b| compare_workers_for_planning(a, b, worker_load))
        .map(|w| w.worker_id)
}

fn try_single_node(
    candidates: &[&WorkerHeartbeat],
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    worker_load: &HashMap<Uuid, usize>,
    preferred: Option<Uuid>,
) -> Option<Uuid> {
    let fitting: Vec<&WorkerHeartbeat> = candidates
        .iter()
        .filter(|w| worker_fits_single_node(w, registered, manifest))
        .copied()
        .collect();
    if let Some(pref) = preferred {
        if fitting.iter().any(|w| w.worker_id == pref) {
            return Some(pref);
        }
    }
    best_worker(&fitting, worker_load)
}

fn inventory_entry<'a>(
    w: &'a WorkerHeartbeat,
    model_id: &str,
) -> Option<&'a aqd_proto::ModelInventoryEntry> {
    w.model_inventory.iter().find(|e| e.model_id == model_id)
}

fn layers_on_worker(w: &WorkerHeartbeat, manifest: &ModelPackageManifest) -> (u32, u32) {
    let Some(entry) = inventory_entry(w, &manifest.model_id) else {
        return (0, manifest.n_layers.saturating_sub(1));
    };
    match (entry.layer_start, entry.layer_end) {
        (Some(start), Some(end)) => (start, end),
        _ => (0, manifest.n_layers.saturating_sub(1)),
    }
}

fn kv_dtype_for_worker(
    registered: &HashMap<Uuid, RegisteredWorker>,
    worker_id: Uuid,
) -> KvCacheDtype {
    registered
        .get(&worker_id)
        .map(RegisteredWorker::kv_cache_dtype)
        .unwrap_or(DEFAULT_KV_CACHE_DTYPE)
}

/// Resident `bytes_loaded` + KV at the worker's enroll-time cache dtype (default Q8).
///
/// Using loaded bytes (not catalog `total_bytes`) avoids rejecting full-node workers after KV8
/// auto-ctx grows `n_ctx_max` and catalog weight estimates disagree slightly with the GGUF on disk.
fn required_bytes_for_worker(
    w: &WorkerHeartbeat,
    manifest: &ModelPackageManifest,
    n_ctx: u32,
    dtype: KvCacheDtype,
) -> u64 {
    let entry = inventory_entry(w, &manifest.model_id);
    let (layer_start, layer_end) = layers_on_worker(w, manifest);
    let weights = entry
        .map(|e| e.bytes_loaded)
        .unwrap_or_else(|| manifest.estimate_weight_bytes(layer_start, layer_end));
    let kv = manifest.estimate_kv_bytes_for_range(layer_start, layer_end, n_ctx, dtype);
    ((weights + kv) as f64 * 1.12) as u64
}

/// Memory check for an already-joined worker: resident `bytes_loaded` + KV at the
/// worker's enroll-time cache dtype (default Q8). Same shape as the old FP16 plan
/// (`available_bytes >= weights + KV`), with dtype taken from registration.
fn worker_fits_single_node(
    w: &WorkerHeartbeat,
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
) -> bool {
    let n_ctx = w.n_ctx_max.max(512);
    let dtype = kv_dtype_for_worker(registered, w.worker_id);
    w.available_bytes >= required_bytes_for_worker(w, manifest, n_ctx, dtype)
}

fn stage_memory_ok(
    w: &WorkerHeartbeat,
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    layer_start: u32,
    layer_end: u32,
) -> bool {
    let dtype = kv_dtype_for_worker(registered, w.worker_id);
    let need = required_bytes_for_stage_worker(w, manifest, layer_start, layer_end, dtype);
    w.available_bytes >= need
}

fn rtt_ok(a: &WorkerHeartbeat, b: &WorkerHeartbeat, max_stage_rtt_ms: Option<u32>) -> bool {
    let Some(limit) = max_stage_rtt_ms else {
        return true;
    };
    match (a.rtt_ms, b.rtt_ms) {
        (Some(ra), Some(rb)) => ra <= limit && rb <= limit,
        _ => true,
    }
}

/// Workers that joined with `--split N` (only they accept tasks for stage N).
fn workers_for_pipeline_stage<'a>(
    candidates: &[&'a WorkerHeartbeat],
    stage: u32,
) -> Vec<&'a WorkerHeartbeat> {
    candidates
        .iter()
        .filter(|w| w.pipeline_stage == Some(stage))
        .copied()
        .collect()
}

/// Stage-index workers only accept layer-split tasks for their stage, never SingleNode.
fn single_node_eligible<'a>(candidates: &[&'a WorkerHeartbeat]) -> Vec<&'a WorkerHeartbeat> {
    candidates
        .iter()
        .filter(|w| w.pipeline_stage.is_none())
        .copied()
        .collect()
}

/// Smallest worker context among stages selected by the plan.
pub fn n_ctx_for_plan(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    plan: &InferencePlan,
    fallback: u32,
) -> u32 {
    let stage_workers = match plan {
        InferencePlan::SingleNode { worker_id } => {
            vec![workers.get(worker_id).map(|w| w.n_ctx_max)]
        }
        InferencePlan::LayerSplit { stages, .. } | InferencePlan::MoeSplit { stages } => stages
            .iter()
            .map(|stage| workers.get(&stage.worker_id).map(|w| w.n_ctx_max))
            .collect(),
    };
    stage_workers
        .into_iter()
        .flatten()
        .min()
        .unwrap_or(fallback)
}

#[cfg(test)]
fn plan_inference(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    config: &PlannerConfig,
    trusted: Trust<'_>,
    worker_load: &HashMap<Uuid, usize>,
) -> Option<InferencePlan> {
    plan_inference_packages(
        workers,
        registered,
        std::slice::from_ref(manifest),
        config,
        trusted,
        worker_load,
    )
}

/// Plan inference: single-node if any worker fits; else split by memory.
/// Workers may match any serving package (GGUF or MLX).
///
/// `trusted` is the hub's call on each worker (see [`crate::Hooks::worker_trusted`]).
pub fn plan_inference_packages(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    registered: &HashMap<Uuid, RegisteredWorker>,
    packages: &[ModelPackageManifest],
    config: &PlannerConfig,
    trusted: Trust<'_>,
    worker_load: &HashMap<Uuid, usize>,
) -> Option<InferencePlan> {
    let manifest = aqd_model_package::primary_package(packages)?;
    let candidates = eligible_workers(workers, registered, packages, trusted);
    if candidates.is_empty() {
        return None;
    }

    if manifest.is_moe() {
        if !config.force_split && !config.force_moe_split {
            if let Some(wid) = try_single_node(
                &candidates,
                registered,
                manifest,
                worker_load,
                config.preferred_worker_id,
            ) {
                return Some(InferencePlan::SingleNode { worker_id: wid });
            }
        }
        if config.force_moe_split && !manifest.expert_shards.is_empty() {
            return plan_moe(
                workers,
                registered,
                packages,
                manifest,
                trusted,
                worker_load,
            );
        }
        return plan_layer_split(
            workers,
            registered,
            packages,
            manifest,
            config,
            trusted,
            worker_load,
        );
    }

    // Prefer a whole-model single node whenever an unstaged worker fits, even if
    // a staged layer-split pair is also online. Split only when nothing fits alone
    // (or force_split is set).
    //
    // Fit uses each worker's loaded bytes + KV at that worker's reported cache dtype
    // (not a single catalog required_bytes for planning_n_ctx), so KV8 auto-ctx growth
    // does not reject an already-joined full node.
    if !config.force_split {
        let single = single_node_eligible(&candidates);
        if let Some(wid) = try_single_node(
            &single,
            registered,
            manifest,
            worker_load,
            config.preferred_worker_id,
        ) {
            return Some(InferencePlan::SingleNode { worker_id: wid });
        }
    }

    plan_layer_split(
        workers,
        registered,
        packages,
        manifest,
        config,
        trusted,
        worker_load,
    )
}

fn layer_split_pair_fits(
    w0_hb: &WorkerHeartbeat,
    w1_hb: &WorkerHeartbeat,
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    max_stage_rtt_ms: Option<u32>,
) -> bool {
    if !rtt_ok(w0_hb, w1_hb, max_stage_rtt_ms) {
        return false;
    }
    let last_layer = manifest.n_layers.saturating_sub(1);
    let split_at = manifest.default_split_layer();
    stage_memory_ok(w0_hb, registered, manifest, 0, split_at.saturating_sub(1))
        && stage_memory_ok(w1_hb, registered, manifest, split_at, last_layer)
}

fn required_bytes_for_stage_worker(
    w: &WorkerHeartbeat,
    manifest: &ModelPackageManifest,
    layer_start: u32,
    layer_end: u32,
    dtype: KvCacheDtype,
) -> u64 {
    let n_ctx = w.n_ctx_max.max(512);
    let entry = inventory_entry(w, &manifest.model_id);
    let weights = if let Some(entry) = entry {
        // Staged workers load one shard; prefer resident bytes when present.
        entry.bytes_loaded
    } else if let Some(shard) = manifest.shard_covering_layers(layer_start, layer_end) {
        shard.bytes
    } else {
        manifest.estimate_weight_bytes(layer_start, layer_end)
    };
    let kv = manifest.estimate_kv_bytes_for_range(layer_start, layer_end, n_ctx, dtype);
    ((weights + kv) as f64 * 1.12) as u64
}

fn try_pinned_two_stage_split(
    stage0_pool: &[&WorkerHeartbeat],
    stage1_pool: &[&WorkerHeartbeat],
    candidates: &[&WorkerHeartbeat],
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    config: &PlannerConfig,
) -> Option<(Uuid, Uuid)> {
    let pipeline = config.preferred_pipeline.as_ref()?;
    if pipeline.len() < 2 {
        return None;
    }
    let w0 = pipeline[0];
    let w1 = pipeline[1];
    if w0 == w1 {
        return None;
    }
    if !stage0_pool.iter().any(|w| w.worker_id == w0) {
        return None;
    }
    if !stage1_pool.iter().any(|w| w.worker_id == w1) {
        return None;
    }
    let w0_hb = candidates.iter().find(|w| w.worker_id == w0)?;
    let w1_hb = candidates.iter().find(|w| w.worker_id == w1)?;
    if !layer_split_pair_fits(w0_hb, w1_hb, registered, manifest, config.max_stage_rtt_ms) {
        return None;
    }
    Some((w0, w1))
}

fn plan_layer_split(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    registered: &HashMap<Uuid, RegisteredWorker>,
    packages: &[ModelPackageManifest],
    manifest: &ModelPackageManifest,
    config: &PlannerConfig,
    trusted: Trust<'_>,
    worker_load: &HashMap<Uuid, usize>,
) -> Option<InferencePlan> {
    let candidates = eligible_workers(workers, registered, packages, trusted);
    if candidates.is_empty() {
        return None;
    }

    let mut sorted = candidates.clone();
    sorted.sort_by(|a, b| compare_workers_for_planning(b, a, worker_load));

    let stage_count = config
        .max_stages
        .min(manifest.valid_split_layers.len() as u32 + 1);
    let stage_count = stage_count.max(2).min(sorted.len() as u32);

    if stage_count >= 3 && manifest.valid_split_layers.len() >= 2 {
        if let Some(stages) = plan_n_way(
            &sorted,
            registered,
            manifest,
            config.n_ctx,
            stage_count as usize,
            config.max_stage_rtt_ms,
            config.preferred_pipeline.as_deref(),
        ) {
            return Some(InferencePlan::LayerSplit {
                stages,
                plan_kind: PlanKind::LayerSplit,
            });
        }
    }

    let stage0_pool = workers_for_pipeline_stage(&candidates, 0);
    let stage1_pool = workers_for_pipeline_stage(&candidates, 1);
    if stage0_pool.is_empty() || stage1_pool.is_empty() {
        tracing::warn!(
            stage0 = stage0_pool.len(),
            stage1 = stage1_pool.len(),
            "layer split needs one worker enrolled per pipeline_stage 0 and 1 (--split)"
        );
        return None;
    }

    let (w0, w1) = if let Some(pair) = try_pinned_two_stage_split(
        &stage0_pool,
        &stage1_pool,
        &candidates,
        registered,
        manifest,
        config,
    ) {
        pair
    } else {
        let w0 = best_worker(&stage0_pool, worker_load)?;
        let w1 = best_worker(&stage1_pool, worker_load)?;
        if w0 == w1 {
            return None;
        }
        let w0_hb = candidates.iter().find(|w| w.worker_id == w0)?;
        let w1_hb = candidates.iter().find(|w| w.worker_id == w1)?;
        if !layer_split_pair_fits(w0_hb, w1_hb, registered, manifest, config.max_stage_rtt_ms) {
            return None;
        }
        (w0, w1)
    };

    let split_at = manifest.default_split_layer();
    let last_layer = manifest.n_layers.saturating_sub(1);

    Some(InferencePlan::LayerSplit {
        plan_kind: PlanKind::LayerSplit,
        stages: vec![
            StageAssignment {
                worker_id: w0,
                layer_start: 0,
                layer_end: split_at.saturating_sub(1),
                expert_start: None,
                expert_end: None,
            },
            StageAssignment {
                worker_id: w1,
                layer_start: split_at,
                layer_end: last_layer,
                expert_start: None,
                expert_end: None,
            },
        ],
    })
}

fn build_n_way_stages_from_pipeline(
    pipeline: &[Uuid],
    boundaries: &[u32],
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    max_stage_rtt_ms: Option<u32>,
    candidates: &[&WorkerHeartbeat],
) -> Option<Vec<StageAssignment>> {
    let stage_count = boundaries.len().saturating_sub(1);
    if pipeline.len() != stage_count {
        return None;
    }

    let mut heartbeats = Vec::with_capacity(stage_count);
    for (stage_index, &worker_id) in pipeline.iter().enumerate() {
        let hb = candidates.iter().find(|w| w.worker_id == worker_id)?;
        if hb.pipeline_stage != Some(stage_index as u32) {
            return None;
        }
        heartbeats.push(*hb);
    }

    let mut stages = Vec::with_capacity(stage_count);
    for (i, window) in boundaries.windows(2).enumerate() {
        let layer_start = window[0];
        let layer_end = window[1].saturating_sub(1);
        let worker = heartbeats[i];
        if !stage_memory_ok(worker, registered, manifest, layer_start, layer_end) {
            return None;
        }
        if i > 0 && !rtt_ok(heartbeats[i - 1], worker, max_stage_rtt_ms) {
            return None;
        }
        stages.push(StageAssignment {
            worker_id: worker.worker_id,
            layer_start,
            layer_end,
            expert_start: None,
            expert_end: None,
        });
    }
    Some(stages)
}

fn plan_n_way(
    sorted: &[&WorkerHeartbeat],
    registered: &HashMap<Uuid, RegisteredWorker>,
    manifest: &ModelPackageManifest,
    _fallback_n_ctx: u32,
    stage_count: usize,
    max_stage_rtt_ms: Option<u32>,
    preferred_pipeline: Option<&[Uuid]>,
) -> Option<Vec<StageAssignment>> {
    let splits: Vec<u32> = manifest
        .valid_split_layers
        .iter()
        .copied()
        .take(stage_count.saturating_sub(1))
        .collect();
    if splits.is_empty() {
        return None;
    }

    let last = manifest.n_layers.saturating_sub(1);
    let mut boundaries = vec![0];
    boundaries.extend(splits);
    boundaries.push(last + 1);

    if boundaries.len().saturating_sub(1) > sorted.len() {
        return None;
    }

    if let Some(pipeline) = preferred_pipeline {
        if pipeline.len() == boundaries.len().saturating_sub(1) {
            if let Some(stages) = build_n_way_stages_from_pipeline(
                pipeline,
                &boundaries,
                registered,
                manifest,
                max_stage_rtt_ms,
                sorted,
            ) {
                return Some(stages);
            }
        }
    }

    let mut stages = Vec::new();
    for (i, window) in boundaries.windows(2).enumerate() {
        let layer_start = window[0];
        let layer_end = window[1].saturating_sub(1);
        let worker = sorted.get(i)?;
        if !stage_memory_ok(worker, registered, manifest, layer_start, layer_end) {
            return None;
        }
        if i > 0 && !rtt_ok(sorted[i - 1], worker, max_stage_rtt_ms) {
            return None;
        }
        stages.push(StageAssignment {
            worker_id: worker.worker_id,
            layer_start,
            layer_end,
            expert_start: None,
            expert_end: None,
        });
    }
    Some(stages)
}

fn plan_moe(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    registered: &HashMap<Uuid, RegisteredWorker>,
    packages: &[ModelPackageManifest],
    manifest: &ModelPackageManifest,
    trusted: Trust<'_>,
    worker_load: &HashMap<Uuid, usize>,
) -> Option<InferencePlan> {
    let moe = manifest.moe_layers.first()?;
    let num_experts = moe.num_experts;
    if num_experts == 0 {
        return None;
    }

    let candidates = eligible_workers(workers, registered, packages, trusted);
    if candidates.is_empty() {
        return None;
    }
    let mut sorted = candidates.clone();
    sorted.sort_by(|a, b| compare_workers_for_planning(b, a, worker_load));

    let experts_per_worker = (num_experts as usize).div_ceil(sorted.len()).max(1);
    let mut stages = Vec::new();
    let mut expert = 0u32;

    for w in &sorted {
        if expert >= num_experts {
            break;
        }
        let expert_end = (expert + experts_per_worker as u32 - 1).min(num_experts - 1);
        let need = manifest.required_bytes_for_experts(expert, expert_end);
        if w.available_bytes < need {
            continue;
        }
        stages.push(StageAssignment {
            worker_id: w.worker_id,
            layer_start: moe.layer_index,
            layer_end: moe.layer_index,
            expert_start: Some(expert),
            expert_end: Some(expert_end),
        });
        expert = expert_end + 1;
    }

    if expert < num_experts || stages.is_empty() {
        return None;
    }

    Some(InferencePlan::MoeSplit { stages })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_proto::ModelInventoryEntry;
    use chrono::Utc;

    fn hb(
        id: Uuid,
        avail: u64,
        model_id: &str,
        pipeline_stage: Option<u32>,
        weight_sha256: Option<String>,
    ) -> WorkerHeartbeat {
        WorkerHeartbeat {
            worker_id: id,
            network_id: Uuid::new_v4(),
            hostname: "test".into(),
            available_bytes: avail,
            backend: "metal".into(),
            n_ctx_max: 4096,
            listen_addr: None,
            rtt_ms: None,
            model_inventory: vec![ModelInventoryEntry {
                model_id: model_id.into(),
                bytes_loaded: 491_400_032,
                layer_start: None,
                layer_end: None,
                expert_start: None,
                expert_end: None,
                n_layers: Some(24),
                hidden_dim: Some(896),
                n_kv_heads: Some(2),
                gguf_path: None,
                shard_path: None,
                weight_sha256,
            }],
            sent_at: Utc::now(),
            pipeline_stage,
            worker_public_key: String::new(),
            iroh_endpoint_id: String::new(),
            signature: String::new(),
        }
    }

    fn qwen_manifest() -> ModelPackageManifest {
        let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
        ModelPackageManifest::from_json_str(json).unwrap()
    }

    fn test_manifest(model_id: &str) -> ModelPackageManifest {
        let mut manifest = qwen_manifest();
        manifest.model_id = model_id.to_string();
        manifest
    }

    /// Every worker trusted, as after a successful attestation.
    fn test_attestation(
        _workers: &HashMap<Uuid, WorkerHeartbeat>,
        _model_id: &str,
    ) -> impl Fn(&WorkerHeartbeat, &aqd_proto::ModelInventoryEntry) -> bool {
        |_, _| true
    }

    fn shard_digest(manifest: &ModelPackageManifest) -> String {
        manifest.shards[0].sha256.clone().unwrap()
    }

    fn test_registered(
        workers: &HashMap<Uuid, WorkerHeartbeat>,
    ) -> HashMap<Uuid, RegisteredWorker> {
        workers
            .keys()
            .map(|&worker_id| {
                (
                    worker_id,
                    RegisteredWorker {
                        iroh_endpoint_id: String::new(),
                        pipeline_stage: workers.get(&worker_id).and_then(|w| w.pipeline_stage),
                        claims: serde_json::Value::Null,
                        cache_type: DEFAULT_KV_CACHE_DTYPE.to_string(),
                    },
                )
            })
            .collect()
    }

    fn public_planner_config() -> PlannerConfig {
        PlannerConfig::default()
    }

    fn plan_for(
        workers: &HashMap<Uuid, WorkerHeartbeat>,
        manifest: &ModelPackageManifest,
        config: &PlannerConfig,
        worker_load: &HashMap<Uuid, usize>,
    ) -> Option<InferencePlan> {
        let attestation = test_attestation(workers, &manifest.model_id);
        let registered = test_registered(workers);
        let config = config.clone();
        plan_inference(
            workers,
            &registered,
            manifest,
            &config,
            &attestation,
            worker_load,
        )
    }

    #[test]
    fn single_node_when_worker_fits() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let id = Uuid::new_v4();
        workers.insert(
            id,
            hb(
                id,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest),
            ),
        );
        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(plan, InferencePlan::SingleNode { .. }));
    }

    #[test]
    fn split_when_staged_workers_enrolled() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        workers.insert(
            a,
            hb(
                a,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                Some(0),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            b,
            hb(
                b,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                Some(1),
                Some(digest),
            ),
        );
        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(plan, InferencePlan::LayerSplit { .. }));
    }

    #[test]
    fn kv8_full_node_fits_using_loaded_bytes_not_catalog_total() {
        // Reproduces post-KV8 failure: auto-ctx grows n_ctx_max; catalog total_bytes is a bit
        // higher than bytes_loaded; catalog-based required_bytes rejects, loaded-based accepts.
        let mut manifest = qwen_manifest();
        manifest.total_bytes = 600_000_000; // inflated catalog estimate
        let digest = shard_digest(&manifest);
        let id = Uuid::new_v4();
        let n_ctx = 16_384u32;
        let loaded = 491_400_032u64;
        let kv = manifest.estimate_kv_bytes_with_dtype(
            n_ctx,
            manifest.n_layers,
            aqd_model_package::DEFAULT_KV_CACHE_DTYPE,
        );
        let need_loaded = ((loaded + kv) as f64 * 1.12) as u64;
        let need_catalog = manifest.required_bytes_single_node(n_ctx);
        assert!(
            need_catalog > need_loaded,
            "test setup: catalog required should exceed loaded-based required"
        );

        let mut workers = HashMap::new();
        let mut heartbeat = hb(
            id,
            need_loaded, // fits loaded+kv@dtype, not catalog+kv
            &manifest.model_id,
            None,
            Some(digest),
        );
        heartbeat.n_ctx_max = n_ctx;
        heartbeat.model_inventory[0].bytes_loaded = loaded;
        workers.insert(id, heartbeat);

        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig::default(),
            &HashMap::new(),
        );
        assert!(
            matches!(plan, Some(InferencePlan::SingleNode { worker_id }) if worker_id == id),
            "expected SingleNode, got {plan:?} (catalog_need={need_catalog} loaded_need={need_loaded})"
        );
    }

    #[test]
    fn sparse_kv_layers_full_node_fits_without_stage_index() {
        // Qwen3.8-style hybrid attention: 16 of 64 layers keep a full KV cache.
        // Join-time memory uses kv_layer_count; the planner used to estimate KV
        // from the transformer span (64), reject SingleNode, then 503 because a
        // full worker has no --split 0/1 pair.
        let mut manifest = qwen_manifest();
        manifest.n_layers = 64;
        manifest.hidden_dim = 5120;
        manifest.n_kv_heads = 4;
        manifest.n_attn_heads = Some(24);
        manifest.head_dim = Some(256);
        manifest.head_dim_v = Some(256);
        manifest.kv_layers = (0..16).map(|i| i * 4 + 3).collect();
        manifest.shards[0].layer_end = 63;
        let digest = shard_digest(&manifest);

        let id = Uuid::new_v4();
        let n_ctx = 32_768u32;
        let loaded = 16_839_537_536u64;
        let dtype = aqd_model_package::DEFAULT_KV_CACHE_DTYPE;
        let sparse_kv =
            manifest.estimate_kv_bytes_with_dtype(n_ctx, manifest.kv_layer_count(0, 63), dtype);
        let dense_kv = manifest.estimate_kv_bytes_with_dtype(n_ctx, manifest.n_layers, dtype);
        let sparse_need = ((loaded + sparse_kv) as f64 * 1.12) as u64;
        let dense_need = ((loaded + dense_kv) as f64 * 1.12) as u64;
        assert!(
            sparse_need < dense_need,
            "test setup: sparse KV required should be below dense-layer KV required"
        );

        let mut workers = HashMap::new();
        let mut heartbeat = hb(id, sparse_need, &manifest.model_id, None, Some(digest));
        heartbeat.n_ctx_max = n_ctx;
        heartbeat.model_inventory[0].bytes_loaded = loaded;
        heartbeat.model_inventory[0].n_layers = Some(manifest.n_layers);
        workers.insert(id, heartbeat);

        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig::default(),
            &HashMap::new(),
        );
        assert!(
            matches!(plan, Some(InferencePlan::SingleNode { worker_id }) if worker_id == id),
            "expected SingleNode, got {plan:?} (sparse_need={sparse_need} dense_need={dense_need})"
        );
    }

    #[test]
    fn required_bytes_use_registered_cache_type() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let id = Uuid::new_v4();
        let mut workers = HashMap::new();
        workers.insert(id, hb(id, 0, &manifest.model_id, None, Some(digest)));
        let mut registered = test_registered(&workers);
        let w = workers.get(&id).unwrap();
        let n_ctx = w.n_ctx_max.max(512);

        let q8 = required_bytes_for_worker(w, &manifest, n_ctx, KvCacheDtype::Q8_0);
        registered.get_mut(&id).unwrap().cache_type = "f16".into();
        let f16 = required_bytes_for_worker(
            w,
            &manifest,
            n_ctx,
            registered.get(&id).unwrap().kv_cache_dtype(),
        );
        assert!(f16 > q8, "f16 KV estimate should exceed q8 ({f16} vs {q8})");
        assert_eq!(kv_dtype_for_worker(&registered, id), KvCacheDtype::F16);
    }

    #[test]
    fn single_node_preferred_over_staged_split_when_unstaged_fits() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let staged0 = Uuid::new_v4();
        let staged1 = Uuid::new_v4();
        let full = Uuid::new_v4();
        workers.insert(
            staged0,
            hb(
                staged0,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                Some(0),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            staged1,
            hb(
                staged1,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                Some(1),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            full,
            hb(
                full,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest),
            ),
        );
        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig::default(),
            &HashMap::new(),
        )
        .unwrap();
        match plan {
            InferencePlan::SingleNode { worker_id } => assert_eq!(worker_id, full),
            other => panic!("expected SingleNode on unstaged worker, got {other:?}"),
        }
    }

    #[test]
    fn split_when_forced() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let a = Uuid::new_v4();
        let b = Uuid::new_v4();
        workers.insert(
            a,
            hb(
                a,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                Some(0),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            b,
            hb(
                b,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                Some(1),
                Some(digest),
            ),
        );
        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig {
                n_ctx: 4096,
                force_split: true,
                max_stages: 2,
                max_stage_rtt_ms: Some(DEFAULT_MAX_STAGE_RTT_MS),
                ..Default::default()
            },
            &HashMap::new(),
        )
        .unwrap();
        if let InferencePlan::LayerSplit { stages, .. } = plan {
            assert_eq!(stages.len(), 2);
        } else {
            panic!("expected layer split");
        }
    }

    #[test]
    fn moe_single_node_when_worker_fits() {
        let mut manifest = qwen_manifest();
        manifest.model_id = "moe-model".into();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let id = Uuid::new_v4();
        workers.insert(
            id,
            hb(id, 32 * 1024 * 1024 * 1024, "moe-model", None, Some(digest)),
        );
        manifest.moe_layers = vec![aqd_model_package::MoeLayerConfig {
            layer_index: 8,
            num_experts: 8,
            experts_per_token: 2,
        }];
        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig::default(),
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(plan, InferencePlan::SingleNode { .. }));
    }

    #[test]
    fn preferred_worker_used_when_fits() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let preferred = Uuid::new_v4();
        let other = Uuid::new_v4();
        workers.insert(
            preferred,
            hb(
                preferred,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest.clone()),
            ),
        );
        workers.insert(
            other,
            hb(
                other,
                64 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest),
            ),
        );
        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig {
                preferred_worker_id: Some(preferred),
                ..Default::default()
            },
            &HashMap::new(),
        )
        .unwrap();
        if let InferencePlan::SingleNode { worker_id } = plan {
            assert_eq!(worker_id, preferred);
        } else {
            panic!("expected single node on preferred worker");
        }
    }

    #[test]
    fn preferred_pipeline_used_for_layer_split() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let pinned0 = Uuid::new_v4();
        let pinned1 = Uuid::new_v4();
        let beefy0 = Uuid::new_v4();
        let beefy1 = Uuid::new_v4();
        let model = "qwen2.5-0.5b-instruct-q4_k_m";
        workers.insert(
            pinned0,
            hb(
                pinned0,
                32 * 1024 * 1024 * 1024,
                model,
                Some(0),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            pinned1,
            hb(
                pinned1,
                32 * 1024 * 1024 * 1024,
                model,
                Some(1),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            beefy0,
            hb(
                beefy0,
                64 * 1024 * 1024 * 1024,
                model,
                Some(0),
                Some(digest.clone()),
            ),
        );
        workers.insert(
            beefy1,
            hb(
                beefy1,
                64 * 1024 * 1024 * 1024,
                model,
                Some(1),
                Some(digest),
            ),
        );

        let base = PlannerConfig {
            n_ctx: 4096,
            force_split: true,
            max_stages: 2,
            max_stage_rtt_ms: Some(DEFAULT_MAX_STAGE_RTT_MS),
            ..Default::default()
        };
        let unpinned = plan_for(&workers, &manifest, &base, &HashMap::new()).unwrap();
        let InferencePlan::LayerSplit {
            stages: default_stages,
            ..
        } = unpinned
        else {
            panic!("expected layer split");
        };
        assert_eq!(default_stages[0].worker_id, beefy0);
        assert_eq!(default_stages[1].worker_id, beefy1);

        let pinned = plan_for(
            &workers,
            &manifest,
            &PlannerConfig {
                preferred_pipeline: Some(vec![pinned0, pinned1]),
                ..base
            },
            &HashMap::new(),
        )
        .unwrap();
        let InferencePlan::LayerSplit {
            stages: pinned_stages,
            ..
        } = pinned
        else {
            panic!("expected layer split");
        };
        assert_eq!(pinned_stages[0].worker_id, pinned0);
        assert_eq!(pinned_stages[1].worker_id, pinned1);
    }

    #[test]
    fn moe_plan_assigns_experts() {
        let mut manifest = qwen_manifest();
        manifest.model_id = "moe-model".into();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        for _ in 0..4 {
            let id = Uuid::new_v4();
            workers.insert(
                id,
                hb(
                    id,
                    8 * 1024 * 1024 * 1024,
                    "moe-model",
                    None,
                    Some(digest.clone()),
                ),
            );
        }
        manifest.moe_layers = vec![aqd_model_package::MoeLayerConfig {
            layer_index: 8,
            num_experts: 8,
            experts_per_token: 2,
        }];
        manifest.expert_shards = (0..8)
            .map(|i| aqd_model_package::ExpertShardRef {
                expert_index: i,
                path: format!("expert-{i}.gguf"),
                bytes: 100_000_000,
            })
            .collect();

        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig {
                force_moe_split: true,
                ..Default::default()
            },
            &HashMap::new(),
        )
        .unwrap();
        if let InferencePlan::MoeSplit { stages } = plan {
            assert!(!stages.is_empty());
            let covered: u32 = stages
                .iter()
                .filter_map(|s| s.expert_end.map(|e| e - s.expert_start.unwrap_or(0) + 1))
                .sum();
            assert_eq!(covered, 8);
        } else {
            panic!("expected moe split");
        }
    }

    #[test]
    fn excludes_workers_the_hub_does_not_trust() {
        let mut manifest = qwen_manifest();
        let digest = shard_digest(&manifest);

        let mut workers = HashMap::new();
        let good = Uuid::new_v4();
        let bad = Uuid::new_v4();
        workers.insert(
            good,
            hb(
                good,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest.clone()),
            ),
        );
        workers.insert(
            bad,
            hb(
                bad,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some("0".repeat(64)),
            ),
        );

        // The hub's trust check (here: weights match the package digest) decides; the planner only applies it.
        let trusted = |_: &WorkerHeartbeat, entry: &aqd_proto::ModelInventoryEntry| {
            entry.weight_sha256.as_deref() == Some(digest.as_str())
        };
        let registered = test_registered(&workers);
        let plan = plan_inference(
            &workers,
            &registered,
            &manifest,
            &public_planner_config(),
            &trusted,
            &HashMap::new(),
        )
        .unwrap();
        assert!(matches!(plan, InferencePlan::SingleNode { worker_id } if worker_id == good));
    }

    #[test]
    fn load_balancing_skips_busy_worker() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let busy = Uuid::new_v4();
        let idle = Uuid::new_v4();
        workers.insert(
            busy,
            hb(
                busy,
                64 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest.clone()),
            ),
        );
        workers.insert(
            idle,
            hb(
                idle,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest),
            ),
        );

        let mut load = HashMap::new();
        load.insert(busy, 2);

        let plan = plan_for(&workers, &manifest, &PlannerConfig::default(), &load).unwrap();
        assert!(matches!(plan, InferencePlan::SingleNode { worker_id } if worker_id == idle));
    }

    #[test]
    fn sticky_session_keeps_busy_preferred_worker() {
        let manifest = qwen_manifest();
        let digest = shard_digest(&manifest);
        let mut workers = HashMap::new();
        let preferred = Uuid::new_v4();
        let other = Uuid::new_v4();
        workers.insert(
            preferred,
            hb(
                preferred,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest.clone()),
            ),
        );
        workers.insert(
            other,
            hb(
                other,
                64 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                Some(digest),
            ),
        );

        let mut load = HashMap::new();
        load.insert(preferred, 3);

        let plan = plan_for(
            &workers,
            &manifest,
            &PlannerConfig {
                preferred_worker_id: Some(preferred),
                ..Default::default()
            },
            &load,
        )
        .unwrap();
        assert!(matches!(plan, InferencePlan::SingleNode { worker_id } if worker_id == preferred));
    }

    #[test]
    fn lan_dev_plans_when_attestation_skipped() {
        let manifest = qwen_manifest();
        let mut workers = HashMap::new();
        let id = Uuid::new_v4();
        // No weight digest — production attestation would reject this worker.
        workers.insert(
            id,
            hb(
                id,
                32 * 1024 * 1024 * 1024,
                "qwen2.5-0.5b-instruct-q4_k_m",
                None,
                None,
            ),
        );

        let registered = test_registered(&workers);
        let config = PlannerConfig::default();

        let gated = plan_inference_packages(
            &workers,
            &registered,
            std::slice::from_ref(&manifest),
            &config,
            &|_, _| false,
            &HashMap::new(),
        );
        assert!(
            gated.is_none(),
            "empty attestation state must still gate unverified workers"
        );

        let open = plan_inference_packages(
            &workers,
            &registered,
            std::slice::from_ref(&manifest),
            &config,
            &|_, _| true,
            &HashMap::new(),
        );
        assert!(
            matches!(open, Some(InferencePlan::SingleNode { worker_id }) if worker_id == id),
            "--dev / LAN should plan from inventory alone"
        );
    }
}
