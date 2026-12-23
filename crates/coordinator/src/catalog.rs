//! Models the coordinator can plan, and the `/v1/models` view of them.
//!
//! Package manifests come from, in order: the hub's curated catalog (hosted hubs, via
//! [`crate::Hooks::curated_catalog`]), the manifests workers announce for the models they serve, and finally a
//! single-node manifest built from heartbeats. Whether a worker counts for a model is the hub's call
//! ([`crate::Hooks::worker_trusted`]): on a LAN every enrolled worker does, as when serving locally.

use std::collections::{BTreeSet, HashMap};

use aqd_model_package::{
    primary_package, supports_layer_split, synthesize_from_inventory, ModelCatalog,
    ModelPackageManifest,
};
use aqd_proto::{ModelInventoryEntry, WorkerHeartbeat};
use uuid::Uuid;

pub use aqd_proto::{ManifestSummary, ModelCapabilities, ModelDetailResponse, ModelListEntry};

/// Whether a worker may serve the model in one of its inventory entries.
pub type Trust<'a> = &'a dyn Fn(&WorkerHeartbeat, &ModelInventoryEntry) -> bool;

/// Manifests each worker announced, by worker then model id.
pub type Announced = HashMap<Uuid, HashMap<String, ModelPackageManifest>>;

/// What the coordinator knows about model packages right now.
pub struct Models<'a> {
    pub curated: Option<&'a ModelCatalog>,
    pub announced: &'a Announced,
}

impl Models<'_> {
    /// Packages to plan `model_id` with, and whether they come from the hub's curated catalog.
    pub fn packages(
        &self,
        workers: &HashMap<Uuid, WorkerHeartbeat>,
        model_id: &str,
    ) -> (Vec<ModelPackageManifest>, bool) {
        if let Some(curated) = self.curated {
            let packages = curated.packages(model_id);
            if !packages.is_empty() {
                return (packages.to_vec(), true);
            }
        }
        let mut from_workers = ModelCatalog::default();
        for (worker_id, worker) in workers {
            if !serves(worker, model_id) {
                continue;
            }
            if let Some(m) = self
                .announced
                .get(worker_id)
                .and_then(|by| by.get(model_id))
            {
                from_workers.insert_keep(m.clone());
            }
        }
        let announced = from_workers.packages(model_id);
        if !announced.is_empty() {
            return (announced.to_vec(), false);
        }
        let synthesized = synthesize_from_inventory(workers, model_id)
            .map(|r| vec![r.manifest])
            .unwrap_or_default();
        (synthesized, false)
    }

    /// Which weights `worker` serves `model_id` from, per the manifest it announced. `None` when it announced
    /// none (it can then only serve on its own).
    pub fn weights_of(&self, worker_id: Uuid, model_id: &str) -> Option<String> {
        self.announced
            .get(&worker_id)
            .and_then(|by| by.get(model_id))
            .and_then(weights_key)
    }

    fn model_ids(&self, workers: &HashMap<Uuid, WorkerHeartbeat>) -> BTreeSet<String> {
        let mut ids = BTreeSet::new();
        if let Some(curated) = self.curated {
            ids.extend(curated.keys().cloned());
        }
        for worker in workers.values() {
            for entry in &worker.model_inventory {
                ids.insert(entry.model_id.clone());
            }
        }
        ids
    }
}

/// Identity of the weights a package describes: the source GGUF's hash, else its shards' hashes. Two packages with
/// the same key are the same weights cut the same way, so their stages can be paired in one split.
pub fn weights_key(m: &ModelPackageManifest) -> Option<String> {
    if let Some(source) = m.source_weights.as_ref().filter(|w| !w.sha256.is_empty()) {
        return Some(source.sha256.clone());
    }
    let shards: Vec<&str> = m
        .shards
        .iter()
        .filter_map(|s| s.sha256.as_deref())
        .collect();
    (!shards.is_empty() && shards.len() == m.shards.len()).then(|| shards.join("+"))
}

/// Fresh workers serving `model_id`, grouped by the weights they announced, largest group first. Workers with no
/// announced manifest are left out: they cannot take part in a split.
pub fn weight_groups(
    models: &Models<'_>,
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    model_id: &str,
) -> Vec<HashMap<Uuid, WorkerHeartbeat>> {
    let mut groups: HashMap<String, HashMap<Uuid, WorkerHeartbeat>> = HashMap::new();
    for (id, w) in workers {
        if !serves(w, model_id) {
            continue;
        }
        if let Some(key) = models.weights_of(*id, model_id) {
            groups.entry(key).or_default().insert(*id, w.clone());
        }
    }
    let mut groups: Vec<_> = groups.into_values().collect();
    groups.sort_by_key(|g| std::cmp::Reverse(g.len()));
    groups
}

/// Whether `worker`'s latest heartbeat lists `model_id`. An announcement only counts while it does.
fn serves(worker: &WorkerHeartbeat, model_id: &str) -> bool {
    worker
        .model_inventory
        .iter()
        .any(|entry| entry.model_id == model_id)
}

pub fn manifest_summary(m: &ModelPackageManifest) -> ManifestSummary {
    m.openai_summary()
}

fn worker_serves_model(worker: &WorkerHeartbeat, model_id: &str, trusted: Trust<'_>) -> bool {
    worker
        .model_inventory
        .iter()
        .any(|entry| entry.model_id == model_id && trusted(worker, entry))
}

pub fn worker_count_for_model(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    model_id: &str,
    trusted: Trust<'_>,
) -> u32 {
    workers
        .values()
        .filter(|w| worker_serves_model(w, model_id, trusted))
        .count() as u32
}

/// Count fresh workers serving `model_id` as complete weights (no `pipeline_stage`).
pub fn worker_count_full_for_model(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    model_id: &str,
    trusted: Trust<'_>,
) -> u32 {
    workers
        .values()
        .filter(|w| w.pipeline_stage.is_none() && worker_serves_model(w, model_id, trusted))
        .count() as u32
}

/// Count fresh workers advertising `model_id`, grouped by `pipeline_stage`.
pub fn worker_counts_by_stage_for_model(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    model_id: &str,
    trusted: Trust<'_>,
) -> std::collections::BTreeMap<String, u32> {
    let mut counts = std::collections::BTreeMap::new();
    for w in workers.values() {
        if !worker_serves_model(w, model_id, trusted) {
            continue;
        }
        let Some(stage) = w.pipeline_stage else {
            continue;
        };
        *counts.entry(stage.to_string()).or_insert(0) += 1;
    }
    counts
}

pub fn n_ctx_max_for_model(
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    model_id: &str,
) -> Option<u32> {
    workers
        .values()
        .filter(|w| {
            w.model_inventory
                .iter()
                .any(|entry| entry.model_id == model_id)
        })
        .map(|w| w.n_ctx_max)
        .min()
}

pub fn capabilities_for(
    manifest: Option<&ModelPackageManifest>,
    workers_online: u32,
    workers_online_full: u32,
    workers_online_by_stage: std::collections::BTreeMap<String, u32>,
    model_id: &str,
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    gateway_n_ctx: u32,
) -> ModelCapabilities {
    let fit = match manifest {
        Some(m) if m.is_moe() => "moe",
        Some(m) if supports_layer_split(m) => "layer_split",
        Some(_) => "single_node",
        None => "inventory",
    };
    let max_context = n_ctx_max_for_model(workers, model_id).unwrap_or(gateway_n_ctx);
    ModelCapabilities {
        split: manifest.is_some_and(supports_layer_split),
        moe: manifest.is_some_and(|m| m.is_moe()),
        max_context,
        fit: fit.into(),
        workers_online,
        workers_online_full,
        workers_online_by_stage,
    }
}

pub fn list_model_entries(
    models: &Models<'_>,
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    gateway_n_ctx: u32,
    trusted: Trust<'_>,
) -> Vec<ModelListEntry> {
    models
        .model_ids(workers)
        .into_iter()
        .map(|id| {
            let (packages, _) = models.packages(workers, &id);
            let capabilities = capabilities_for(
                primary_package(&packages),
                worker_count_for_model(workers, &id, trusted),
                worker_count_full_for_model(workers, &id, trusted),
                worker_counts_by_stage_for_model(workers, &id, trusted),
                &id,
                workers,
                gateway_n_ctx,
            );
            ModelListEntry::new(id, capabilities)
        })
        // Only what can be called now: a model no trusted worker serves (offline, or outside a hosted hub's
        // curated catalog) is not listed.
        .filter(|entry| {
            entry
                .capabilities
                .as_ref()
                .is_some_and(|c| c.workers_online > 0)
        })
        .collect()
}

pub fn model_detail(
    models: &Models<'_>,
    workers: &HashMap<Uuid, WorkerHeartbeat>,
    model_id: &str,
    gateway_n_ctx: u32,
    trusted: Trust<'_>,
) -> Option<ModelDetailResponse> {
    let (packages, _) = models.packages(workers, model_id);
    let workers_online = worker_count_for_model(workers, model_id, trusted);
    if workers_online == 0 {
        return None;
    }
    let manifest = primary_package(&packages);
    let capabilities = capabilities_for(
        manifest,
        workers_online,
        worker_count_full_for_model(workers, model_id, trusted),
        worker_counts_by_stage_for_model(workers, model_id, trusted),
        model_id,
        workers,
        gateway_n_ctx,
    );
    Some(ModelDetailResponse::new(
        model_id,
        capabilities,
        manifest.and_then(|m| serde_json::to_value(m).ok()),
        manifest.map(manifest_summary),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    fn sample_manifest(id: &str) -> ModelPackageManifest {
        ModelPackageManifest {
            model_id: id.into(),
            family: "test".into(),
            total_bytes: 1000,
            n_layers: 4,
            hidden_dim: 8,
            n_kv_heads: 1,
            n_attn_heads: None,
            head_dim: None,
            head_dim_v: None,
            kv_layers: vec![],
            kv_elems_per_layer: vec![],
            vocab_size: 100,
            shards: vec![],
            valid_split_layers: vec![2],
            moe_layers: vec![],
            expert_shards: vec![],
            speculative_draft: None,
            mtp: None,
            mtp_head: None,
            package_format: None,
            engine: None,
            weight_samples: vec![],
            source_weights: None,
        }
    }

    #[test]
    fn lists_only_models_with_trusted_workers_online() {
        let mut catalog = ModelCatalog::default();
        catalog.insert_package(sample_manifest("catalog-only"));
        let worker_id = Uuid::new_v4();
        let mut workers = HashMap::new();
        workers.insert(
            worker_id,
            WorkerHeartbeat {
                worker_id,
                network_id: Uuid::new_v4(),
                hostname: "h".into(),
                available_bytes: 1,
                backend: "cpu".into(),
                model_inventory: vec![ModelInventoryEntry {
                    model_id: "worker-only".into(),
                    bytes_loaded: 500,
                    layer_start: None,
                    layer_end: None,
                    expert_start: None,
                    expert_end: None,
                    n_layers: Some(2),
                    hidden_dim: Some(4),
                    n_kv_heads: Some(1),
                    gguf_path: None,
                    shard_path: None,
                    weight_sha256: None,
                }],
                sent_at: Utc::now(),
                n_ctx_max: 4096,
                listen_addr: None,
                rtt_ms: None,
                pipeline_stage: None,
                worker_public_key: String::new(),
                iroh_endpoint_id: String::new(),
                signature: String::new(),
            },
        );
        let announced = Announced::new();
        let models = Models {
            curated: Some(&catalog),
            announced: &announced,
        };
        let entries = list_model_entries(&models, &workers, 4096, &|_, _| true);
        let worker_only = entries.iter().find(|e| e.id == "worker-only").unwrap();
        assert_eq!(worker_only.capabilities.as_ref().unwrap().max_context, 4096);
        let ids: Vec<_> = entries.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["worker-only"],
            "a curated model nobody serves is not listed"
        );
        assert!(model_detail(&models, &workers, "catalog-only", 4096, &|_, _| true).is_none());
    }

    #[test]
    fn announced_manifest_wins_over_heartbeat_and_curated_wins_over_both() {
        let worker_id = Uuid::new_v4();
        let mut workers = HashMap::new();
        let mut hb = hb_serving(worker_id, "m");
        hb.model_inventory[0].n_layers = Some(4);
        workers.insert(worker_id, hb);

        let mut announced = Announced::new();
        let none = Models {
            curated: None,
            announced: &announced,
        };
        let (pkgs, curated) = none.packages(&workers, "m");
        assert!(!curated);
        assert!(
            !supports_layer_split(&pkgs[0]),
            "heartbeat-only manifest plans single-node"
        );

        announced
            .entry(worker_id)
            .or_default()
            .insert("m".into(), sample_manifest("m"));
        let from_worker = Models {
            curated: None,
            announced: &announced,
        };
        let (pkgs, curated) = from_worker.packages(&workers, "m");
        assert!(!curated);
        assert!(
            supports_layer_split(&pkgs[0]),
            "announced manifest carries split points"
        );

        let mut catalog = ModelCatalog::default();
        let mut hub = sample_manifest("m");
        hub.valid_split_layers = vec![3];
        catalog.insert_package(hub);
        let with_hub = Models {
            curated: Some(&catalog),
            announced: &announced,
        };
        let (pkgs, curated) = with_hub.packages(&workers, "m");
        assert!(curated);
        assert_eq!(pkgs[0].valid_split_layers, vec![3]);

        // A manifest announced by a worker that is no longer fresh is ignored.
        let (pkgs, _) = from_worker.packages(&HashMap::new(), "m");
        assert!(pkgs.is_empty());
    }

    #[test]
    fn weight_groups_keep_different_weights_apart() {
        let (a, b, c, d) = (
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
            Uuid::new_v4(),
        );
        let mut workers = HashMap::new();
        for id in [a, b, c, d] {
            workers.insert(id, hb_serving(id, "m"));
        }
        let with_source = |sha: &str| {
            let mut m = sample_manifest("m");
            m.source_weights = Some(aqd_model_package::SourceWeights {
                path: "m.gguf".into(),
                bytes: 1,
                sha256: sha.into(),
            });
            m
        };
        let mut announced = Announced::new();
        announced
            .entry(a)
            .or_default()
            .insert("m".into(), with_source("q4"));
        announced
            .entry(b)
            .or_default()
            .insert("m".into(), with_source("q4"));
        announced
            .entry(c)
            .or_default()
            .insert("m".into(), with_source("q8"));
        // d announced nothing: it can serve alone but joins no split group.
        let models = Models {
            curated: None,
            announced: &announced,
        };
        let groups = weight_groups(&models, &workers, "m");
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].len(), 2, "largest group first");
        assert!(groups[0].contains_key(&a) && groups[0].contains_key(&b));
        assert!(groups[1].contains_key(&c));
        assert!(groups.iter().all(|g| !g.contains_key(&d)));
        assert_eq!(models.weights_of(a, "m").as_deref(), Some("q4"));
        assert_eq!(models.weights_of(d, "m"), None);
    }

    fn hb_serving(worker_id: Uuid, model_id: &str) -> WorkerHeartbeat {
        WorkerHeartbeat {
            worker_id,
            network_id: Uuid::new_v4(),
            hostname: "h".into(),
            available_bytes: 1,
            backend: "cpu".into(),
            model_inventory: vec![ModelInventoryEntry {
                model_id: model_id.into(),
                bytes_loaded: 500,
                layer_start: None,
                layer_end: None,
                expert_start: None,
                expert_end: None,
                n_layers: Some(2),
                hidden_dim: Some(4),
                n_kv_heads: Some(1),
                gguf_path: None,
                shard_path: None,
                weight_sha256: None,
            }],
            sent_at: Utc::now(),
            n_ctx_max: 4096,
            listen_addr: None,
            rtt_ms: None,
            pipeline_stage: None,
            worker_public_key: String::new(),
            iroh_endpoint_id: String::new(),
            signature: String::new(),
        }
    }

    #[test]
    fn list_counts_workers_without_attestation_when_skipped() {
        let mut catalog = ModelCatalog::default();
        catalog.insert_package(sample_manifest("zai-org/glm-4.7-flash"));
        let worker_id = Uuid::new_v4();
        let mut workers = HashMap::new();
        workers.insert(
            worker_id,
            WorkerHeartbeat {
                worker_id,
                network_id: Uuid::new_v4(),
                hostname: "h".into(),
                available_bytes: 1,
                backend: "cpu".into(),
                model_inventory: vec![ModelInventoryEntry {
                    model_id: "zai-org/glm-4.7-flash".into(),
                    bytes_loaded: 500,
                    layer_start: None,
                    layer_end: None,
                    expert_start: None,
                    expert_end: None,
                    n_layers: Some(4),
                    hidden_dim: Some(8),
                    n_kv_heads: Some(1),
                    gguf_path: None,
                    shard_path: None,
                    weight_sha256: None,
                }],
                sent_at: Utc::now(),
                n_ctx_max: 4096,
                listen_addr: None,
                rtt_ms: None,
                pipeline_stage: None,
                worker_public_key: String::new(),
                iroh_endpoint_id: String::new(),
                signature: String::new(),
            },
        );

        let announced = Announced::new();
        let models = Models {
            curated: Some(&catalog),
            announced: &announced,
        };
        let gated = list_model_entries(&models, &workers, 4096, &|_, _| false);
        assert!(
            gated.is_empty(),
            "hub does not trust the worker → the model cannot be called, so it is not listed"
        );

        let open = list_model_entries(&models, &workers, 4096, &|_, _| true);
        let open_row = open
            .iter()
            .find(|e| e.id == "zai-org/glm-4.7-flash")
            .unwrap();
        assert_eq!(
            open_row.capabilities.as_ref().unwrap().workers_online,
            1,
            "LAN trusts every worker → it counts"
        );
    }
}
