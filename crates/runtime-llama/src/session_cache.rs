//! Worker-local prefix / session KV cache (B2).

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use aqd_proto::WorkerTask;
use llama_cpp_2::token::LlamaToken;
use tracing::{debug, info};

const DEFAULT_MAX_ENTRIES: usize = 8;
const DEFAULT_TTL: Duration = Duration::from_secs(1800);

#[derive(Debug, Clone)]
pub struct CachedSession {
    pub prompt_tokens: Vec<u32>,
    pub kv_state: Vec<u8>,
    pub prompt_hash: String,
}

#[derive(Debug, Clone)]
struct CacheEntry {
    session: CachedSession,
    last_used: Instant,
}

pub struct SessionCache {
    inner: Mutex<HashMap<String, CacheEntry>>,
    max_entries: usize,
    ttl: Duration,
    hits: Mutex<u64>,
    misses: Mutex<u64>,
}

impl SessionCache {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(HashMap::new()),
            max_entries: DEFAULT_MAX_ENTRIES,
            ttl: DEFAULT_TTL,
            hits: Mutex::new(0),
            misses: Mutex::new(0),
        }
    }

    pub fn cache_key(model_id: &str, scope: &str) -> String {
        format!("{model_id}:{scope}")
    }

    /// Per-stage cache scope for layer-split pipelines (B2 on each worker stage).
    pub fn stage_cache_key(model_id: &str, scope: &str, stage_index: u32) -> String {
        format!("{model_id}:{scope}:s{stage_index}")
    }

    pub fn task_cache_scope(task: &WorkerTask) -> Option<String> {
        task.cache_key.clone().or_else(|| task.session_id.clone())
    }

    pub fn task_prefix_hash(task: &WorkerTask) -> String {
        aqd_crypto::hash_messages_prefix(&task.messages)
    }

    pub fn task_prefix_check(task: &WorkerTask) -> String {
        if task.session_id.is_some() {
            String::new()
        } else {
            Self::task_prefix_hash(task)
        }
    }

    pub fn lookup_stage(
        &self,
        model_id: &str,
        task: &WorkerTask,
        stage_index: u32,
        prompt_token_ids: &[u32],
    ) -> Option<CachedSession> {
        let scope = Self::task_cache_scope(task)?;
        let key = Self::stage_cache_key(model_id, &scope, stage_index);
        let hit = self.get(&key, &Self::task_prefix_check(task))?;
        if prompt_token_ids.starts_with(&hit.prompt_tokens) {
            Some(hit)
        } else {
            debug!(%key, "session cache token prefix mismatch; cold prefill");
            None
        }
    }

    pub fn store_stage(
        &self,
        model_id: &str,
        task: &WorkerTask,
        stage_index: u32,
        prompt_tokens: &[LlamaToken],
        kv_state: Vec<u8>,
    ) {
        let ids: Vec<u32> = prompt_tokens.iter().map(|t| t.0 as u32).collect();
        self.store_stage_u32(model_id, task, stage_index, &ids, kv_state);
    }

    /// Store a session snapshot using raw token ids (MLX / non-llama backends).
    pub fn store_stage_u32(
        &self,
        model_id: &str,
        task: &WorkerTask,
        stage_index: u32,
        prompt_tokens: &[u32],
        kv_state: Vec<u8>,
    ) {
        let Some(scope) = Self::task_cache_scope(task) else {
            return;
        };
        let key = Self::stage_cache_key(model_id, &scope, stage_index);
        self.put(
            key,
            CachedSession {
                prompt_tokens: prompt_tokens.to_vec(),
                kv_state,
                prompt_hash: Self::task_prefix_hash(task),
            },
        );
    }

    pub fn get(&self, key: &str, expected_prefix_hash: &str) -> Option<CachedSession> {
        let Some(hit) = self.load(key, expected_prefix_hash) else {
            *self.misses.lock().expect("miss lock") += 1;
            return None;
        };
        *self.hits.lock().expect("hit lock") += 1;
        info!(%key, tokens = hit.prompt_tokens.len(), "session KV cache hit");
        Some(hit)
    }

    /// Load a snapshot without counting it as a token-prefix hit.
    fn load(&self, key: &str, expected_prefix_hash: &str) -> Option<CachedSession> {
        let mut inner = self.inner.lock().expect("session cache lock");
        let Some(entry) = inner.get(key) else {
            return None;
        };
        if entry.last_used.elapsed() > self.ttl {
            inner.remove(key);
            return None;
        }
        if !expected_prefix_hash.is_empty() && entry.session.prompt_hash != expected_prefix_hash {
            debug!(%key, "session cache prefix mismatch; cold prefill");
            return None;
        }
        Some(entry.session.clone())
    }

    pub fn put(&self, key: String, session: CachedSession) {
        let mut inner = self.inner.lock().expect("session cache lock");
        if inner.len() >= self.max_entries {
            if let Some(oldest) = inner
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            {
                inner.remove(&oldest);
            }
        }
        inner.insert(
            key,
            CacheEntry {
                session,
                last_used: Instant::now(),
            },
        );
    }

    pub fn stats(&self) -> (u64, u64) {
        (
            *self.hits.lock().expect("hit lock"),
            *self.misses.lock().expect("miss lock"),
        )
    }
}

impl Default for SessionCache {
    fn default() -> Self {
        Self::new()
    }
}
