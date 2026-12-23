//! Tracks in-flight worker tasks so Ctrl+C can drain or force-exit.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use tokio::sync::Mutex;
use tokio::task::AbortHandle;

/// How long graceful shutdown waits for llama inference before `process::exit`.
pub const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

pub struct InflightTracker {
    shutting_down: AtomicBool,
    pending: AtomicUsize,
    done: tokio::sync::Notify,
    aborts: Mutex<Vec<AbortHandle>>,
}

struct InflightGuard {
    tracker: Arc<InflightTracker>,
}

impl Drop for InflightGuard {
    fn drop(&mut self) {
        if self.tracker.pending.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.tracker.done.notify_waiters();
        }
    }
}

impl InflightTracker {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            shutting_down: AtomicBool::new(false),
            pending: AtomicUsize::new(0),
            done: tokio::sync::Notify::new(),
            aborts: Mutex::new(Vec::new()),
        })
    }

    pub fn is_shutting_down(&self) -> bool {
        self.shutting_down.load(Ordering::SeqCst)
    }

    pub fn begin_shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
    }

    fn enter(self: &Arc<Self>) -> Option<InflightGuard> {
        if self.is_shutting_down() {
            return None;
        }
        self.pending.fetch_add(1, Ordering::SeqCst);
        Some(InflightGuard {
            tracker: Arc::clone(self),
        })
    }

    fn track_abort(self: &Arc<Self>, abort: AbortHandle) {
        let this = Arc::clone(self);
        tokio::spawn(async move {
            this.aborts.lock().await.push(abort);
        });
    }

    /// Spawn a tracked task. Returns a join handle so callers can wait for
    /// completion (e.g. drain token forwarders before sending `done`).
    pub fn spawn<F>(self: &Arc<Self>, future: F) -> Option<tokio::task::JoinHandle<()>>
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let Some(guard) = self.enter() else {
            return None;
        };
        let handle = tokio::spawn(async move {
            let _guard = guard;
            future.await;
        });
        self.track_abort(handle.abort_handle());
        Some(handle)
    }

    pub async fn spawn_blocking<F, R>(self: &Arc<Self>, f: F) -> Result<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        match self.spawn_blocking_joinable(f)?.await {
            Ok(value) => Ok(value),
            Err(err) if err.is_cancelled() => anyhow::bail!("worker shutting down"),
            Err(err) => Err(err.into()),
        }
    }

    /// Start blocking work immediately and return a join handle so callers can
    /// overlap other async work (e.g. streaming activations) with the job.
    pub fn spawn_blocking_joinable<F, R>(
        self: &Arc<Self>,
        f: F,
    ) -> Result<tokio::task::JoinHandle<R>>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        let guard = self
            .enter()
            .ok_or_else(|| anyhow::anyhow!("worker shutting down"))?;
        let handle = tokio::task::spawn_blocking(move || {
            let _guard = guard;
            f()
        });
        Arc::clone(self).track_abort(handle.abort_handle());
        Ok(handle)
    }

    /// Abort tracked tasks and wait for in-flight work. Returns `true` if drained.
    pub async fn drain(&self, timeout: Duration) -> bool {
        self.begin_shutdown();
        let aborts: Vec<AbortHandle> = self.aborts.lock().await.drain(..).collect();
        for abort in aborts {
            abort.abort();
        }

        if self.pending.load(Ordering::SeqCst) == 0 {
            return true;
        }

        let wait = async {
            while self.pending.load(Ordering::SeqCst) > 0 {
                self.done.notified().await;
            }
        };
        tokio::time::timeout(timeout, wait).await.is_ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn drain_waits_for_spawned_task() {
        let tracker = InflightTracker::new();
        let done = Arc::new(AtomicBool::new(false));
        let done_bg = done.clone();
        let _ = tracker.spawn(async move {
            tokio::time::sleep(Duration::from_millis(50)).await;
            done_bg.store(true, Ordering::SeqCst);
        });
        assert!(tracker.drain(Duration::from_secs(1)).await);
        assert!(done.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn drain_times_out_for_long_task() {
        let tracker = InflightTracker::new();
        let _ = tracker.spawn(async move {
            tokio::time::sleep(Duration::from_secs(30)).await;
        });
        assert!(!tracker.drain(Duration::from_millis(50)).await);
    }

    #[tokio::test]
    async fn spawn_join_handle_completes() {
        let tracker = InflightTracker::new();
        let handle = tracker.spawn(async move {}).expect("spawn while running");
        handle.await.expect("join");
    }

    #[tokio::test]
    async fn spawn_blocking_respects_shutdown() {
        let tracker = InflightTracker::new();
        tracker.begin_shutdown();
        let err = tracker
            .spawn_blocking(|| 1usize)
            .await
            .expect_err("should reject");
        assert!(err.to_string().contains("shutting down"));
    }
}
