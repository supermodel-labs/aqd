//! Reconnecting control-plane session for workers.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::time::Duration;

use anyhow::Result;
use aqd_proto::{
    ControlHello, ControlMessage, JobFailed, PrefillProgress, StageComplete, StageReady, TokenChunk,
    WorkerHeartbeat,
};
use tokio::sync::{mpsc, watch, RwLock};
use tokio::task::JoinHandle;
use tracing::{info, warn};

use crate::worker::ControlClient;
use aqd_stage_wire::IrohBind;

/// Called when a control dial fails. Returns a refreshed `control_addr` (e.g. after re-enroll).
pub type OnDialFailure =
    Arc<dyn Fn() -> Pin<Box<dyn Future<Output = Result<String>> + Send>> + Send + Sync>;

struct SessionInner {
    control_addr: RwLock<String>,
    outbound: mpsc::Sender<ControlMessage>,
    current: RwLock<Option<Arc<ControlClient>>>,
    connected: watch::Sender<bool>,
    shutdown: watch::Sender<bool>,
    /// Bumped by [`ControlPlane::rebind`] to force the connected wait-loop to redial.
    rebind_epoch: watch::Sender<u64>,
    reconnect_task: StdMutex<Option<JoinHandle<()>>>,
    forward_task: StdMutex<Option<JoinHandle<()>>>,
    iroh_bind: IrohBind,
}

/// Long-lived control plane with automatic reconnect after Iroh stream loss.
pub struct ControlPlane {
    inner: Arc<SessionInner>,
}

impl ControlPlane {
    pub fn start(
        control_addr: impl Into<String>,
        hello: ControlHello,
        on_message: impl Fn(ControlMessage) + Send + Sync + 'static,
    ) -> Arc<Self> {
        Self::start_with_hooks(
            control_addr,
            hello,
            Vec::new(),
            on_message,
            None,
            IrohBind::Relays,
        )
    }

    /// `introduction` is sent right after `Hello` on every connection, before anything else.
    pub fn start_with_hooks(
        control_addr: impl Into<String>,
        hello: ControlHello,
        introduction: Vec<ControlMessage>,
        on_message: impl Fn(ControlMessage) + Send + Sync + 'static,
        on_dial_failure: Option<OnDialFailure>,
        iroh_bind: IrohBind,
    ) -> Arc<Self> {
        let control_addr = control_addr.into();
        let (outbound_tx, outbound_rx) = mpsc::channel::<ControlMessage>(64);
        let (connected_tx, _connected_rx) = watch::channel(false);
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let (rebind_tx, rebind_rx) = watch::channel(0u64);

        let inner = Arc::new(SessionInner {
            control_addr: RwLock::new(control_addr),
            outbound: outbound_tx,
            current: RwLock::new(None),
            connected: connected_tx,
            shutdown: shutdown_tx,
            rebind_epoch: rebind_tx,
            reconnect_task: StdMutex::new(None),
            forward_task: StdMutex::new(None),
            iroh_bind,
        });

        let plane = Arc::new(Self {
            inner: inner.clone(),
        });

        let forward_inner = inner.clone();
        let forward = tokio::spawn(async move {
            forward_outbound(forward_inner, outbound_rx).await;
        });
        *inner.forward_task.lock().expect("forward task lock") = Some(forward);

        let reconnect_inner = inner.clone();
        let reconnect = tokio::spawn(async move {
            reconnect_loop(
                reconnect_inner,
                hello,
                introduction,
                on_message,
                on_dial_failure,
                shutdown_rx,
                rebind_rx,
            )
            .await;
        });
        *inner.reconnect_task.lock().expect("reconnect task lock") = Some(reconnect);

        plane
    }

    pub fn connected(&self) -> bool {
        *self.inner.connected.borrow()
    }

    pub fn connected_watch(&self) -> watch::Receiver<bool> {
        self.inner.connected.subscribe()
    }

    /// Update the dial address and force a reconnect (used after re-enroll while connected).
    pub async fn rebind(&self, control_addr: impl Into<String>) {
        let addr = control_addr.into().trim().to_string();
        if addr.is_empty() {
            warn!("ignoring empty control_addr in rebind");
            return;
        }
        {
            let mut slot = self.inner.control_addr.write().await;
            if *slot != addr {
                info!(old = %*slot, new = %addr, "control plane rebind");
                *slot = addr;
            }
        }
        let next = self.inner.rebind_epoch.borrow().saturating_add(1);
        let _ = self.inner.rebind_epoch.send(next);
        if let Some(client) = self.inner.current.write().await.take() {
            client.shutdown().await;
        }
        let _ = self.inner.connected.send(false);
    }

    pub async fn send(&self, msg: ControlMessage) -> Result<()> {
        self.inner
            .outbound
            .send(msg)
            .await
            .map_err(|_| anyhow::anyhow!("control plane outbound closed"))
    }

    pub async fn send_heartbeat(&self, heartbeat: WorkerHeartbeat) -> Result<()> {
        self.send(ControlMessage::Heartbeat { heartbeat }).await
    }

    pub async fn send_stage_ready(&self, ready: StageReady) -> Result<()> {
        self.send(ControlMessage::StageReady { ready }).await
    }

    pub async fn send_token_chunk(&self, chunk: TokenChunk) -> Result<()> {
        self.send(ControlMessage::TokenChunk { chunk }).await
    }

    pub async fn send_prefill_progress(&self, progress: PrefillProgress) -> Result<()> {
        self.send(ControlMessage::PrefillProgress { progress }).await
    }

    pub async fn send_stage_complete(&self, complete: StageComplete) -> Result<()> {
        self.send(ControlMessage::StageComplete { complete }).await
    }

    pub async fn send_job_failed(&self, failed: JobFailed) -> Result<()> {
        self.send(ControlMessage::JobFailed { failed }).await
    }

    pub async fn shutdown(&self) {
        let _ = self.inner.shutdown.send(true);
        let _ = self.inner.connected.send(false);

        let forward = self.inner.forward_task.lock().expect("forward task lock").take();
        let reconnect = self.inner.reconnect_task.lock().expect("reconnect task lock").take();
        if let Some(task) = forward {
            task.abort();
        }
        if let Some(task) = reconnect {
            let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
        }

        if let Some(client) = self.inner.current.write().await.take() {
            client.shutdown().await;
        }
    }
}

async fn forward_outbound(inner: Arc<SessionInner>, mut outbound_rx: mpsc::Receiver<ControlMessage>) {
    while let Some(msg) = outbound_rx.recv().await {
        if *inner.shutdown.borrow() {
            return;
        }
        loop {
            if *inner.shutdown.borrow() {
                return;
            }
            let client = inner.current.read().await.clone();
            let Some(client) = client else {
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            };
            match client.send(msg.clone()).await {
                Ok(()) => break,
                Err(err) => {
                    warn!(%err, "control send failed; waiting for reconnect");
                    tokio::time::sleep(Duration::from_millis(500)).await;
                }
            }
        }
    }
}

async fn apply_dial_failure_refresh(
    inner: &SessionInner,
    on_dial_failure: &Option<OnDialFailure>,
) {
    let Some(hook) = on_dial_failure else {
        return;
    };
    match hook().await {
        Ok(addr) => {
            let addr = addr.trim().to_string();
            if addr.is_empty() {
                warn!("on_dial_failure returned empty control_addr; keeping previous");
                return;
            }
            let mut slot = inner.control_addr.write().await;
            if *slot != addr {
                info!(old = %*slot, new = %addr, "control_addr refreshed after dial failure");
                *slot = addr;
            } else {
                info!(%addr, "re-enrolled after dial failure; control_addr unchanged");
            }
        }
        Err(err) => {
            warn!(%err, "on_dial_failure refresh failed; retrying with existing control_addr");
        }
    }
}

async fn reconnect_loop(
    inner: Arc<SessionInner>,
    hello: ControlHello,
    introduction: Vec<ControlMessage>,
    on_message: impl Fn(ControlMessage) + Send + Sync + 'static,
    on_dial_failure: Option<OnDialFailure>,
    mut shutdown_rx: watch::Receiver<bool>,
    mut rebind_rx: watch::Receiver<u64>,
) {
    let mut backoff = Duration::from_secs(1);
    let on_message = Arc::new(on_message);
    // Only refresh via enroll after a successful session once — avoids enroll storms
    // before the first connect when the gateway is simply still starting.
    let mut ever_connected = false;

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        let control_addr = inner.control_addr.read().await.clone();
        match ControlClient::connect(
            &control_addr,
            hello.clone(),
            introduction.clone(),
            {
                let handler = on_message.clone();
                move |msg| handler(msg)
            },
            inner.iroh_bind,
        )
        .await
        {
            Ok((client, mut disconnect_rx)) => {
                info!(%control_addr, "control plane connected");
                ever_connected = true;
                backoff = Duration::from_secs(1);
                *inner.current.write().await = Some(client);
                let _ = inner.connected.send(true);

                loop {
                    tokio::select! {
                        _ = shutdown_rx.changed() => {
                            if *shutdown_rx.borrow() {
                                break;
                            }
                        }
                        _ = rebind_rx.changed() => {
                            break;
                        }
                        changed = disconnect_rx.changed() => {
                            if changed.is_err() || !*disconnect_rx.borrow() {
                                break;
                            }
                        }
                    }
                    if *shutdown_rx.borrow() {
                        break;
                    }
                    if !*disconnect_rx.borrow() {
                        break;
                    }
                }

                if let Some(client) = inner.current.write().await.take() {
                    client.shutdown().await;
                }
                let _ = inner.connected.send(false);
                warn!(%control_addr, "control plane disconnected; reconnecting");
            }
            Err(err) => {
                warn!(%err, %control_addr, "control connect failed");
                if ever_connected {
                    apply_dial_failure_refresh(&inner, &on_dial_failure).await;
                }
            }
        }

        if *shutdown_rx.borrow() {
            break;
        }

        tokio::time::sleep(backoff).await;
        backoff = (backoff * 2).min(Duration::from_secs(30));
    }
}
