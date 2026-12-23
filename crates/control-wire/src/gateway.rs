//! Gateway-side Iroh control hub.

use std::collections::HashMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;

use anyhow::{Context, Result};
use base64::{engine::general_purpose::STANDARD as B64, Engine};
use iroh::{Endpoint, SecretKey};
use aqd_proto::{ControlMessage, WorkerTask};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, RwLock};
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::codec::{decode_payload, encode_message};
use crate::CONTROL_ALPN;
use aqd_stage_wire::{
    bind_iroh_endpoint, encode_endpoint_addr, endpoint_advertise_addr, IrohBind, ENDPOINT_CLOSED,
};

/// Async handler; invoked sequentially per worker control connection (preserves token order).
pub type ControlMessageHandler =
    Arc<dyn Fn(ControlMessage) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// Called when a worker control bi-stream closes (after the worker disconnects).
pub type ControlDisconnectHandler =
    Arc<dyn Fn(Uuid) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

pub struct ControlHub {
    endpoint: Endpoint,
    advertise_token: RwLock<String>,
    workers: Arc<RwLock<HashMap<Uuid, mpsc::Sender<ControlMessage>>>>,
}

impl ControlHub {
    pub async fn bind() -> Result<Arc<Self>> {
        Self::bind_with_secret_key(None, IrohBind::Relays).await
    }

    /// Bind with a stable Iroh identity when `secret_key_path` is set so workers can
    /// redial the same endpoint id after a gateway process restart.
    ///
    /// [`IrohBind::Loopback`] / [`IrohBind::Lan`] skip n0 relay registration.
    pub async fn bind_with_secret_key(
        secret_key_path: Option<&Path>,
        bind: IrohBind,
    ) -> Result<Arc<Self>> {
        let secret_key = match secret_key_path {
            Some(path) => load_or_create_control_secret(path)?,
            None => SecretKey::generate(),
        };
        let endpoint = bind_iroh_endpoint(vec![CONTROL_ALPN.to_vec()], bind, Some(secret_key))
            .await
            .context("bind iroh control endpoint")?;

        let advertise_addr = endpoint_advertise_addr(&endpoint);
        let advertise_token = encode_endpoint_addr(&advertise_addr)?;
        let control_ips: Vec<_> = advertise_addr.ip_addrs().copied().collect();
        info!(
            control_addr = %advertise_token,
            ?control_ips,
            endpoint_id = %endpoint.id(),
            ?bind,
            "iroh control hub bound"
        );

        let hub = Arc::new(Self {
            endpoint: endpoint.clone(),
            advertise_token: RwLock::new(advertise_token),
            workers: Arc::new(RwLock::new(HashMap::new())),
        });

        if bind.use_relays() {
            // Do not block HTTP startup on relay (health checks need /healthz quickly).
            // Refresh the advertised addr once relays are known so enroll returns dialable tokens.
            let hub_refresh = hub.clone();
            tokio::spawn(async move {
                match tokio::time::timeout(std::time::Duration::from_secs(90), endpoint.online())
                    .await
                {
                    Ok(()) => {
                        if let Err(err) = hub_refresh.refresh_advertise_token().await {
                            warn!(%err, "failed to refresh control_addr after relay online");
                        } else {
                            let control_addr = hub_refresh.control_addr().await;
                            info!(%control_addr, "iroh control relay online; control_addr refreshed");
                        }
                    }
                    Err(_) => warn!("iroh control relay still pending after 90s"),
                }
            });
        }

        Ok(hub)
    }

    pub async fn control_addr(&self) -> String {
        match encode_endpoint_addr(&endpoint_advertise_addr(&self.endpoint)) {
            Ok(token) => {
                let mut slot = self.advertise_token.write().await;
                if *slot != token {
                    info!(old = %*slot, new = %token, "control_addr updated");
                    *slot = token.clone();
                }
                token
            }
            Err(_) => self.advertise_token.read().await.clone(),
        }
    }

    async fn refresh_advertise_token(&self) -> Result<()> {
        let token = encode_endpoint_addr(&endpoint_advertise_addr(&self.endpoint))?;
        let mut slot = self.advertise_token.write().await;
        if *slot != token {
            info!(old = %*slot, new = %token, "control_addr updated");
            *slot = token;
        }
        Ok(())
    }

    pub async fn send_task(&self, worker_id: Uuid, task: WorkerTask) -> Result<()> {
        self.send_message(worker_id, ControlMessage::Task { task })
            .await
    }

    pub async fn send_message(&self, worker_id: Uuid, msg: ControlMessage) -> Result<()> {
        let tx = self
            .workers
            .read()
            .await
            .get(&worker_id)
            .cloned()
            .with_context(|| format!("worker {worker_id} not connected on control plane"))?;
        tx.send(msg).await.context("control message send")?;
        Ok(())
    }

    /// Gracefully shut down the control Iroh endpoint (stops accepting worker connections).
    pub async fn close(&self) {
        if !self.endpoint.is_closed() {
            info!("closing iroh control hub");
            self.endpoint.close().await;
        }
    }

    pub fn spawn_acceptor(
        self: &Arc<Self>,
        on_message: ControlMessageHandler,
        on_disconnect: Option<ControlDisconnectHandler>,
    ) {
        let hub = self.clone();
        tokio::spawn(async move {
            loop {
                if hub.endpoint.is_closed() {
                    break;
                }
                let incoming = match hub.endpoint.accept().await {
                    None => break,
                    Some(i) => i,
                };
                let conn = match incoming.await {
                    Ok(c) => c,
                    Err(err) => {
                        warn!(%err, "control handshake failed");
                        continue;
                    }
                };
                let hub_conn = hub.clone();
                let handler = on_message.clone();
                let disconnect = on_disconnect.clone();
                tokio::spawn(async move {
                    if let Err(err) = hub_conn.serve_connection(conn, handler, disconnect).await {
                        if err.to_string() != ENDPOINT_CLOSED {
                            warn!(%err, "control connection ended with error");
                        }
                    }
                });
            }
            debug!("control acceptor stopped");
        });
    }

    async fn serve_connection(
        self: Arc<Self>,
        conn: iroh::endpoint::Connection,
        on_message: ControlMessageHandler,
        on_disconnect: Option<ControlDisconnectHandler>,
    ) -> Result<()> {
        let (send, mut recv) = conn.accept_bi().await.context("accept control bi-stream")?;

        let hello_msg = read_message(&mut recv).await?;
        let hello = match hello_msg {
            ControlMessage::Hello { hello } => hello,
            other => anyhow::bail!("expected control hello, got {other:?}"),
        };
        let worker_id = hello.worker_id;

        let (tx, mut rx) = mpsc::channel::<ControlMessage>(64);
        self.workers.write().await.insert(worker_id, tx);
        info!(%worker_id, "worker connected on control plane");

        let mut send = send;
        let send_task = tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                let bytes = encode_message(&msg)?;
                send.write_all(&bytes).await?;
                send.flush().await?;
            }
            Ok::<(), anyhow::Error>(())
        });

        // Forward Hello so the gateway can detect missing enroll records and
        // request re-enroll without waiting for the first heartbeat.
        on_message(ControlMessage::Hello { hello }).await;

        loop {
            match read_message(&mut recv).await {
                Ok(msg) => on_message(msg).await,
                Err(_) => break,
            }
        }

        self.workers.write().await.remove(&worker_id);
        send_task.abort();
        debug!(%worker_id, "worker disconnected from control plane");
        if let Some(handler) = on_disconnect {
            handler(worker_id).await;
        }
        Ok(())
    }
}

async fn read_message(recv: &mut iroh::endpoint::RecvStream) -> Result<ControlMessage> {
    let mut len_buf = [0u8; 4];
    recv.read_exact(&mut len_buf)
        .await
        .context("read control length")?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > crate::codec::MAX_CONTROL_BYTES {
        anyhow::bail!("control message too large");
    }
    let mut buf = vec![0u8; len];
    recv.read_exact(&mut buf)
        .await
        .context("read control body")?;
    decode_payload(&buf)
}

fn load_or_create_control_secret(path: &Path) -> Result<SecretKey> {
    if path.is_file() {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read control secret {}", path.display()))?;
        let stored: StoredControlSecret = serde_json::from_str(text.trim())
            .with_context(|| format!("parse control secret {}", path.display()))?;
        let bytes = B64
            .decode(stored.secret_key.trim())
            .context("decode control secret key")?;
        let arr: [u8; 32] = bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("control secret key must be 32 bytes"))?;
        return Ok(SecretKey::from_bytes(&arr));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
    }
    let key = SecretKey::generate();
    let stored = StoredControlSecret {
        secret_key: B64.encode(key.to_bytes()),
    };
    let text = serde_json::to_string_pretty(&stored).context("encode control secret")?;
    // Owner-only (0600): this is the gateway's private Iroh key.
    let mut opts = std::fs::OpenOptions::new();
    opts.create(true).write(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    {
        use std::io::Write;
        opts.open(path)
            .and_then(|mut f| f.write_all(text.as_bytes()))
            .with_context(|| format!("write control secret {}", path.display()))?;
    }
    info!(path = %path.display(), "wrote new iroh control hub secret key");
    Ok(key)
}

#[derive(Debug, serde::Serialize, serde::Deserialize)]
struct StoredControlSecret {
    secret_key: String,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ControlClient;
    use aqd_proto::ControlHello;
    use std::time::Duration;

    #[tokio::test]
    async fn offline_control_hello_roundtrip() {
        let hub = ControlHub::bind_with_secret_key(None, IrohBind::Loopback)
            .await
            .expect("bind offline control hub");
        let addr = hub.control_addr().await;
        let (hello_tx, mut hello_rx) = tokio::sync::mpsc::unbounded_channel();
        hub.spawn_acceptor(
            Arc::new(move |msg| {
                let hello_tx = hello_tx.clone();
                Box::pin(async move {
                    if let ControlMessage::Hello { hello } = msg {
                        let _ = hello_tx.send(hello.worker_id);
                    }
                })
            }),
            None,
        );

        let worker_id = Uuid::new_v4();
        let (client, _) = ControlClient::connect(
            &addr,
            ControlHello {
                worker_id,
                network_id: Uuid::new_v4(),
                worker_public_key: "test".into(),
                iroh_endpoint_id: "test".into(),
            },
            Vec::new(),
            |_| {},
            IrohBind::Loopback,
        )
        .await
        .expect("connect offline control");

        let got = tokio::time::timeout(Duration::from_secs(5), hello_rx.recv())
            .await
            .expect("hello timeout")
            .expect("hello dropped");
        assert_eq!(got, worker_id);

        client.shutdown().await;
        hub.close().await;
    }
}
