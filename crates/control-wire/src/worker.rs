//! Worker-side Iroh control client.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use iroh::Endpoint;
use aqd_proto::{
    ControlHello, ControlMessage, PrefillProgress, StageComplete, StageReady, TokenChunk,
    WorkerHeartbeat,
};
use tokio::io::AsyncWriteExt;
use tokio::sync::{mpsc, watch, Mutex};
use tokio::task::JoinHandle;
use tracing::{debug, info, warn};

use crate::codec::{decode_message, encode_message};
use crate::CONTROL_ALPN;
use aqd_stage_wire::{bind_iroh_endpoint, decode_endpoint_addr, IrohBind};

/// Bound each dial step so sleep/wake cannot stall the reconnect loop forever.
const CONTROL_DIAL_TIMEOUT: Duration = Duration::from_secs(30);

/// Two-lane outbound queue. Heartbeats and control signals go on `priority`;
/// high-volume token streaming goes on `bulk`. The send task always drains
/// `priority` first so a heartbeat can never be starved behind streamed tokens
/// (which would otherwise make an actively-decoding worker look stale).
struct OutboundChannels {
    priority: mpsc::Sender<ControlMessage>,
    bulk: mpsc::Sender<ControlMessage>,
}

struct ControlClientInner {
    outbound: Mutex<Option<OutboundChannels>>,
    endpoint: Arc<Endpoint>,
    send_task: Mutex<Option<JoinHandle<()>>>,
    recv_task: Mutex<Option<JoinHandle<()>>>,
}

pub struct ControlClient {
    inner: Arc<ControlClientInner>,
}

impl ControlClient {
    /// Dial the gateway, send `hello` and then `introduction`, and start reading.
    pub async fn connect(
        control_addr: &str,
        hello: ControlHello,
        introduction: Vec<ControlMessage>,
        on_message: impl FnMut(ControlMessage) + Send + 'static,
        bind: IrohBind,
    ) -> Result<(Arc<Self>, watch::Receiver<bool>)> {
        let (connected_tx, connected_rx) = watch::channel(true);
        let endpoint = Arc::new(
            bind_iroh_endpoint(vec![CONTROL_ALPN.to_vec()], bind, None)
                .await
                .context("bind worker control endpoint")?,
        );

        match Self::dial(
            endpoint.clone(),
            control_addr,
            hello,
            introduction,
            on_message,
            connected_tx,
            bind,
        )
        .await
        {
            Ok(client) => Ok((client, connected_rx)),
            Err(err) => {
                if !endpoint.is_closed() {
                    endpoint.close().await;
                }
                Err(err)
            }
        }
    }

    async fn dial(
        endpoint: Arc<Endpoint>,
        control_addr: &str,
        hello: ControlHello,
        introduction: Vec<ControlMessage>,
        mut on_message: impl FnMut(ControlMessage) + Send + 'static,
        connected_tx: watch::Sender<bool>,
        bind: IrohBind,
    ) -> Result<Arc<Self>> {
        if bind.use_relays() {
            tokio::time::timeout(CONTROL_DIAL_TIMEOUT, endpoint.online())
                .await
                .map_err(|_| anyhow::anyhow!("timed out waiting for worker control relay"))?;
        }

        let addr = decode_endpoint_addr(control_addr)?;
        let conn = tokio::time::timeout(CONTROL_DIAL_TIMEOUT, endpoint.connect(addr, CONTROL_ALPN))
            .await
            .map_err(|_| anyhow::anyhow!("timed out connecting to gateway control"))?
            .context("connect gateway control")?;

        let (mut send, mut recv) = tokio::time::timeout(CONTROL_DIAL_TIMEOUT, conn.open_bi())
            .await
            .map_err(|_| anyhow::anyhow!("timed out opening control bi-stream"))?
            .context("open control bi-stream")?;

        let hello_bytes = encode_message(&ControlMessage::Hello { hello })?;
        let introduction = introduction
            .iter()
            .map(encode_message)
            .collect::<Result<Vec<_>>>()?;
        tokio::time::timeout(CONTROL_DIAL_TIMEOUT, async {
            send.write_all(&hello_bytes).await?;
            for bytes in &introduction {
                send.write_all(bytes).await?;
            }
            send.flush().await?;
            Ok::<(), std::io::Error>(())
        })
        .await
        .map_err(|_| anyhow::anyhow!("timed out sending control hello"))?
        .context("send control hello")?;

        let (priority_tx, mut priority_rx) = mpsc::channel::<ControlMessage>(64);
        let (bulk_tx, mut bulk_rx) = mpsc::channel::<ControlMessage>(256);
        let endpoint_send = endpoint.clone();
        let send_task = tokio::spawn(async move {
            loop {
                // Biased select: always prefer the priority lane so heartbeats
                // are written before any queued token chunks.
                let msg = tokio::select! {
                    biased;
                    Some(msg) = priority_rx.recv() => msg,
                    Some(msg) = bulk_rx.recv() => msg,
                    else => break,
                };
                let bytes = match encode_message(&msg) {
                    Ok(b) => b,
                    Err(err) => {
                        warn!(%err, "encode control message failed");
                        continue;
                    }
                };
                if send.write_all(&bytes).await.is_err() {
                    break;
                }
                let _ = send.flush().await;
            }
            if !endpoint_send.is_closed() {
                let _ = endpoint_send.close().await;
            }
        });

        let connected_flag = connected_tx.clone();
        let recv_task = tokio::spawn(async move {
            loop {
                let mut len_buf = [0u8; 4];
                if recv.read_exact(&mut len_buf).await.is_err() {
                    break;
                }
                let len = u32::from_be_bytes(len_buf) as usize;
                if len > crate::codec::MAX_CONTROL_BYTES {
                    warn!(len, "control message too large");
                    break;
                }
                let mut buf = vec![0u8; len];
                if recv.read_exact(&mut buf).await.is_err() {
                    break;
                }
                let mut frame = Vec::with_capacity(4 + len);
                frame.extend_from_slice(&len_buf);
                frame.extend_from_slice(&buf);
                match decode_message(&frame) {
                    Ok(msg) => on_message(msg),
                    Err(err) => warn!(%err, "invalid control message"),
                }
            }
            let _ = connected_flag.send(false);
            debug!("control client recv loop stopped");
        });

        Ok(Arc::new(Self {
            inner: Arc::new(ControlClientInner {
                outbound: Mutex::new(Some(OutboundChannels {
                    priority: priority_tx,
                    bulk: bulk_tx,
                })),
                endpoint,
                send_task: Mutex::new(Some(send_task)),
                recv_task: Mutex::new(Some(recv_task)),
            }),
        }))
    }

    /// Close the outbound channel, stop I/O tasks, and shut down the Iroh endpoint.
    pub async fn shutdown(&self) {
        *self.inner.outbound.lock().await = None;

        if let Some(task) = self.inner.send_task.lock().await.take() {
            let _ = tokio::time::timeout(Duration::from_secs(5), task).await;
        }

        if let Some(task) = self.inner.recv_task.lock().await.take() {
            let _ = tokio::time::timeout(Duration::from_secs(2), task).await;
        }

        if !self.inner.endpoint.is_closed() {
            info!(endpoint_id = %self.inner.endpoint.id(), "closing worker control endpoint");
            self.inner.endpoint.close().await;
        }
    }

    pub async fn send(&self, msg: ControlMessage) -> Result<()> {
        let tx = {
            let guard = self.inner.outbound.lock().await;
            let channels = guard.as_ref().context("control client shut down")?;
            // Token streaming is high-volume and non-critical for liveness; keep it
            // on the bulk lane so it can't delay heartbeats on the priority lane.
            if matches!(msg, ControlMessage::TokenChunk { .. }) {
                channels.bulk.clone()
            } else {
                channels.priority.clone()
            }
        };
        tx.send(msg)
            .await
            .context("control outbound channel closed")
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
}
