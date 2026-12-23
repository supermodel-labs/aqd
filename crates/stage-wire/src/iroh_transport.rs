//! Iroh-based activation transport for cross-network stage handoff.

use std::collections::{HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use aqd_proto::ActivationFrame;
use base64::Engine;
use iroh::endpoint::{presets, PortmapperConfig};
use iroh::{Endpoint, EndpointAddr, RelayMode, SecretKey, TransportAddr, Watcher};
use tokio::sync::Mutex;
use tracing::{debug, info, warn};
use uuid::Uuid;

pub const ACTIVATION_ALPN: &[u8] = b"aqd/activation/1";

const ADDR_PREFIX: &str = "iroh:";

/// How long to wait for n0 relay registration before failing a relay-mode bind.
const RELAY_ONLINE_TIMEOUT: Duration = Duration::from_secs(30);

/// Returned when [`Endpoint::accept`] yields `None` after close.
pub const ENDPOINT_CLOSED: &str = "iroh endpoint closed";

/// How to bind Iroh when forming the control / activation mesh.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrohBind {
    /// n0 relays + default discovery (production / cross-NAT).
    Relays,
    /// No relays; bind loopback only (same-host `--dev`).
    Loopback,
    /// No relays; bind all IPv4 interfaces for multi-host LAN air-gap.
    /// IPv6-only LANs are not supported (bind is `0.0.0.0` only).
    Lan,
}

impl IrohBind {
    pub fn use_relays(self) -> bool {
        matches!(self, Self::Relays)
    }
}

/// Bind an Iroh endpoint.
///
/// [`IrohBind::Relays`] uses n0 relays. [`IrohBind::Loopback`] and [`IrohBind::Lan`]
/// disable relays, DNS discovery, and portmapping for offline / LAN-only meshes.
/// Does not wait for [`Endpoint::online`] — callers that need a relay-reachable
/// address should wait themselves (and close the endpoint on timeout).
pub async fn bind_iroh_endpoint(
    alpns: Vec<Vec<u8>>,
    bind: IrohBind,
    secret_key: Option<SecretKey>,
) -> Result<Endpoint> {
    let mut builder = Endpoint::builder(presets::N0).alpns(alpns);
    if let Some(secret_key) = secret_key {
        builder = builder.secret_key(secret_key);
    }
    match bind {
        IrohBind::Relays => {
            builder = builder.relay_mode(RelayMode::Default);
        }
        IrohBind::Loopback | IrohBind::Lan => {
            builder = builder
                .relay_mode(RelayMode::Disabled)
                .clear_address_lookup()
                .portmapper_config(PortmapperConfig::Disabled)
                .clear_ip_transports();
            let bind_addr = match bind {
                IrohBind::Loopback => "127.0.0.1:0",
                IrohBind::Lan => "0.0.0.0:0",
                IrohBind::Relays => unreachable!(),
            };
            builder = builder
                .bind_addr(bind_addr)
                .map_err(|err| anyhow::anyhow!("bind iroh {bind_addr}: {err}"))?;
        }
    }
    let endpoint = builder.bind().await.context("bind iroh endpoint")?;
    if !bind.use_relays() {
        wait_for_local_addrs(&endpoint, bind).await?;
    }
    if matches!(bind, IrohBind::Lan) {
        let addr = endpoint_advertise_addr(&endpoint);
        let ips: Vec<SocketAddr> = addr.ip_addrs().copied().collect();
        if !ips.iter().any(|s| is_dialable_lan_ip(s.ip())) {
            warn!(
                ?ips,
                bound = ?endpoint.bound_sockets(),
                "LAN Iroh bind advertised no private IPs; remote workers cannot dial this endpoint"
            );
        } else {
            info!(?ips, "LAN Iroh bind advertised direct addresses");
        }
    }
    Ok(endpoint)
}

/// Dialable address: magicsock `addr()`, bound sockets, and LAN IPs for `0.0.0.0` binds.
pub fn endpoint_advertise_addr(endpoint: &Endpoint) -> EndpointAddr {
    let mut addr = endpoint.addr();
    if addr.ip_addrs().next().is_none() {
        for sock in endpoint.bound_sockets() {
            if !sock.ip().is_unspecified() {
                addr.addrs.insert(TransportAddr::Ip(sock));
            }
        }
    }
    expand_unspecified_bind_addrs(&mut addr, &endpoint.bound_sockets());
    ensure_lan_loopback_addrs(&mut addr);
    addr
}

/// Replace loopback IPs in an advertised token with `host` (same UDP ports).
///
/// LAN joiners enroll over HTTP against a private gateway URL, then dial Iroh
/// using `control_addr`. If the hub snapshotted `127.0.0.1` before magicsock
/// learned its LAN IP, rewrite so the joiner dials the host it already reached.
pub fn rewrite_loopback_endpoint_token(token: &str, host: IpAddr) -> Result<String> {
    if host.is_loopback() || host.is_unspecified() {
        return Ok(token.to_string());
    }
    let mut addr = decode_endpoint_addr(token)?;
    if !rewrite_loopback_addrs(&mut addr, host) {
        return Ok(token.to_string());
    }
    encode_endpoint_addr(&addr)
}

fn rewrite_loopback_addrs(addr: &mut EndpointAddr, host: IpAddr) -> bool {
    let mut changed = false;
    let old = std::mem::take(&mut addr.addrs);
    for entry in old {
        match entry {
            TransportAddr::Ip(sa) if sa.ip().is_loopback() => {
                addr.addrs
                    .insert(TransportAddr::Ip(SocketAddr::new(host, sa.port())));
                changed = true;
            }
            other => {
                addr.addrs.insert(other);
            }
        }
    }
    changed
}

fn expand_unspecified_bind_addrs(addr: &mut EndpointAddr, bound: &[SocketAddr]) {
    let ports: Vec<u16> = bound
        .iter()
        .filter(|sock| sock.ip().is_unspecified())
        .map(|sock| sock.port())
        .collect();
    if ports.is_empty() {
        return;
    }
    let lan_ips = private_lan_ipv4s();
    for port in ports {
        for ip in &lan_ips {
            addr.addrs
                .insert(TransportAddr::Ip(SocketAddr::new(IpAddr::V4(*ip), port)));
        }
        // Keep loopback so the hub's own Loopback-bound worker can still dial.
        addr.addrs.insert(TransportAddr::Ip(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            port,
        )));
    }
    addr.addrs.retain(|entry| match entry {
        TransportAddr::Ip(sa) => !sa.ip().is_unspecified(),
        _ => true,
    });
}

/// Ensure a Lan-bound advertise set always includes loopback for same-host workers.
///
/// When magicsock already published private IPs (no unspecified `bound_sockets`),
/// [`expand_unspecified_bind_addrs`] is a no-op — without this, a Loopback-bound
/// hub worker cannot dial the control plane.
fn ensure_lan_loopback_addrs(addr: &mut EndpointAddr) {
    let ports: Vec<u16> = addr
        .ip_addrs()
        .filter(|sock| is_dialable_lan_ip(sock.ip()))
        .map(|sock| sock.port())
        .collect();
    for port in ports {
        addr.addrs.insert(TransportAddr::Ip(SocketAddr::new(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            port,
        )));
    }
}

fn is_dialable_lan_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => (v4.is_private() || v4.is_link_local()) && !v4.is_loopback(),
        IpAddr::V6(v6) => {
            (v6.segments()[0] & 0xfe00) == 0xfc00 || (v6.segments()[0] & 0xffc0) == 0xfe80
        }
    }
}

/// Private / link-local IPv4s chosen as the source address for LAN-like routes.
fn private_lan_ipv4s() -> Vec<Ipv4Addr> {
    let mut ips = Vec::new();
    for dest in [
        "1.1.1.1:1",
        "192.168.0.1:1",
        "192.168.1.1:1",
        "10.0.0.1:1",
        "172.16.0.1:1",
        "169.254.1.1:1",
    ] {
        let Ok(sock) = std::net::UdpSocket::bind("0.0.0.0:0") else {
            continue;
        };
        if sock.connect(dest).is_err() {
            continue;
        }
        let Ok(SocketAddr::V4(addr)) = sock.local_addr() else {
            continue;
        };
        let ip = *addr.ip();
        if (ip.is_private() || ip.is_link_local()) && !ip.is_loopback() && !ips.contains(&ip) {
            ips.push(ip);
        }
    }
    ips
}

fn has_lan_ip(addr: &EndpointAddr) -> bool {
    addr.ip_addrs().any(|sock| is_dialable_lan_ip(sock.ip()))
}

async fn wait_for_local_addrs(endpoint: &Endpoint, bind: IrohBind) -> Result<()> {
    let has_any = || !endpoint_advertise_addr(endpoint).is_empty();
    let has_lan = || has_lan_ip(&endpoint_advertise_addr(endpoint));
    if has_any() && (!matches!(bind, IrohBind::Lan) || has_lan()) {
        return Ok(());
    }
    let mut watcher = endpoint.watch_addr();
    let wait = async {
        loop {
            if matches!(bind, IrohBind::Lan) {
                if has_lan() {
                    return Ok(());
                }
            } else if has_any() {
                return Ok(());
            }
            watcher
                .updated()
                .await
                .map_err(|_| anyhow::anyhow!("iroh address watcher disconnected"))?;
        }
    };
    match tokio::time::timeout(Duration::from_secs(5), wait).await {
        Ok(result) => result,
        Err(_) => {
            if endpoint_advertise_addr(endpoint).is_empty() {
                anyhow::bail!("timed out waiting for local iroh addresses");
            }
            Ok(())
        }
    }
}

/// Shared Iroh endpoint for accepting and initiating activation streams.
pub struct ActivationEndpoint {
    endpoint: Endpoint,
    /// Per-job FIFO of accepted activation frames awaiting that job's handler.
    delivered: Mutex<HashMap<Uuid, VecDeque<ActivationFrame>>>,
    /// Per-job last keepalive (or other activity) that should extend idle waits.
    last_activity: Mutex<HashMap<Uuid, tokio::time::Instant>>,
    decode_sessions: Mutex<HashMap<Uuid, iroh::endpoint::Connection>>,
}

/// Outbound session: one QUIC connection carrying many activation uni-streams
/// (streamed prefill chunks, keepalives, then decode-channel handshake).
pub struct ActivationSession {
    conn: iroh::endpoint::Connection,
}

/// Persistent QUIC session for cooperative decode (upstream opens outbound to downstream).
#[derive(Clone)]
pub struct DecodeSession {
    conn: iroh::endpoint::Connection,
}

impl ActivationEndpoint {
    /// Bind an Iroh endpoint with default relays for NAT traversal.
    pub async fn bind() -> Result<Arc<Self>> {
        Self::bind_mode(IrohBind::Relays).await
    }

    /// Bind an activation endpoint (`true` = relays, `false` = loopback direct).
    pub async fn bind_with_relays(use_relays: bool) -> Result<Arc<Self>> {
        Self::bind_mode(if use_relays {
            IrohBind::Relays
        } else {
            IrohBind::Loopback
        })
        .await
    }

    /// Bind an activation endpoint with an explicit transport mode.
    pub async fn bind_mode(bind: IrohBind) -> Result<Arc<Self>> {
        let endpoint = bind_iroh_endpoint(vec![ACTIVATION_ALPN.to_vec()], bind, None)
            .await
            .context("bind iroh activation endpoint")?;

        if bind.use_relays() {
            if tokio::time::timeout(RELAY_ONLINE_TIMEOUT, endpoint.online())
                .await
                .is_err()
            {
                endpoint.close().await;
                anyhow::bail!("timed out waiting for iroh relay registration");
            }
        } else {
            info!(
                endpoint_id = %endpoint.id(),
                ?bind,
                "iroh activation endpoint bound (relays disabled)"
            );
        }

        let advertise_token = encode_endpoint_addr(&endpoint_advertise_addr(&endpoint))?;
        debug!(
            endpoint_id = %endpoint.id(),
            %advertise_token,
            ?bind,
            "iroh activation endpoint online"
        );

        Ok(Arc::new(Self {
            endpoint,
            delivered: Mutex::new(HashMap::new()),
            last_activity: Mutex::new(HashMap::new()),
            decode_sessions: Mutex::new(HashMap::new()),
        }))
    }

    /// Current dial address (refreshed from relay/direct discovery state).
    pub fn advertise_token(&self) -> Result<String> {
        encode_endpoint_addr(&endpoint_advertise_addr(&self.endpoint))
    }

    pub fn endpoint_id(&self) -> iroh::EndpointId {
        self.endpoint.id()
    }

    pub fn is_closed(&self) -> bool {
        self.endpoint.is_closed()
    }

    pub async fn close(&self) {
        if self.endpoint.is_closed() {
            return;
        }
        for (_, conn) in self.decode_sessions.lock().await.drain() {
            let _ = conn.close(0u8.into(), b"");
        }
        debug!(endpoint_id = %self.endpoint.id(), "closing iroh activation endpoint");
        self.endpoint.close().await;
    }

    pub async fn deliver_activation(&self, frame: ActivationFrame) {
        let job_id = frame.job_id;
        self.delivered
            .lock()
            .await
            .entry(job_id)
            .or_default()
            .push_back(frame);
    }

    /// Extend idle waits for `job_id` without delivering a real activation payload.
    pub async fn touch_activation_activity(&self, job_id: Uuid) {
        self.last_activity
            .lock()
            .await
            .insert(job_id, tokio::time::Instant::now());
    }

    /// Drop any buffered frames / activity state for a finished or aborted job.
    pub async fn clear_activation_job(&self, job_id: Uuid) {
        self.delivered.lock().await.remove(&job_id);
        self.last_activity.lock().await.remove(&job_id);
    }

    pub async fn register_decode_session(&self, job_id: Uuid, conn: iroh::endpoint::Connection) {
        self.decode_sessions.lock().await.insert(job_id, conn);
    }

    pub async fn take_decode_session(&self, job_id: Uuid) -> Option<DecodeSession> {
        self.decode_sessions
            .lock()
            .await
            .remove(&job_id)
            .map(|conn| DecodeSession { conn })
    }

    pub async fn wait_for_decode_session(
        &self,
        job_id: Uuid,
        timeout: Duration,
    ) -> Result<DecodeSession> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(session) = self.take_decode_session(job_id).await {
                return Ok(session);
            }
            if tokio::time::Instant::now() >= deadline {
                anyhow::bail!("timed out waiting for decode session from upstream");
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Wait for the next activation frame for `job_id`.
    ///
    /// `idle_timeout` is measured from the start of the wait and resets whenever
    /// [`Self::touch_activation_activity`] runs for the same job (upstream prefill keepalive).
    pub async fn wait_for_activation(
        &self,
        job_id: Uuid,
        idle_timeout: Duration,
    ) -> Result<ActivationFrame> {
        let mut deadline = tokio::time::Instant::now() + idle_timeout;
        let mut last_seen_activity = self.last_activity.lock().await.get(&job_id).copied();
        loop {
            {
                let mut delivered = self.delivered.lock().await;
                if let Some(queue) = delivered.get_mut(&job_id) {
                    if let Some(frame) = queue.pop_front() {
                        if queue.is_empty() {
                            delivered.remove(&job_id);
                        }
                        return Ok(frame);
                    }
                }
            }
            let activity = self.last_activity.lock().await.get(&job_id).copied();
            if activity != last_seen_activity {
                last_seen_activity = activity;
                deadline = tokio::time::Instant::now() + idle_timeout;
            }
            if tokio::time::Instant::now() >= deadline {
                anyhow::bail!("timed out waiting for activation delivery");
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Accept one inbound QUIC connection (handshake only). Caller multiplexes uni-streams.
    pub async fn accept_connection(&self) -> Result<iroh::endpoint::Connection> {
        let incoming = match self.endpoint.accept().await {
            None => anyhow::bail!(ENDPOINT_CLOSED),
            Some(incoming) => incoming,
        };
        incoming.await.context("complete iroh handshake")
    }

    /// Read the next activation frame from an accepted connection's uni-stream.
    pub async fn accept_frame_on(conn: &iroh::endpoint::Connection) -> Result<ActivationFrame> {
        let mut recv = conn
            .accept_uni()
            .await
            .context("accept activation uni-stream")?;
        read_activation_from_stream(&mut recv).await
    }

    /// Accept one inbound activation uni-stream on a fresh connection.
    /// Prefer [`Self::accept_connection`] + [`Self::accept_frame_on`] for multiplexed sessions.
    pub async fn accept_activation(&self) -> Result<(ActivationFrame, iroh::endpoint::Connection)> {
        let conn = self.accept_connection().await?;
        let frame = Self::accept_frame_on(&conn).await?;
        Ok((frame, conn))
    }

    /// Open a persistent outbound session for streamed prefill (+ later decode).
    pub async fn open_activation_session(
        &self,
        downstream_token: &str,
    ) -> Result<ActivationSession> {
        let addr = decode_endpoint_addr(downstream_token)?;
        let conn = self
            .endpoint
            .connect(addr, ACTIVATION_ALPN)
            .await
            .context("connect iroh activation session")?;
        debug!("opened outbound activation session");
        Ok(ActivationSession { conn })
    }

    /// One-shot connect + send (legacy / reply path). Prefer [`ActivationSession`] for jobs.
    pub async fn send_activation(
        &self,
        downstream_token: &str,
        frame: &ActivationFrame,
    ) -> Result<()> {
        let session = self.open_activation_session(downstream_token).await?;
        session.send_frame(frame).await?;
        // Stay connected until downstream reads and closes (dropping `conn` tears down QUIC).
        session.wait_closed().await;
        Ok(())
    }

    /// Open a persistent outbound session for WAN decode (upstream → downstream).
    pub async fn open_decode_session(
        &self,
        peer_token: &str,
        frame: &ActivationFrame,
    ) -> Result<DecodeSession> {
        let session = self.open_activation_session(peer_token).await?;
        session.into_decode_session(frame).await
    }

    /// Request/response on an existing decode session (downstream → upstream over upstream-opened conn).
    pub async fn decode_session_roundtrip(
        &self,
        session: &DecodeSession,
        request: &ActivationFrame,
    ) -> Result<ActivationFrame> {
        let mut send = session
            .conn
            .open_uni()
            .await
            .context("open decode request uni")?;
        let bytes = crate::encode_frame(request)?;
        send.write_all(&bytes)
            .await
            .context("write decode request")?;
        send.finish().context("finish decode request")?;
        let mut recv = session
            .conn
            .accept_uni()
            .await
            .context("accept decode response uni")?;
        read_activation_from_stream(&mut recv).await
    }

    /// Serve decode requests on a session opened by [`Self::open_decode_session`].
    pub async fn serve_decode_session<F, Fut>(session: DecodeSession, mut handle: F) -> Result<()>
    where
        F: FnMut(ActivationFrame) -> Fut,
        Fut: std::future::Future<Output = Result<ActivationFrame>>,
    {
        loop {
            let mut recv = match session.conn.accept_uni().await {
                Ok(recv) => recv,
                Err(err) => {
                    debug!(%err, "decode session accept ended");
                    break;
                }
            };
            let request = match read_activation_from_stream(&mut recv).await {
                Ok(frame) => frame,
                Err(err) => {
                    debug!(%err, "decode session read ended");
                    break;
                }
            };
            let response = handle(request).await?;
            let mut send = session
                .conn
                .open_uni()
                .await
                .context("open decode response uni")?;
            let bytes = crate::encode_frame(&response)?;
            send.write_all(&bytes)
                .await
                .context("write decode response")?;
            send.finish().context("finish decode response")?;
        }
        Ok(())
    }
}

impl ActivationSession {
    /// Send one activation frame as a finished uni-stream; keep the connection open.
    pub async fn send_frame(&self, frame: &ActivationFrame) -> Result<()> {
        let mut send = self
            .conn
            .open_uni()
            .await
            .context("open activation uni-stream")?;
        let bytes = crate::encode_frame(frame)?;
        send.write_all(&bytes)
            .await
            .context("write activation frame")?;
        send.finish().context("finish activation stream")?;
        debug!(len = bytes.len(), job_id = %frame.job_id, "sent activation frame on session");
        Ok(())
    }

    /// Send the decode-channel handshake and convert into a cooperative decode session.
    pub async fn into_decode_session(self, handshake: &ActivationFrame) -> Result<DecodeSession> {
        self.send_frame(handshake).await?;
        debug!(job_id = %handshake.job_id, "promoted activation session to decode session");
        Ok(DecodeSession { conn: self.conn })
    }

    /// Wait until the peer closes the connection (one-shot send helper).
    pub async fn wait_closed(self) {
        let _ = self.conn.closed().await;
    }
}

async fn read_activation_from_stream(
    recv: &mut iroh::endpoint::RecvStream,
) -> Result<ActivationFrame> {
    let mut len_buf = [0u8; 4];
    recv.read_exact(&mut len_buf)
        .await
        .context("read activation frame length")?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > crate::MAX_FRAME_BYTES {
        anyhow::bail!("activation frame too large: {len}");
    }
    let mut buf = vec![0u8; len];
    recv.read_exact(&mut buf)
        .await
        .context("read activation frame body")?;
    let frame = crate::decode_frame(&buf)?;
    debug!(len, job_id = %frame.job_id, "received activation frame over iroh");
    Ok(frame)
}

pub fn encode_endpoint_addr(addr: &EndpointAddr) -> Result<String> {
    let json = serde_json::to_vec(addr).context("serialize iroh EndpointAddr")?;
    let encoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(json);
    Ok(format!("{ADDR_PREFIX}{encoded}"))
}

pub fn decode_endpoint_addr(token: &str) -> Result<EndpointAddr> {
    let encoded = token
        .strip_prefix(ADDR_PREFIX)
        .with_context(|| format!("expected iroh endpoint token with prefix {ADDR_PREFIX}"))?;
    let json = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(encoded)
        .context("decode iroh endpoint token")?;
    serde_json::from_slice(&json).context("parse iroh EndpointAddr")
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_proto::{ActivationFrame, WireDtype};
    use uuid::Uuid;

    fn sample_frame(job_id: Uuid, payload: Vec<u8>, done: bool) -> ActivationFrame {
        ActivationFrame {
            job_id,
            from_stage: 0,
            to_stage: 1,
            seq_pos: 0,
            dtype: WireDtype::F32,
            payload,
            done,
            wire_auth: String::new(),
            reply_addr: None,
            sender_listen_addr: None,
        }
    }

    #[tokio::test]
    async fn activation_uni_roundtrip() {
        let downstream = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("downstream bind");
        let upstream = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("upstream bind");

        let token = downstream.advertise_token().expect("downstream token");
        let job_id = Uuid::new_v4();
        let frame = sample_frame(job_id, vec![1, 2, 3, 4], true);

        let downstream_task = {
            let downstream = downstream.clone();
            tokio::spawn(async move {
                let (got, conn) = downstream.accept_activation().await.expect("accept");
                conn.close(0u8.into(), b"");
                got
            })
        };

        upstream
            .send_activation(&token, &frame)
            .await
            .expect("send activation");

        let got = downstream_task.await.expect("join");
        assert_eq!(got.job_id, job_id);
        assert_eq!(got.payload, frame.payload);
    }

    #[tokio::test]
    async fn activation_session_streams_multiple_frames() {
        let downstream = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("downstream bind");
        let upstream = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("upstream bind");
        let token = downstream.advertise_token().expect("downstream token");
        let job_id = Uuid::new_v4();

        let reader = {
            let downstream = downstream.clone();
            tokio::spawn(async move {
                let conn = downstream.accept_connection().await.expect("accept conn");
                let a = ActivationEndpoint::accept_frame_on(&conn)
                    .await
                    .expect("frame a");
                let b = ActivationEndpoint::accept_frame_on(&conn)
                    .await
                    .expect("frame b");
                conn.close(0u8.into(), b"");
                (a, b)
            })
        };

        let session = upstream
            .open_activation_session(&token)
            .await
            .expect("open session");
        session
            .send_frame(&sample_frame(job_id, vec![1], false))
            .await
            .expect("send a");
        session
            .send_frame(&sample_frame(job_id, vec![2, 2], true))
            .await
            .expect("send b");

        let (a, b) = reader.await.expect("join");
        assert_eq!(a.payload, vec![1]);
        assert_eq!(b.payload, vec![2, 2]);
        assert!(b.done);
    }

    #[tokio::test]
    async fn wait_for_activation_idle_resets_on_touch() {
        let ep = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("bind");
        let job_id = Uuid::new_v4();
        let other_job = Uuid::new_v4();
        let waiter_ep = ep.clone();
        let waiter = tokio::spawn(async move {
            waiter_ep
                .wait_for_activation(job_id, Duration::from_millis(250))
                .await
        });

        tokio::time::sleep(Duration::from_millis(120)).await;
        // Activity for a different job must not keep this waiter alive.
        ep.touch_activation_activity(other_job).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        ep.touch_activation_activity(job_id).await;
        tokio::time::sleep(Duration::from_millis(120)).await;
        ep.touch_activation_activity(job_id).await;
        tokio::time::sleep(Duration::from_millis(120)).await;

        ep.deliver_activation(sample_frame(job_id, vec![9, 9, 9, 9], true))
            .await;

        let got = waiter.await.expect("join").expect("frame");
        assert_eq!(got.job_id, job_id);
        assert_eq!(got.payload, vec![9, 9, 9, 9]);
    }

    #[tokio::test]
    async fn wait_for_activation_times_out_without_touch() {
        let ep = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("bind");
        let err = ep
            .wait_for_activation(Uuid::new_v4(), Duration::from_millis(80))
            .await
            .expect_err("should idle-timeout");
        assert!(
            err.to_string().contains("timed out waiting for activation"),
            "unexpected err: {err}"
        );
    }

    #[tokio::test]
    async fn concurrent_jobs_do_not_steal_frames() {
        let ep = ActivationEndpoint::bind_with_relays(false)
            .await
            .expect("bind");
        let job_a = Uuid::new_v4();
        let job_b = Uuid::new_v4();

        ep.deliver_activation(sample_frame(job_b, vec![2], true))
            .await;
        ep.deliver_activation(sample_frame(job_a, vec![1], true))
            .await;

        let got_a = ep
            .wait_for_activation(job_a, Duration::from_millis(200))
            .await
            .expect("job a");
        let got_b = ep
            .wait_for_activation(job_b, Duration::from_millis(200))
            .await
            .expect("job b");
        assert_eq!(got_a.payload, vec![1]);
        assert_eq!(got_b.payload, vec![2]);
    }

    #[test]
    fn expand_unspecified_bind_adds_dialable_ip() {
        let secret = iroh::SecretKey::generate();
        let mut addr = EndpointAddr::from(secret.public());
        expand_unspecified_bind_addrs(&mut addr, &["0.0.0.0:52889".parse().unwrap()]);
        let ips: Vec<_> = addr.ip_addrs().copied().collect();
        assert!(
            ips.iter()
                .any(|s| s.port() == 52889 && !s.ip().is_unspecified()),
            "expected a dialable IP for an unspecified bind, got {ips:?}"
        );
        assert!(ips.iter().all(|s| !s.ip().is_unspecified()));
    }

    #[test]
    fn ensure_lan_loopback_when_only_private_ips_advertised() {
        let secret = iroh::SecretKey::generate();
        let mut addr = EndpointAddr::from(secret.public());
        addr.addrs
            .insert(TransportAddr::Ip("192.168.1.20:52889".parse().unwrap()));
        ensure_lan_loopback_addrs(&mut addr);
        let ips: Vec<_> = addr.ip_addrs().copied().collect();
        assert!(
            ips.iter()
                .any(|s| s.ip().is_loopback() && s.port() == 52889),
            "expected loopback dial addr beside LAN IP, got {ips:?}"
        );
    }

    #[test]
    fn roundtrip_endpoint_token() {
        let secret = iroh::SecretKey::generate();
        let addr = EndpointAddr::from(secret.public());
        let token = encode_endpoint_addr(&addr).unwrap();
        assert!(token.starts_with(ADDR_PREFIX));
        let back = decode_endpoint_addr(&token).unwrap();
        assert_eq!(back, addr);
    }

    #[test]
    fn rewrite_loopback_token_uses_lan_host_port() {
        let secret = iroh::SecretKey::generate();
        let mut addr = EndpointAddr::from(secret.public());
        addr.addrs
            .insert(TransportAddr::Ip("127.0.0.1:52889".parse().unwrap()));
        let token = encode_endpoint_addr(&addr).unwrap();
        let rewritten =
            rewrite_loopback_endpoint_token(&token, "192.168.50.10".parse().unwrap()).unwrap();
        let back = decode_endpoint_addr(&rewritten).unwrap();
        let ips: Vec<_> = back.ip_addrs().copied().collect();
        assert_eq!(ips, vec!["192.168.50.10:52889".parse().unwrap()]);
        assert_eq!(back.id, addr.id);
    }

    #[test]
    fn rewrite_skips_loopback_host() {
        let secret = iroh::SecretKey::generate();
        let mut addr = EndpointAddr::from(secret.public());
        addr.addrs
            .insert(TransportAddr::Ip("127.0.0.1:1".parse().unwrap()));
        let token = encode_endpoint_addr(&addr).unwrap();
        let rewritten =
            rewrite_loopback_endpoint_token(&token, "127.0.0.1".parse().unwrap()).unwrap();
        assert_eq!(rewritten, token);
    }

    #[test]
    fn rewrite_preserves_existing_lan_addrs() {
        let secret = iroh::SecretKey::generate();
        let mut addr = EndpointAddr::from(secret.public());
        addr.addrs
            .insert(TransportAddr::Ip("127.0.0.1:52889".parse().unwrap()));
        addr.addrs
            .insert(TransportAddr::Ip("192.168.1.20:52889".parse().unwrap()));
        let token = encode_endpoint_addr(&addr).unwrap();
        let rewritten =
            rewrite_loopback_endpoint_token(&token, "192.168.50.10".parse().unwrap()).unwrap();
        let back = decode_endpoint_addr(&rewritten).unwrap();
        let mut ips: Vec<_> = back.ip_addrs().copied().collect();
        ips.sort();
        assert_eq!(
            ips,
            vec![
                "192.168.1.20:52889".parse().unwrap(),
                "192.168.50.10:52889".parse().unwrap(),
            ]
        );
    }

    #[tokio::test]
    async fn lan_bind_advertises_private_ip_when_available() {
        let lan_ips = super::private_lan_ipv4s();
        let ep = bind_iroh_endpoint(vec![b"aqd-test/lan".to_vec()], IrohBind::Lan, None)
            .await
            .expect("lan bind");
        let addr = endpoint_advertise_addr(&ep);
        let ips: Vec<_> = addr.ip_addrs().copied().collect();
        assert!(
            ips.iter().all(|s| !s.ip().is_unspecified()),
            "advertised unspecified addrs: {ips:?}"
        );
        if !lan_ips.is_empty() {
            assert!(
                ips.iter().any(|s| match s.ip() {
                    IpAddr::V4(v4) => lan_ips.contains(&v4),
                    _ => false,
                }),
                "LAN bind should advertise a private IP, got {ips:?}"
            );
        }
        ep.close().await;
    }

    #[tokio::test]
    async fn lan_control_connects_via_advertised_addr() {
        let hub = bind_iroh_endpoint(vec![b"aqd/control/1".to_vec()], IrohBind::Lan, None)
            .await
            .expect("hub bind");
        let token = encode_endpoint_addr(&endpoint_advertise_addr(&hub)).unwrap();
        let acceptor = {
            let hub = hub.clone();
            tokio::spawn(async move {
                let incoming = hub.accept().await.expect("accept");
                incoming.await.expect("handshake")
            })
        };
        let worker = bind_iroh_endpoint(vec![b"aqd/control/1".to_vec()], IrohBind::Lan, None)
            .await
            .expect("worker bind");
        let addr = decode_endpoint_addr(&token).unwrap();
        let conn = tokio::time::timeout(
            Duration::from_secs(5),
            worker.connect(addr, b"aqd/control/1"),
        )
        .await
        .expect("connect timeout")
        .expect("connect");
        let _accepted = tokio::time::timeout(Duration::from_secs(5), acceptor)
            .await
            .expect("accept timeout")
            .expect("join");
        drop(conn);
        worker.close().await;
        hub.close().await;
    }
}
