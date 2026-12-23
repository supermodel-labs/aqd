//! Activation frame transport between pipeline stages (Iroh + legacy TCP).

mod iroh_transport;

use std::net::SocketAddr;

use anyhow::{Context, Result};
use aqd_proto::{ActivationFrame, WireDtype};
use tokio::io::AsyncWriteExt;
use tokio::net::TcpStream;
use tracing::debug;
use uuid::Uuid;

pub use iroh_transport::{
    bind_iroh_endpoint, decode_endpoint_addr, encode_endpoint_addr, endpoint_advertise_addr,
    rewrite_loopback_endpoint_token, ActivationEndpoint, ActivationSession, DecodeSession,
    IrohBind, ACTIVATION_ALPN, ENDPOINT_CLOSED,
};

pub(crate) const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const FRAME_CODEC_JSON: u8 = 1;
const FRAME_CODEC_BINARY: u8 = 2;

pub(crate) fn encode_frame(frame: &ActivationFrame) -> Result<Vec<u8>> {
    let payload = encode_binary_frame(frame)?;
    if payload.len() > MAX_FRAME_BYTES {
        anyhow::bail!("activation frame too large");
    }
    let len = u32::try_from(payload.len()).context("frame length")?;
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn encode_binary_frame(frame: &ActivationFrame) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    out.push(FRAME_CODEC_BINARY);
    out.extend_from_slice(frame.job_id.as_bytes());
    out.extend_from_slice(&frame.from_stage.to_be_bytes());
    out.extend_from_slice(&frame.to_stage.to_be_bytes());
    out.extend_from_slice(&frame.seq_pos.to_be_bytes());
    out.push(match frame.dtype {
        WireDtype::F16 => 0,
        WireDtype::F32 => 1,
    });
    out.push(u8::from(frame.done));
    let auth_bytes = frame.wire_auth.as_bytes();
    out.extend_from_slice(&(auth_bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(auth_bytes);
    out.extend_from_slice(&(frame.payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&frame.payload);
    encode_optional_string(&mut out, frame.reply_addr.as_deref());
    encode_optional_string(&mut out, frame.sender_listen_addr.as_deref());
    Ok(out)
}

fn encode_optional_string(out: &mut Vec<u8>, value: Option<&str>) {
    match value {
        Some(s) => {
            let bytes = s.as_bytes();
            out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(bytes);
        }
        None => out.extend_from_slice(&0u32.to_be_bytes()),
    }
}

fn decode_optional_string(bytes: &[u8], cursor: &mut usize) -> Result<Option<String>> {
    if *cursor >= bytes.len() {
        return Ok(None);
    }
    if *cursor + 4 > bytes.len() {
        anyhow::bail!("truncated optional string length");
    }
    let len = u32::from_be_bytes(bytes[*cursor..*cursor + 4].try_into()?) as usize;
    *cursor += 4;
    if len == 0 {
        return Ok(None);
    }
    if *cursor + len > bytes.len() {
        anyhow::bail!("truncated optional string body");
    }
    let value = String::from_utf8(bytes[*cursor..*cursor + len].to_vec())
        .context("optional string utf8")?;
    *cursor += len;
    Ok(Some(value))
}

pub(crate) fn decode_frame(bytes: &[u8]) -> Result<ActivationFrame> {
    if bytes.is_empty() {
        anyhow::bail!("activation frame empty");
    }
    if bytes[0] == FRAME_CODEC_BINARY {
        return decode_binary_frame(&bytes[1..]);
    }
    if bytes[0] == FRAME_CODEC_JSON {
        let frame: ActivationFrame =
            serde_json::from_slice(&bytes[1..]).context("decode json activation frame")?;
        return Ok(frame);
    }
    // Legacy: entire body is JSON without codec tag.
    let frame: ActivationFrame =
        serde_json::from_slice(bytes).context("decode legacy activation frame")?;
    Ok(frame)
}

fn decode_binary_frame(bytes: &[u8]) -> Result<ActivationFrame> {
    let mut cursor = 0usize;
    let need = |bytes: &[u8], cursor: &mut usize, n: usize| -> Result<()> {
        if cursor.saturating_add(n) > bytes.len() {
            anyhow::bail!("truncated binary activation frame");
        }
        Ok(())
    };

    need(bytes, &mut cursor, 16)?;
    let job_id = Uuid::from_bytes(bytes[cursor..cursor + 16].try_into()?);
    cursor += 16;
    need(bytes, &mut cursor, 4)?;
    let from_stage = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into()?);
    cursor += 4;
    need(bytes, &mut cursor, 4)?;
    let to_stage = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into()?);
    cursor += 4;
    need(bytes, &mut cursor, 4)?;
    let seq_pos = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into()?);
    cursor += 4;
    need(bytes, &mut cursor, 1)?;
    let dtype = match bytes[cursor] {
        0 => WireDtype::F16,
        _ => WireDtype::F32,
    };
    cursor += 1;
    need(bytes, &mut cursor, 1)?;
    let done = bytes[cursor] != 0;
    cursor += 1;
    need(bytes, &mut cursor, 4)?;
    let auth_len = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into()?) as usize;
    cursor += 4;
    need(bytes, &mut cursor, auth_len)?;
    let wire_auth =
        String::from_utf8(bytes[cursor..cursor + auth_len].to_vec()).context("wire_auth utf8")?;
    cursor += auth_len;
    need(bytes, &mut cursor, 4)?;
    let payload_len = u32::from_be_bytes(bytes[cursor..cursor + 4].try_into()?) as usize;
    cursor += 4;
    need(bytes, &mut cursor, payload_len)?;
    let payload = bytes[cursor..cursor + payload_len].to_vec();
    cursor += payload_len;

    let reply_addr = decode_optional_string(bytes, &mut cursor)?;
    let sender_listen_addr = decode_optional_string(bytes, &mut cursor)?;

    Ok(ActivationFrame {
        job_id,
        from_stage,
        to_stage,
        seq_pos,
        dtype,
        payload,
        done,
        wire_auth,
        reply_addr,
        sender_listen_addr,
    })
}

pub(crate) async fn write_frame<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    frame: &ActivationFrame,
) -> Result<()> {
    let bytes = encode_frame(frame)?;
    writer.write_all(&bytes).await?;
    writer.flush().await?;
    debug!(len = bytes.len(), job_id = %frame.job_id, "sent activation frame");
    Ok(())
}

fn parse_addr(s: &str) -> Result<SocketAddr> {
    let stripped = s.strip_prefix("tcp:").unwrap_or(s);
    stripped
        .parse()
        .with_context(|| format!("parse listen addr {s}"))
}

fn is_iroh_token(addr: &str) -> bool {
    addr.starts_with("iroh:")
}

pub async fn send_activation(
    endpoint: &ActivationEndpoint,
    downstream: &str,
    frame: &ActivationFrame,
) -> Result<()> {
    if is_iroh_token(downstream) {
        endpoint.send_activation(downstream, frame).await
    } else {
        let mut stream = TcpStream::connect(parse_addr(downstream)?).await?;
        send_frame(&mut stream, frame).await
    }
}

pub async fn send_frame(stream: &mut TcpStream, frame: &ActivationFrame) -> Result<()> {
    write_frame(stream, frame).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn binary_frame_roundtrip() {
        let frame = ActivationFrame {
            job_id: Uuid::new_v4(),
            from_stage: 0,
            to_stage: 1,
            seq_pos: 0,
            dtype: WireDtype::F32,
            payload: vec![1, 2, 3, 4],
            done: true,
            wire_auth: "test-auth".into(),
            reply_addr: Some("iroh:reply".into()),
            sender_listen_addr: Some("iroh:sender".into()),
        };
        let bytes = encode_frame(&frame).unwrap();
        let back = decode_frame(&bytes[4..]).unwrap();
        assert_eq!(back, frame);
    }

    #[test]
    fn binary_frame_legacy_without_optional_strings() {
        let frame = ActivationFrame {
            job_id: Uuid::new_v4(),
            from_stage: 0,
            to_stage: 1,
            seq_pos: 0,
            dtype: WireDtype::F32,
            payload: vec![1, 2, 3, 4],
            done: true,
            wire_auth: "test-auth".into(),
            reply_addr: None,
            sender_listen_addr: None,
        };
        let mut legacy = Vec::new();
        legacy.push(FRAME_CODEC_BINARY);
        legacy.extend_from_slice(frame.job_id.as_bytes());
        legacy.extend_from_slice(&frame.from_stage.to_be_bytes());
        legacy.extend_from_slice(&frame.to_stage.to_be_bytes());
        legacy.extend_from_slice(&frame.seq_pos.to_be_bytes());
        legacy.push(1);
        legacy.push(u8::from(frame.done));
        legacy.extend_from_slice(&(frame.wire_auth.len() as u32).to_be_bytes());
        legacy.extend_from_slice(frame.wire_auth.as_bytes());
        legacy.extend_from_slice(&(frame.payload.len() as u32).to_be_bytes());
        legacy.extend_from_slice(&frame.payload);

        let back = decode_binary_frame(&legacy[1..]).unwrap();
        assert_eq!(back.reply_addr, None);
        assert_eq!(back.sender_listen_addr, None);
        assert_eq!(back, frame);
    }
}
