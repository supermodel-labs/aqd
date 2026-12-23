use anyhow::{Context, Result};
use aqd_proto::ControlMessage;

pub const MAX_CONTROL_BYTES: usize = 16 * 1024 * 1024;

pub fn encode_message(msg: &ControlMessage) -> Result<Vec<u8>> {
    let payload = serde_json::to_vec(msg).context("encode control message")?;
    if payload.len() > MAX_CONTROL_BYTES {
        anyhow::bail!("control message too large");
    }
    let len = u32::try_from(payload.len()).context("control length")?;
    let mut out = Vec::with_capacity(4 + payload.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

pub fn decode_message(bytes: &[u8]) -> Result<ControlMessage> {
    if bytes.len() < 4 {
        anyhow::bail!("control frame too short");
    }
    let len = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
    if len > MAX_CONTROL_BYTES {
        anyhow::bail!("control frame too large");
    }
    if bytes.len() < 4 + len {
        anyhow::bail!("control frame truncated");
    }
    decode_payload(&bytes[4..4 + len])
}

pub fn decode_payload(payload: &[u8]) -> Result<ControlMessage> {
    serde_json::from_slice(payload).context("decode control message")
}

#[cfg(test)]
mod tests {
    use super::*;
    use aqd_proto::{ControlHello, JobFailed, PrefillProgress};
    use uuid::Uuid;

    #[test]
    fn roundtrip_job_failed() {
        let job_id = Uuid::new_v4();
        let worker_id = Uuid::new_v4();
        let msg = ControlMessage::JobFailed {
            failed: JobFailed {
                job_id,
                stage_index: 0,
                worker_id,
                error: "decode failed".into(),
                decode_tokens: 12,
            },
        };
        let bytes = encode_message(&msg).unwrap();
        let back = decode_message(&bytes).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn roundtrip_prefill_progress() {
        let job_id = Uuid::new_v4();
        let msg = ControlMessage::PrefillProgress {
            progress: PrefillProgress {
                job_id,
                stage_index: 0,
                tokens_prefilled: 512,
                prompt_tokens_total: Some(4096),
            },
        };
        let bytes = encode_message(&msg).unwrap();
        let back = decode_message(&bytes).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn roundtrip() {
        let msg = ControlMessage::Hello {
            hello: ControlHello {
                worker_id: Uuid::new_v4(),
                network_id: Uuid::new_v4(),
                worker_public_key: "abc".into(),
                iroh_endpoint_id: "iroh".into(),
            },
        };
        let bytes = encode_message(&msg).unwrap();
        let back = decode_message(&bytes).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn roundtrip_reenroll_required() {
        let msg = ControlMessage::ReenrollRequired {
            reenroll: aqd_proto::ReenrollRequired {
                reason: "heartbeat from unregistered worker".into(),
            },
        };
        let bytes = encode_message(&msg).unwrap();
        let back = decode_message(&bytes).unwrap();
        assert_eq!(back, msg);
    }

    #[test]
    fn roundtrip_cancel_job() {
        let job_id = Uuid::new_v4();
        let msg = ControlMessage::CancelJob { job_id };
        let bytes = encode_message(&msg).unwrap();
        let back = decode_message(&bytes).unwrap();
        assert_eq!(back, msg);
    }
}
