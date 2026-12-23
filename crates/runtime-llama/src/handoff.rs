//! Versioned stage boundary handoff (`AQD1` v2): chunked prefill, f16 wire, decode steps.

use anyhow::{bail, Context, Result};

pub const HANDOFF_MAGIC: &[u8; 4] = b"AQD1";
pub const HANDOFF_VERSION: u32 = 2;

pub const FLAG_HAS_KV: u32 = 1 << 0;
pub const FLAG_PREFILL_CHUNK: u32 = 1 << 1;
pub const FLAG_PREFILL_FINAL: u32 = 1 << 2;
pub const FLAG_DECODE_BOUNDARY: u32 = 1 << 3;
pub const FLAG_UPSTREAM_DECODE_REQUEST: u32 = 1 << 4;
/// Upstream opens a persistent outbound Iroh session for cooperative decode (WAN NAT).
pub const FLAG_DECODE_CHANNEL: u32 = 1 << 5;
/// Upstream is still prefilling; resets downstream activation idle timeout (no hidden state).
pub const FLAG_PREFILL_KEEPALIVE: u32 = 1 << 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffWireDtype {
    F32,
    F16,
    /// Raw bfloat16 (tag 2): MLX stage activations in their own dtype, so the hop is exact.
    BF16,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PrefillHandoff {
    /// Total prompt length after all chunks are applied.
    pub seq_len: u32,
    pub hidden_dim: u32,
    /// Row-major activations for this frame: `[chunk_len][hidden_dim]` or `[1][hidden_dim]` decode.
    pub hiddens: Vec<f32>,
    pub kv_state: Vec<u8>,
    pub prompt_tokens: Vec<u32>,
    pub flags: u32,
    /// First prompt index covered by this chunk (prefill only).
    pub chunk_start: u32,
    pub chunk_len: u32,
    pub wire_dtype: HandoffWireDtype,
}

impl PrefillHandoff {
    pub fn is_prefill_chunk(&self) -> bool {
        self.flags & FLAG_PREFILL_CHUNK != 0
    }

    pub fn is_prefill_final(&self) -> bool {
        self.flags & FLAG_PREFILL_FINAL != 0
    }

    pub fn is_decode_request(&self) -> bool {
        self.flags & FLAG_UPSTREAM_DECODE_REQUEST != 0
    }

    pub fn is_decode_channel(&self) -> bool {
        self.flags & FLAG_DECODE_CHANNEL != 0
    }

    pub fn is_prefill_keepalive(&self) -> bool {
        self.flags & FLAG_PREFILL_KEEPALIVE != 0
    }

    /// Empty pulse so downstream does not idle-timeout while upstream is still prefilling.
    pub fn prefill_keepalive(tokens_prefilled: u32, prompt_tokens_total: u32) -> Self {
        Self {
            seq_len: prompt_tokens_total,
            hidden_dim: 0,
            hiddens: Vec::new(),
            kv_state: Vec::new(),
            prompt_tokens: Vec::new(),
            flags: FLAG_PREFILL_KEEPALIVE,
            chunk_start: tokens_prefilled,
            chunk_len: 0,
            wire_dtype: HandoffWireDtype::F32,
        }
    }

    /// Marker when upstream has a full prefix KV cache hit and streams no activation chunks.
    /// Downstream must hold a matching per-stage cache and treat this as prefill-complete.
    pub fn prefill_cache_hit(seq_len: u32) -> Self {
        Self {
            seq_len,
            hidden_dim: 0,
            hiddens: Vec::new(),
            kv_state: Vec::new(),
            prompt_tokens: Vec::new(),
            flags: FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL,
            chunk_start: seq_len,
            chunk_len: 0,
            wire_dtype: HandoffWireDtype::F32,
        }
    }

    /// If upstream produced no activation chunks (full KV cache hit), append a done marker
    /// so downstream does not hang waiting for prefill. Returns true when a marker was added.
    pub fn ensure_completion_marker(handoffs: &mut Vec<Self>, prompt_seq_len: u32) -> bool {
        if !handoffs.is_empty() {
            return false;
        }
        handoffs.push(Self::prefill_cache_hit(prompt_seq_len));
        true
    }

    /// Returns `true` when the handoff was fully handled as a skip (no embedding inject).
    ///
    /// Handles the empty `PREFILL_FINAL` marker from a full upstream cache hit, and also
    /// skips real chunks that fall entirely inside the downstream cached prefix.
    pub fn try_skip(&self, skip_through: usize, seq_len: &mut usize) -> Result<bool> {
        if self.is_prefill_keepalive() || self.is_decode_channel() {
            return Ok(true);
        }
        if self.chunk_len == 0 {
            anyhow::ensure!(
                self.is_prefill_final(),
                "empty prefill chunk without PREFILL_FINAL"
            );
            anyhow::ensure!(
                skip_through >= self.seq_len as usize,
                "upstream skipped prefill (cache hit, seq_len={}) but downstream cache only covers {skip_through}",
                self.seq_len
            );
            *seq_len = self.seq_len as usize;
            return Ok(true);
        }
        if skip_through > 0 && self.chunk_start as usize + self.chunk_len as usize <= skip_through {
            if self.is_prefill_final() {
                *seq_len = self.seq_len as usize;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// First row to inject given a cached prefix. Equal to `chunk_len` when the
    /// whole chunk is already covered (`try_skip` should have handled that).
    pub fn first_inject_row(&self, skip_through: usize) -> usize {
        let start = self.chunk_start as usize;
        let len = self.chunk_len as usize;
        skip_through.saturating_sub(start).min(len)
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(HANDOFF_MAGIC);
        out.extend_from_slice(&HANDOFF_VERSION.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&self.seq_len.to_le_bytes());
        out.extend_from_slice(&self.hidden_dim.to_le_bytes());
        out.extend_from_slice(&self.chunk_start.to_le_bytes());
        out.extend_from_slice(&self.chunk_len.to_le_bytes());
        let dtype_tag = match self.wire_dtype {
            HandoffWireDtype::F32 => 0u32,
            HandoffWireDtype::F16 => 1u32,
            HandoffWireDtype::BF16 => 2u32,
        };
        out.extend_from_slice(&dtype_tag.to_le_bytes());
        encode_hiddens(&mut out, &self.hiddens, self.wire_dtype);
        out.extend_from_slice(&(self.kv_state.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.kv_state);
        out.extend_from_slice(&(self.prompt_tokens.len() as u32).to_le_bytes());
        for t in &self.prompt_tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out
    }

    pub fn decode(payload: &[u8]) -> Result<Self> {
        if payload.len() >= HANDOFF_MAGIC.len() && &payload[..4] == HANDOFF_MAGIC {
            let version = u32::from_le_bytes(payload[4..8].try_into().unwrap());
            if version == HANDOFF_VERSION {
                return decode_v2(&payload[8..]);
            }
            bail!("unsupported handoff version {version}");
        }
        bail!("activation payload is not a stage handoff");
    }
}

fn encode_hiddens(out: &mut Vec<u8>, values: &[f32], dtype: HandoffWireDtype) {
    out.extend_from_slice(&(values.len() as u32).to_le_bytes());
    match dtype {
        HandoffWireDtype::F32 => {
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        HandoffWireDtype::F16 => {
            for v in values {
                out.extend_from_slice(&f32_to_f16_le(*v).to_le_bytes());
            }
        }
        HandoffWireDtype::BF16 => {
            // values decoded from bf16 are exactly representable, so this round trip is lossless
            for v in values {
                out.extend_from_slice(&half::bf16::from_f32(*v).to_bits().to_le_bytes());
            }
        }
    }
}

fn decode_hiddens(bytes: &mut &[u8], dtype: HandoffWireDtype) -> Result<Vec<f32>> {
    let count = read_u32(bytes)? as usize;
    let mut out = Vec::with_capacity(count);
    match dtype {
        HandoffWireDtype::F32 => {
            for _ in 0..count {
                out.push(read_f32(bytes)?);
            }
        }
        HandoffWireDtype::F16 => {
            for _ in 0..count {
                let bits = read_u16(bytes)?;
                out.push(f16_to_f32(bits));
            }
        }
        HandoffWireDtype::BF16 => {
            for _ in 0..count {
                let bits = read_u16(bytes)?;
                out.push(half::bf16::from_bits(bits).to_f32());
            }
        }
    }
    Ok(out)
}

fn decode_v2(mut bytes: &[u8]) -> Result<PrefillHandoff> {
    let flags = read_u32(&mut bytes)?;
    let seq_len = read_u32(&mut bytes)?;
    let hidden_dim = read_u32(&mut bytes)?;
    let chunk_start = read_u32(&mut bytes)?;
    let chunk_len = read_u32(&mut bytes)?;
    let dtype_tag = read_u32(&mut bytes)?;
    let wire_dtype = match dtype_tag {
        0 => HandoffWireDtype::F32,
        1 => HandoffWireDtype::F16,
        2 => HandoffWireDtype::BF16,
        other => bail!("unsupported handoff wire dtype {other}"),
    };
    let hiddens = decode_hiddens(&mut bytes, wire_dtype)?;
    let kv_len = read_u32(&mut bytes)? as usize;
    let kv_state = read_bytes(&mut bytes, kv_len)?;
    let prompt_tokens = if bytes.is_empty() {
        Vec::new()
    } else {
        let n_tok = read_u32(&mut bytes)? as usize;
        let mut prompt_tokens = Vec::with_capacity(n_tok);
        for _ in 0..n_tok {
            prompt_tokens.push(read_u32(&mut bytes)?);
        }
        if !bytes.is_empty() {
            bail!("trailing handoff bytes");
        }
        prompt_tokens
    };
    if flags & FLAG_HAS_KV != 0 && kv_state.is_empty() {
        bail!("handoff missing kv payload");
    }
    Ok(PrefillHandoff {
        seq_len,
        hidden_dim,
        hiddens,
        kv_state,
        prompt_tokens,
        flags,
        chunk_start,
        chunk_len,
        wire_dtype,
    })
}

fn read_u16(bytes: &mut &[u8]) -> Result<u16> {
    let chunk: [u8; 2] = bytes
        .get(..2)
        .context("truncated handoff")?
        .try_into()
        .unwrap();
    *bytes = &bytes[2..];
    Ok(u16::from_le_bytes(chunk))
}

fn read_u32(bytes: &mut &[u8]) -> Result<u32> {
    let chunk: [u8; 4] = bytes
        .get(..4)
        .context("truncated handoff")?
        .try_into()
        .unwrap();
    *bytes = &bytes[4..];
    Ok(u32::from_le_bytes(chunk))
}

fn read_f32(bytes: &mut &[u8]) -> Result<f32> {
    let chunk: [u8; 4] = bytes
        .get(..4)
        .context("truncated handoff")?
        .try_into()
        .unwrap();
    *bytes = &bytes[4..];
    Ok(f32::from_le_bytes(chunk))
}

fn read_bytes(bytes: &mut &[u8], len: usize) -> Result<Vec<u8>> {
    let chunk = bytes.get(..len).context("truncated handoff")?;
    *bytes = &bytes[len..];
    Ok(chunk.to_vec())
}

/// IEEE754 f32 → binary16 (round to nearest even).
pub fn f32_to_f16_le(value: f32) -> u16 {
    half::f16::from_f32(value).to_bits()
}

pub fn f16_to_f32(bits: u16) -> f32 {
    half::f16::from_bits(bits).to_f32()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_v2_prefill_chunk() {
        let h = PrefillHandoff {
            seq_len: 128,
            hidden_dim: 4,
            hiddens: (0..32).map(|i| i as f32 * 0.1).collect(),
            kv_state: Vec::new(),
            prompt_tokens: (0..8).collect(),
            flags: FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL,
            chunk_start: 0,
            chunk_len: 8,
            wire_dtype: HandoffWireDtype::F16,
        };
        let back = PrefillHandoff::decode(&h.encode()).unwrap();
        assert_eq!(back.seq_len, h.seq_len);
        assert_eq!(back.hidden_dim, h.hidden_dim);
        assert_eq!(back.prompt_tokens, h.prompt_tokens);
        assert_eq!(back.flags, h.flags);
        assert_eq!(back.chunk_start, h.chunk_start);
        assert_eq!(back.chunk_len, h.chunk_len);
        assert_eq!(back.wire_dtype, h.wire_dtype);
        assert_eq!(back.hiddens.len(), h.hiddens.len());
        for (a, b) in back.hiddens.iter().zip(&h.hiddens) {
            assert!((a - b).abs() < 0.01, "f16 drift: {a} vs {b}");
        }
    }

    #[test]
    fn roundtrip_v2_bf16_is_bit_exact() {
        // bf16 bit patterns, including large outliers f16 cannot hold, survive decode -> encode unchanged
        let bits: Vec<u16> = vec![0x0000, 0x3f80, 0xbf80, 0x4780, 0x7f7f, 0xff7f, 0x0001, 0x3e9a];
        let mut payload = Vec::new();
        payload.extend_from_slice(HANDOFF_MAGIC);
        payload.extend_from_slice(&HANDOFF_VERSION.to_le_bytes());
        for v in [FLAG_DECODE_BOUNDARY, 1, 4, 0, 2, 2u32] {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        payload.extend_from_slice(&(bits.len() as u32).to_le_bytes());
        for b in &bits {
            payload.extend_from_slice(&b.to_le_bytes());
        }
        payload.extend_from_slice(&0u32.to_le_bytes());
        payload.extend_from_slice(&0u32.to_le_bytes());
        let h = PrefillHandoff::decode(&payload).unwrap();
        assert_eq!(h.wire_dtype, HandoffWireDtype::BF16);
        assert_eq!(h.hiddens[3], 65536.0);
        assert_eq!(h.encode(), payload);
    }

    #[test]
    fn full_cache_hit_marker_roundtrip_and_skip() {
        let marker = PrefillHandoff::prefill_cache_hit(64);
        assert!(marker.is_prefill_final());
        assert_eq!(marker.chunk_len, 0);
        assert_eq!(marker.chunk_start, 64);

        let back = PrefillHandoff::decode(&marker.encode()).unwrap();
        assert_eq!(back.seq_len, 64);
        assert_eq!(back.chunk_len, 0);
        assert!(back.is_prefill_final());

        let mut seq_len = 0usize;
        assert!(back.try_skip(64, &mut seq_len).unwrap());
        assert_eq!(seq_len, 64);

        let err = back.try_skip(0, &mut 0usize).unwrap_err();
        assert!(
            err.to_string().contains("downstream cache only covers"),
            "unexpected err: {err}"
        );
    }

    #[test]
    fn prefill_keepalive_roundtrip() {
        let pulse = PrefillHandoff::prefill_keepalive(128, 4096);
        assert!(pulse.is_prefill_keepalive());
        assert!(!pulse.is_prefill_chunk());
        assert!(!pulse.is_prefill_final());
        let back = PrefillHandoff::decode(&pulse.encode()).unwrap();
        assert!(back.is_prefill_keepalive());
        assert_eq!(back.chunk_start, 128);
        assert_eq!(back.seq_len, 4096);
        assert_eq!(back.chunk_len, 0);
        assert!(back.hiddens.is_empty());
    }

    #[test]
    fn ensure_completion_marker_only_when_empty() {
        let mut handoffs = Vec::new();
        assert!(PrefillHandoff::ensure_completion_marker(&mut handoffs, 12));
        assert_eq!(handoffs.len(), 1);
        assert!(handoffs[0].is_prefill_final());
        assert_eq!(handoffs[0].seq_len, 12);

        assert!(!PrefillHandoff::ensure_completion_marker(&mut handoffs, 12));
        assert_eq!(handoffs.len(), 1);
    }

    #[test]
    fn skip_cached_final_chunk_updates_seq_len() {
        let handoff = PrefillHandoff {
            seq_len: 40,
            hidden_dim: 2,
            hiddens: vec![0.0, 0.0],
            kv_state: Vec::new(),
            prompt_tokens: vec![7],
            flags: FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL,
            chunk_start: 39,
            chunk_len: 1,
            wire_dtype: HandoffWireDtype::F32,
        };
        let mut seq_len = 0usize;
        assert!(handoff.try_skip(40, &mut seq_len).unwrap());
        assert_eq!(seq_len, 40);
    }

    #[test]
    fn keepalive_and_decode_channel_are_skipped() {
        let mut seq_len = 7usize;
        assert!(PrefillHandoff::prefill_keepalive(3, 12)
            .try_skip(0, &mut seq_len)
            .unwrap());
        assert_eq!(seq_len, 7);

        let channel = PrefillHandoff {
            seq_len: 0,
            hidden_dim: 0,
            hiddens: Vec::new(),
            kv_state: Vec::new(),
            prompt_tokens: Vec::new(),
            flags: FLAG_DECODE_CHANNEL,
            chunk_start: 0,
            chunk_len: 0,
            wire_dtype: HandoffWireDtype::F32,
        };
        assert!(channel.try_skip(0, &mut seq_len).unwrap());
        assert_eq!(seq_len, 7);
    }

    #[test]
    fn first_inject_row_skips_cached_prefix() {
        let handoff = PrefillHandoff {
            seq_len: 20,
            hidden_dim: 2,
            hiddens: vec![0.0; 16],
            kv_state: Vec::new(),
            prompt_tokens: Vec::new(),
            flags: FLAG_PREFILL_CHUNK,
            chunk_start: 8,
            chunk_len: 8,
            wire_dtype: HandoffWireDtype::F32,
        };
        assert_eq!(handoff.first_inject_row(0), 0);
        assert_eq!(handoff.first_inject_row(8), 0);
        assert_eq!(handoff.first_inject_row(12), 4);
        assert_eq!(handoff.first_inject_row(16), 8);
        assert_eq!(handoff.first_inject_row(32), 8);
        let mut seq_len = 0usize;
        assert!(!handoff.try_skip(12, &mut seq_len).unwrap());
        assert!(handoff.try_skip(16, &mut seq_len).unwrap());
    }

    #[test]
    fn roundtrip_v2_decode_request() {
        let h = PrefillHandoff {
            seq_len: 35,
            hidden_dim: 0,
            hiddens: Vec::new(),
            kv_state: Vec::new(),
            prompt_tokens: vec![81581],
            flags: FLAG_UPSTREAM_DECODE_REQUEST,
            chunk_start: 34,
            chunk_len: 0,
            wire_dtype: HandoffWireDtype::F32,
        };
        let back = PrefillHandoff::decode(&h.encode()).unwrap();
        assert_eq!(back.prompt_tokens, h.prompt_tokens);
        assert_eq!(back.hidden_dim, h.hidden_dim);
        assert_eq!(back.chunk_start, h.chunk_start);
        assert_eq!(back.flags, h.flags);
    }

    #[test]
    fn roundtrip_v2_decode_boundary() {
        let h = PrefillHandoff {
            seq_len: 10,
            hidden_dim: 3,
            hiddens: vec![1.0, 2.0, 3.0],
            kv_state: Vec::new(),
            prompt_tokens: vec![42],
            flags: FLAG_DECODE_BOUNDARY,
            chunk_start: 10,
            chunk_len: 1,
            wire_dtype: HandoffWireDtype::F16,
        };
        let back = PrefillHandoff::decode(&h.encode()).unwrap();
        assert_eq!(h, back);
    }
}
