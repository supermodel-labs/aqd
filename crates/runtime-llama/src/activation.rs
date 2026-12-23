//! Checks on activation frames received at a stage boundary.

use anyhow::{bail, Result};
use aqd_proto::ActivationFrame;

pub fn validate_frame(frame: &ActivationFrame, hidden_dim: u32) -> Result<()> {
    if frame.payload.is_empty() {
        bail!("empty activation payload");
    }
    if frame.payload.starts_with(crate::handoff::HANDOFF_MAGIC) {
        let handoff = crate::handoff::PrefillHandoff::decode(&frame.payload)?;
        if hidden_dim > 0 && handoff.hidden_dim != hidden_dim {
            // qwen4exp physical handoff is hc×n_embd; catalog wire.hidden_dim stays n_embd.
            if handoff.hidden_dim % hidden_dim != 0 {
                bail!(
                    "hidden dim mismatch: expected {hidden_dim} (or a multiple), got {}",
                    handoff.hidden_dim
                );
            }
        }
        return Ok(());
    }
    bail!("activation payload is not a stage handoff");
}
