//! Context window helpers shared by gateway estimates and worker decode.

/// Clamp completion budget so `prompt_len + result ≤ n_ctx`.
pub fn clamp_max_tokens(n_ctx: u32, prompt_len: usize, max_tokens: u32) -> u32 {
    let n_ctx = n_ctx.max(512);
    let prompt = (prompt_len as u64).min(u64::from(n_ctx)) as u32;
    let remaining = n_ctx.saturating_sub(prompt);
    if remaining == 0 {
        return 1;
    }
    max_tokens.max(1).min(remaining)
}

/// Lives in the protocol crate so the coordinator can use it without linking llama.cpp.
pub use aqd_proto::usage::resolve_max_tokens_from_estimate;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_respects_remaining_context() {
        assert_eq!(clamp_max_tokens(8192, 8000, 500), 192);
        assert_eq!(clamp_max_tokens(8192, 8192, 100), 1);
    }
}
