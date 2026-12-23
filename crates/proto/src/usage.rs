//! Usage numbers every inference response carries: how a job ended, token estimates, and decode speed.
//!
//! The worker (`--local-listen`) and the gateway compute these the same way so a client sees one clock
//! whichever path served it. Storing or auditing them is a hub concern and lives elsewhere.

use serde::{Deserialize, Serialize};

/// How a job ended.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JobOutcome {
    Completed,
    Failed,
    TimedOut,
    /// Client stopped the job (SSE cancel / Stop). Not an inference error.
    Cancelled,
}

/// Rough token estimate from chat messages (chars / 4 heuristic).
pub fn estimate_prompt_tokens<M: MessageLike>(messages: &[M]) -> u32 {
    estimate_tokens_from_chars(messages.iter().map(|m| m.content_len()).sum())
}

/// Rough completion token estimate from generated text (chars / 4 heuristic).
pub fn estimate_completion_tokens(text: &str) -> u32 {
    estimate_tokens_from_chars(text.len())
}

fn estimate_tokens_from_chars(chars: usize) -> u32 {
    if chars == 0 {
        return 0;
    }
    (chars / 4).max(1) as u32
}

/// Decode-phase tokens per second from completion volume and first→last token time.
pub fn compute_decode_tps(completion_tokens: u32, decode_ms: u64) -> Option<f64> {
    if completion_tokens == 0 || decode_ms == 0 {
        return None;
    }
    Some(completion_tokens as f64 / decode_ms as f64 * 1000.0)
}

/// Mean ms per completion token over the first→last token window.
pub fn compute_decode_tpot_ms(completion_tokens: u32, decode_ms: u64) -> Option<f64> {
    if completion_tokens == 0 || decode_ms == 0 {
        return None;
    }
    Some(decode_ms as f64 / completion_tokens as f64)
}

/// Completion budget for a request: the requested `max_tokens` capped to what is left of the context after the
/// prompt (estimated), or all of it when unset. Errors when the prompt alone fills the context or `max_tokens` is 0.
pub fn resolve_max_tokens_from_estimate(
    requested: Option<u32>,
    n_ctx: u32,
    prompt_tokens: u32,
) -> Result<u32, String> {
    if prompt_tokens >= n_ctx {
        return Err(format!(
            "prompt tokens ({prompt_tokens}) exceed context window ({n_ctx})"
        ));
    }
    let budget = n_ctx - prompt_tokens;
    match requested {
        Some(0) => Err("max_tokens must be greater than zero".into()),
        Some(n) => Ok(n.min(budget)),
        None => Ok(budget),
    }
}

pub trait MessageLike {
    fn content_len(&self) -> usize;
}

impl MessageLike for crate::ChatMessage {
    fn content_len(&self) -> usize {
        crate::ChatMessage::content_len(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn estimate_completion_tokens_from_text() {
        assert_eq!(estimate_completion_tokens(""), 0);
        assert_eq!(estimate_completion_tokens("abcd"), 1);
        assert_eq!(estimate_completion_tokens("hello world"), 2);
    }

    #[test]
    fn decode_tps_uses_first_to_last_token_window() {
        assert_eq!(compute_decode_tps(0, 800), None);
        assert_eq!(compute_decode_tps(100, 0), None);
        assert_eq!(compute_decode_tpot_ms(80, 800), Some(10.0));
        let tps = compute_decode_tps(80, 800).unwrap();
        assert!((tps - 100.0).abs() < f64::EPSILON);
    }

    #[test]
    fn max_tokens_uses_context_budget_and_caps_requests() {
        assert_eq!(
            resolve_max_tokens_from_estimate(None, 8192, 100).unwrap(),
            8092
        );
        assert_eq!(
            resolve_max_tokens_from_estimate(Some(64), 8192, 100).unwrap(),
            64
        );
        assert_eq!(
            resolve_max_tokens_from_estimate(Some(9000), 8192, 100).unwrap(),
            8092
        );
        assert!(resolve_max_tokens_from_estimate(None, 4096, 4096).is_err());
        assert!(resolve_max_tokens_from_estimate(Some(0), 4096, 10).is_err());
    }

    #[test]
    fn job_outcome_cancelled_roundtrips_snake_case() {
        let json = serde_json::to_string(&JobOutcome::Cancelled).unwrap();
        assert_eq!(json, "\"cancelled\"");
        let parsed: JobOutcome = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, JobOutcome::Cancelled);
    }
}
