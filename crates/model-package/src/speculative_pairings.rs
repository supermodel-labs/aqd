//! Curated target → draft pairings for `aqd models download`.

use serde::Deserialize;


#[derive(Debug, Clone, Deserialize)]
struct PairingsFile {
    pairings: Vec<SpeculativePairing>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpeculativePairing {
    /// Substring match against the target `model_id` / GGUF stem (case-sensitive).
    pub target_id_contains: String,
    pub draft_repo: String,
    #[serde(default)]
    pub draft_files_by_tag: std::collections::HashMap<String, String>,
    #[serde(default)]
    pub n_draft: Option<u32>,
    #[serde(default)]
    pub draft_n_ctx: Option<u32>,
    #[serde(default)]
    pub notes: Option<String>,
}

impl SpeculativePairing {
    pub fn draft_hf_file(&self, tag: Option<&str>) -> Option<&str> {
        tag.and_then(|t| self.draft_files_by_tag.get(t).map(String::as_str))
            .or_else(|| self.draft_files_by_tag.values().next().map(String::as_str))
    }

}

const EMBEDDED_PAIRINGS: &str = include_str!("../speculative-pairings.json");

/// Load built-in speculative pairings catalog.
pub fn load_builtin_pairings() -> Vec<SpeculativePairing> {
    serde_json::from_str::<PairingsFile>(EMBEDDED_PAIRINGS)
        .map(|f| f.pairings)
        .unwrap_or_default()
}

/// Find a pairing for a downloaded target by `model_id` and optional quant tag.
pub fn lookup_pairing(model_id: &str, tag: Option<&str>) -> Option<SpeculativePairing> {
    load_builtin_pairings()
        .into_iter()
        .find(|p| model_id.contains(&p.target_id_contains))
        .filter(|p| p.draft_hf_file(tag).is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_8b_has_pairing() {
        let p = lookup_pairing("qwen/qwen3-8b", Some("Q4_K_M")).expect("pairing");
        assert!(p.draft_repo.contains("unsloth/Qwen3-0.6B"));
    }

    #[test]
    fn qwen3_5_27b_has_pairing() {
        let p = lookup_pairing("qwen/qwen3.5-27b", Some("Q4_K_M")).expect("pairing");
        assert!(p.draft_repo.contains("Qwen3.5-0.8B"));
        assert_eq!(p.n_draft, Some(4));
        assert_eq!(p.draft_n_ctx, Some(2048));
    }
}
