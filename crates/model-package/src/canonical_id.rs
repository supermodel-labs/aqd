//! Canonical OpenAI-style model ids: `{owner}/{name}` lowercase from Hugging Face base model repo.

use std::collections::HashSet;

const BASE_MODEL_REPO_URL_KEY: &str = "general.base_model.0.repo_url";

/// Max Hub `base_model` parent hops when resolving through packaging derivatives.
///
/// Typical chain: download mirror → quantized GGUF → release model. Depth is a safety cap;
/// crawling stops earlier when the current repo is no longer a packaging derivative
/// (so instruct/chat releases are not followed into pretrained `-Base` parents).
pub const HF_BASE_MODEL_CRAWL_MAX_DEPTH: usize = 2;

/// First non-empty Hugging Face Hub `base_model` id from card / `expand=baseModels`.
///
/// Prefer this over GGUF `general.base_model.0.repo_url`, which packagers often omit.
pub fn first_hf_base_model_repo<'a>(
    base_model_ids: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    base_model_ids
        .into_iter()
        .map(str::trim)
        .find(|id| !id.is_empty() && id.contains('/'))
}

/// Lowercase `owner/name` Hub id for equality / cycle checks (keeps `-GGUF` suffix).
pub fn normalize_hf_repo_id(repo: &str) -> Option<String> {
    let path = hf_repo_path(repo)?;
    let mut segments = path.split('/').filter(|segment| !segment.is_empty());
    let owner = segments.next()?;
    let name = segments.next()?;
    if owner.is_empty() || name.is_empty() {
        return None;
    }
    Some(format!("{}/{}", owner.to_lowercase(), name.to_lowercase()))
}

/// True when `repo` looks like a GGUF / mirror packaging derivative, not a model release.
///
/// Used to crawl Hub `base_model` links through quant/mirror repos while stopping at the
/// first real release (e.g. `Qwen/Qwen3-14B`), instead of following training ancestry into
/// pretrained bases (`Qwen/Qwen3-14B-Base`).
pub fn is_hf_packaging_derivative(repo: &str) -> bool {
    let Some(norm) = normalize_hf_repo_id(repo) else {
        return false;
    };
    let Some((_owner, name)) = norm.split_once('/') else {
        return false;
    };
    name.ends_with("-gguf")
}

/// Walk Hub `base_model` parents through packaging derivatives only, up to
/// [`HF_BASE_MODEL_CRAWL_MAX_DEPTH`] hops (or until no parent / a cycle).
///
/// While the current repo looks like a GGUF/mirror pack (`*-GGUF`), follow its Hub parent.
/// Stop as soon as the current repo is a normal release — do not continue into pretrained
/// `-Base` / finetune ancestry.
///
/// `parent_of(repo)` returns the immediate Hub base model for `repo`, or `None` when the
/// model has no parent (or the hop should stop). Returns the farthest repo id reached
/// within the packaging crawl.
pub fn resolve_root_hf_base_model(
    start: &str,
    parent_of: impl FnMut(&str) -> Option<String>,
) -> String {
    resolve_root_hf_base_model_with_depth(start, HF_BASE_MODEL_CRAWL_MAX_DEPTH, parent_of)
}

/// Same as [`resolve_root_hf_base_model`] with an explicit depth cap (for tests).
pub fn resolve_root_hf_base_model_with_depth(
    start: &str,
    max_depth: usize,
    mut parent_of: impl FnMut(&str) -> Option<String>,
) -> String {
    let trimmed = start.trim();
    if trimmed.is_empty() {
        return start.to_string();
    }

    let mut current = trimmed.to_string();
    let mut visited: HashSet<String> = HashSet::new();

    for _ in 0..max_depth {
        // Stop on the first non-packaging repo (the release we want as model_id).
        if !is_hf_packaging_derivative(&current) {
            return current;
        }

        let Some(key) = normalize_hf_repo_id(&current) else {
            return current;
        };
        if !visited.insert(key.clone()) {
            return current;
        }

        let Some(parent) = parent_of(&current) else {
            return current;
        };
        let parent = parent.trim();
        if parent.is_empty() {
            return current;
        }

        let Some(parent_key) = normalize_hf_repo_id(parent) else {
            return current;
        };
        if parent_key == key || visited.contains(&parent_key) {
            return current;
        }

        current = parent.to_string();
    }

    current
}

/// Parse a Hugging Face repo id or model page URL into `owner/name` (lowercase).
pub fn canonical_model_id_from_hf_repo(repo: &str) -> Option<String> {
    let path = hf_repo_path(repo)?;
    let mut segments = path.split('/').filter(|segment| !segment.is_empty());
    let owner = segments.next()?;
    let name = segments.next()?;
    if owner.is_empty() || name.is_empty() {
        return None;
    }
    Some(format!(
        "{}/{}",
        owner.to_lowercase(),
        strip_gguf_repo_suffix(&name.to_lowercase())
    ))
}

/// Derive model id from the Hugging Face download source when GGUF base-model metadata is absent.
pub fn canonical_model_id_from_download_source(source: &str) -> Option<String> {
    canonical_model_id_from_hf_repo(source)
}

/// Derive catalog family id from the Hugging Face download source when GGUF metadata is absent.
pub fn family_from_download_source(source: &str) -> Option<String> {
    family_from_hf_repo(source)
}

/// Catalog family id: lowercase owner segment of a Hugging Face repo id or model page URL.
pub fn family_from_hf_repo(repo: &str) -> Option<String> {
    let path = hf_repo_path(repo)?;
    path.split('/')
        .filter(|segment| !segment.is_empty())
        .next()
        .map(|owner| owner.to_lowercase())
}

/// Strip trailing `-GGUF` from a HF repo name segment (quantized mirror repos).
fn strip_gguf_repo_suffix(name: &str) -> String {
    const SUFFIX: &str = "-gguf";
    if name.len() > SUFFIX.len() && name.ends_with(SUFFIX) {
        name[..name.len() - SUFFIX.len()].to_string()
    } else {
        name.to_string()
    }
}

/// GGUF metadata key for the upstream base model repo URL.
pub fn base_model_repo_url_metadata_key() -> &'static str {
    BASE_MODEL_REPO_URL_KEY
}

fn hf_repo_path(repo: &str) -> Option<String> {
    let trimmed = repo.trim();
    if trimmed.is_empty() {
        return None;
    }

    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let without_scheme = trimmed
            .strip_prefix("https://")
            .or_else(|| trimmed.strip_prefix("http://"))?;
        let path = without_scheme
            .split_once('?')
            .map(|(left, _)| left)
            .unwrap_or(without_scheme);
        let path = path
            .strip_prefix("huggingface.co/")
            .or_else(|| path.strip_prefix("www.huggingface.co/"))
            .or_else(|| path.strip_prefix("hf.co/"))
            .or_else(|| path.strip_prefix("www.hf.co/"))
            .unwrap_or(path);
        return Some(path.trim_matches('/').to_string());
    }

    if trimmed.contains('/') {
        return Some(trimmed.trim_matches('/').to_string());
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hf_repo_id() {
        assert_eq!(
            canonical_model_id_from_hf_repo("Qwen/Qwen3.6-27B").as_deref(),
            Some("qwen/qwen3.6-27b")
        );
    }

    #[test]
    fn parses_hf_model_url() {
        assert_eq!(
            canonical_model_id_from_hf_repo("https://huggingface.co/Qwen/Qwen3.6-27B").as_deref(),
            Some("qwen/qwen3.6-27b")
        );
    }

    #[test]
    fn ignores_extra_url_path_segments() {
        assert_eq!(
            canonical_model_id_from_hf_repo("https://huggingface.co/Qwen/Qwen3.6-27B/tree/main")
                .as_deref(),
            Some("qwen/qwen3.6-27b")
        );
    }

    #[test]
    fn strips_gguf_suffix_from_repo_name() {
        assert_eq!(
            canonical_model_id_from_download_source("Qwen/Qwen2.5-0.5B-Instruct-GGUF").as_deref(),
            Some("qwen/qwen2.5-0.5b-instruct")
        );
        assert_eq!(
            canonical_model_id_from_download_source(
                "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF?show_file_info=qwen2.5-0.5b-instruct-q4_k_m.gguf"
            )
            .as_deref(),
            Some("qwen/qwen2.5-0.5b-instruct")
        );
    }

    #[test]
    fn non_gguf_repos_unchanged() {
        assert_eq!(
            canonical_model_id_from_hf_repo("Qwen/Qwen3.6-27B").as_deref(),
            Some("qwen/qwen3.6-27b")
        );
    }

    #[test]
    fn family_from_hf_base_model_url() {
        assert_eq!(
            family_from_hf_repo("https://huggingface.co/Qwen/Qwen3.6-27B").as_deref(),
            Some("qwen")
        );
        assert_eq!(
            family_from_hf_repo("Qwen/Qwen3.6-27B").as_deref(),
            Some("qwen")
        );
    }

    #[test]
    fn family_from_download_repo() {
        assert_eq!(
            family_from_hf_repo("unsloth/Qwen3.6-27B-GGUF").as_deref(),
            Some("unsloth")
        );
        assert_eq!(
            family_from_download_source("gpt-oss/gpt-oss-20b").as_deref(),
            Some("gpt-oss")
        );
    }

    #[test]
    fn picks_first_hf_base_model_repo() {
        assert_eq!(
            first_hf_base_model_repo(["meta-llama/Llama-3.3-70B-Instruct"]).as_deref(),
            Some("meta-llama/Llama-3.3-70B-Instruct")
        );
        assert_eq!(
            first_hf_base_model_repo(["", "  ", "Qwen/Qwen3.6-27B"]).as_deref(),
            Some("Qwen/Qwen3.6-27B")
        );
        assert_eq!(first_hf_base_model_repo(["not-a-repo"]).as_deref(), None);
        assert_eq!(
            canonical_model_id_from_hf_repo(
                first_hf_base_model_repo(["meta-llama/Llama-3.3-70B-Instruct"]).unwrap()
            )
            .as_deref(),
            Some("meta-llama/llama-3.3-70b-instruct")
        );
    }

    #[test]
    fn normalize_hf_repo_id_lowercases_and_keeps_gguf() {
        assert_eq!(
            normalize_hf_repo_id("Unsloth/GLM-4.7-Flash-GGUF").as_deref(),
            Some("unsloth/glm-4.7-flash-gguf")
        );
    }

    #[test]
    fn packaging_derivative_detects_gguf_suffix() {
        assert!(is_hf_packaging_derivative("unsloth/Qwen3-14B-GGUF"));
        assert!(is_hf_packaging_derivative("aquaduck/GLM-4.7-Flash-GGUF"));
        assert!(!is_hf_packaging_derivative("Qwen/Qwen3-14B"));
        assert!(!is_hf_packaging_derivative("Qwen/Qwen3-14B-Base"));
        assert!(!is_hf_packaging_derivative("zai-org/GLM-4.7-Flash"));
    }

    #[test]
    fn crawl_follows_packaging_parents_only() {
        let parent_of = |repo: &str| -> Option<String> {
            match normalize_hf_repo_id(repo)?.as_str() {
                "aquaduck/glm-4.7-flash-gguf" => Some("unsloth/GLM-4.7-Flash-GGUF".into()),
                "unsloth/glm-4.7-flash-gguf" => Some("zai-org/GLM-4.7-Flash".into()),
                "zai-org/glm-4.7-flash" => Some("some-org/Should-Not-Reach".into()),
                _ => None,
            }
        };
        // Quantized GGUF with a terminal release (one hop).
        assert_eq!(
            resolve_root_hf_base_model("unsloth/GLM-4.7-Flash-GGUF", |repo| {
                match normalize_hf_repo_id(repo)?.as_str() {
                    "unsloth/glm-4.7-flash-gguf" => Some("zai-org/GLM-4.7-Flash".into()),
                    "zai-org/glm-4.7-flash" => None,
                    _ => None,
                }
            }),
            "zai-org/GLM-4.7-Flash"
        );
        // Mirror → quantized GGUF → release (two packaging hops); do not follow further.
        assert_eq!(
            resolve_root_hf_base_model("aquaduck/GLM-4.7-Flash-GGUF", parent_of),
            "zai-org/GLM-4.7-Flash"
        );
        assert_eq!(
            canonical_model_id_from_hf_repo(&resolve_root_hf_base_model(
                "aquaduck/GLM-4.7-Flash-GGUF",
                parent_of
            ))
            .as_deref(),
            Some("zai-org/glm-4.7-flash")
        );
    }

    #[test]
    fn crawl_stops_before_pretrained_base_of_instruct() {
        // unsloth GGUF → Qwen3-14B (release) → Qwen3-14B-Base (pretrained ancestry).
        // model_id must be the post-trained release, not the Hub tree root.
        let parent_of = |repo: &str| -> Option<String> {
            match normalize_hf_repo_id(repo)?.as_str() {
                "unsloth/qwen3-14b-gguf" => Some("Qwen/Qwen3-14B".into()),
                "qwen/qwen3-14b" => Some("Qwen/Qwen3-14B-Base".into()),
                _ => None,
            }
        };
        assert_eq!(
            resolve_root_hf_base_model("unsloth/Qwen3-14B-GGUF", parent_of),
            "Qwen/Qwen3-14B"
        );
        assert_eq!(
            canonical_model_id_from_hf_repo(&resolve_root_hf_base_model(
                "unsloth/Qwen3-14B-GGUF",
                parent_of
            ))
            .as_deref(),
            Some("qwen/qwen3-14b")
        );
    }

    #[test]
    fn crawl_does_not_follow_from_non_packaging_start() {
        let parent_of = |repo: &str| -> Option<String> {
            match normalize_hf_repo_id(repo)?.as_str() {
                "qwen/qwen3-14b" => Some("Qwen/Qwen3-14B-Base".into()),
                _ => None,
            }
        };
        assert_eq!(
            resolve_root_hf_base_model("Qwen/Qwen3-14B", parent_of),
            "Qwen/Qwen3-14B"
        );
    }

    #[test]
    fn crawl_stops_on_cycle() {
        let parent_of = |repo: &str| -> Option<String> {
            match normalize_hf_repo_id(repo)?.as_str() {
                "org/a-gguf" => Some("org/B-GGUF".into()),
                "org/b-gguf" => Some("org/A-GGUF".into()),
                _ => None,
            }
        };
        assert_eq!(
            resolve_root_hf_base_model("org/A-GGUF", parent_of),
            "org/B-GGUF"
        );
    }

    #[test]
    fn crawl_stops_on_self_parent() {
        let parent_of = |repo: &str| -> Option<String> { Some(repo.to_string()) };
        assert_eq!(
            resolve_root_hf_base_model("unsloth/GLM-4.7-Flash-GGUF", parent_of),
            "unsloth/GLM-4.7-Flash-GGUF"
        );
    }

    #[test]
    fn crawl_stops_at_depth_cap() {
        let parent_of = |repo: &str| -> Option<String> {
            let norm = normalize_hf_repo_id(repo)?;
            let n: u32 = norm
                .strip_prefix("org/m")
                .and_then(|s| s.strip_suffix("-gguf"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            Some(format!("org/m{}-GGUF", n + 1))
        };
        assert_eq!(
            resolve_root_hf_base_model_with_depth("org/m0-GGUF", 3, parent_of),
            "org/m3-GGUF"
        );
    }
}
