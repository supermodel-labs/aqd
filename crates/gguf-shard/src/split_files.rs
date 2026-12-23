//! llama.cpp multi-file GGUF names: `<name>-00001-of-00003.gguf`.
//!
//! Hugging Face hosts large quants this way (Unsloth, etc.). llama.cpp loads the
//! first part and discovers siblings next to it. These are storage shards, not
//! aqd `layer_slice` halves.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

/// Parsed `*-NNNNN-of-MMMMM.gguf` filename (1-based index in the name).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufSplitName {
    /// Path stem without the `-NNNNN-of-MMMMM` suffix (may include directories).
    pub prefix: String,
    /// 1-based part index from the filename.
    pub index: u32,
    pub count: u32,
}

const SPLIT_SUFFIX_LEN: usize = 15; // `-00001-of-00003`

/// Parse a Hub rfilename or local basename (`foo-00001-of-00003.gguf`).
pub fn parse_gguf_split_name(path: &str) -> Option<GgufSplitName> {
    let trimmed = path.trim().trim_end_matches(['/', '\\']);
    let stem = trimmed
        .strip_suffix(".gguf")
        .or_else(|| trimmed.strip_suffix(".GGUF"))
        .unwrap_or(trimmed);
    if stem.len() <= SPLIT_SUFFIX_LEN {
        return None;
    }
    let suffix_at = stem.len() - SPLIT_SUFFIX_LEN;
    let suffix = &stem[suffix_at..];
    let bytes = suffix.as_bytes();
    if bytes[0] != b'-' || &bytes[6..10] != b"-of-" {
        return None;
    }
    if !bytes[1..6].iter().all(u8::is_ascii_digit) || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let index = std::str::from_utf8(&bytes[1..6])
        .ok()?
        .parse::<u32>()
        .ok()?;
    let count = std::str::from_utf8(&bytes[10..15])
        .ok()?
        .parse::<u32>()
        .ok()?;
    if index == 0 || count == 0 || index > count {
        return None;
    }
    let prefix = &stem[..suffix_at];
    if prefix.is_empty() {
        return None;
    }
    Some(GgufSplitName {
        prefix: prefix.to_string(),
        index,
        count,
    })
}

/// Stem without `-00001-of-00003` (and without `.gguf`). `None` if not a split.
pub fn strip_gguf_split_suffix(path: &str) -> Option<String> {
    parse_gguf_split_name(path).map(|info| info.prefix)
}

/// Local filename for part `index` (1-based) of a split set.
pub fn gguf_split_filename(prefix: &str, index: u32, count: u32) -> String {
    let base = Path::new(prefix)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(prefix);
    format!("{base}-{index:05}-of-{count:05}.gguf")
}

/// Collapse matching GGUF rfilenames into one logical file (single or complete split set).
///
/// Parts are returned in llama.cpp load order (`00001` first). Multiple unrelated
/// matches or an incomplete split set are errors.
pub fn resolve_logical_gguf_files(matches: &[String]) -> Result<Vec<String>> {
    if matches.is_empty() {
        bail!("no .gguf files");
    }
    if matches.len() == 1 {
        return Ok(vec![matches[0].clone()]);
    }

    let mut split_groups: BTreeMap<(String, u32), Vec<(u32, String)>> = BTreeMap::new();
    let mut singles = Vec::new();
    for file in matches {
        if let Some(info) = parse_gguf_split_name(file) {
            split_groups
                .entry((info.prefix, info.count))
                .or_default()
                .push((info.index, file.clone()));
        } else {
            singles.push(file.clone());
        }
    }

    let mut complete = Vec::new();
    let mut incomplete = Vec::new();
    for ((prefix, count), mut parts) in split_groups {
        parts.sort_by_key(|(idx, _)| *idx);
        let mut seen = std::collections::BTreeSet::new();
        parts.retain(|(idx, _)| seen.insert(*idx));
        let indices: Vec<u32> = parts.iter().map(|(idx, _)| *idx).collect();
        let expected: Vec<u32> = (1..=count).collect();
        if indices == expected {
            complete.push(parts.into_iter().map(|(_, file)| file).collect::<Vec<_>>());
        } else {
            incomplete.push(format!(
                "{prefix}: expected {count} parts, found {}",
                parts
                    .iter()
                    .map(|(_, file)| file.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    if complete.len() == 1 && singles.is_empty() && incomplete.is_empty() {
        return Ok(complete.pop().expect("one complete split set"));
    }
    if complete.is_empty() && singles.len() == 1 && incomplete.is_empty() {
        return Ok(singles);
    }

    let mut listed = matches.to_vec();
    listed.sort();
    if !incomplete.is_empty() {
        bail!(
            "incomplete llama.cpp GGUF split set ({}); files: {}",
            incomplete.join("; "),
            listed.join(", ")
        );
    }
    bail!(
        "multiple .gguf files match: {} ; choose one with --file-name",
        listed.join(", ")
    )
}

/// On-disk sibling paths for a llama.cpp split GGUF, or just `path` when it is a single file.
///
/// Missing parts are an error so llama.cpp is not asked to load an incomplete set.
pub fn gguf_split_parts_on_disk(path: &Path) -> Result<Vec<PathBuf>> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .context("GGUF path missing filename")?;
    let Some(info) = parse_gguf_split_name(name) else {
        return Ok(vec![path.to_path_buf()]);
    };
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut paths = Vec::with_capacity(info.count as usize);
    for index in 1..=info.count {
        let fname = gguf_split_filename(&info.prefix, index, info.count);
        let part = dir.join(&fname);
        if !part.is_file() {
            bail!(
                "missing GGUF split part {fname} (expected {index} of {} next to {})",
                info.count,
                path.display()
            );
        }
        paths.push(part);
    }
    Ok(paths)
}

/// Files in `all` that belong to the same llama.cpp split set as `selected`.
pub fn hf_split_set_for(selected: &str, all: &[String]) -> Result<Vec<String>> {
    let Some(info) = parse_gguf_split_name(selected) else {
        return Ok(vec![selected.to_string()]);
    };

    let mut group: Vec<String> = all
        .iter()
        .filter(|file| {
            parse_gguf_split_name(file)
                .is_some_and(|other| other.prefix == info.prefix && other.count == info.count)
        })
        .cloned()
        .collect();

    if group.is_empty() {
        let base_prefix = Path::new(&info.prefix)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&info.prefix);
        group = all
            .iter()
            .filter(|file| {
                parse_gguf_split_name(file).is_some_and(|other| {
                    let other_base = Path::new(&other.prefix)
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or(&other.prefix);
                    other_base == base_prefix && other.count == info.count
                })
            })
            .cloned()
            .collect();
    }

    if group.is_empty() {
        group.push(selected.to_string());
    }
    resolve_logical_gguf_files(&group)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_unsloth_nested_split_name() {
        let info =
            parse_gguf_split_name("UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00003.gguf")
                .unwrap();
        assert_eq!(info.prefix, "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL");
        assert_eq!(info.index, 2);
        assert_eq!(info.count, 3);
    }

    #[test]
    fn parses_legacy_split_infix() {
        let info = parse_gguf_split_name("model-Q4_K_M-split-00001-of-00002.gguf").unwrap();
        assert_eq!(info.prefix, "model-Q4_K_M-split");
        assert_eq!(info.index, 1);
        assert_eq!(info.count, 2);
    }

    #[test]
    fn rejects_plain_gguf() {
        assert!(parse_gguf_split_name("Qwen3.8-27B-UD-Q4_K_M.gguf").is_none());
    }

    #[test]
    fn collapses_complete_three_part_set() {
        let files = vec![
            "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00003.gguf".into(),
            "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf".into(),
            "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00003.gguf".into(),
        ];
        let group = resolve_logical_gguf_files(&files).unwrap();
        assert_eq!(group.len(), 3);
        assert!(group[0].ends_with("-00001-of-00003.gguf"));
        assert!(group[2].ends_with("-00003-of-00003.gguf"));
    }

    #[test]
    fn incomplete_split_set_is_an_error() {
        let files = vec![
            "model-00001-of-00003.gguf".into(),
            "model-00002-of-00003.gguf".into(),
        ];
        let err = resolve_logical_gguf_files(&files).unwrap_err().to_string();
        assert!(err.contains("incomplete"), "{err}");
    }

    #[test]
    fn two_quantizations_stay_ambiguous() {
        let files = vec!["model-Q4_K_M.gguf".into(), "model-Q5_K_M.gguf".into()];
        let err = resolve_logical_gguf_files(&files).unwrap_err().to_string();
        assert!(err.contains("multiple .gguf files match"), "{err}");
    }

    #[test]
    fn hf_split_set_matches_nested_prefix() {
        let all = vec![
            "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf".into(),
            "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00002-of-00003.gguf".into(),
            "UD-Q3_K_XL/Qwen3.8-Flash-Next-UD-Q3_K_XL-00003-of-00003.gguf".into(),
            "UD-Q4_K_XL/other-00001-of-00002.gguf".into(),
        ];
        let group =
            hf_split_set_for("Qwen3.8-Flash-Next-UD-Q3_K_XL-00001-of-00003.gguf", &all).unwrap();
        assert_eq!(group.len(), 3);
        assert!(group[0].starts_with("UD-Q3_K_XL/"));
    }
}
