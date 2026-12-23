//! Every setting a machine x model profile may hold.
//!
//! Each entry maps a profile key to the `AQD_*` variable the engines already read, so a profile value reaches
//! the code through the same parse path as the variable (Rust reads go through [`crate::var`]; the MLX sidecar
//! receives profile values in its environment). Defaults stay in the engines: a key absent from the profile
//! leaves the engine's own default in place.

/// Value type and legal range of a setting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// Rendered "1" / "0".
    Bool,
    Int {
        min: i64,
        max: i64,
    },
    Float {
        min: f64,
        max: f64,
    },
    /// Comma-separated floats, each >= 0.
    FloatList {
        min_len: usize,
        max_len: usize,
    },
    /// One of a fixed set of strings.
    Choice(&'static [&'static str]),
    /// "auto" or an integer in range.
    AutoOrInt {
        min: i64,
        max: i64,
    },
}

/// What changing the setting does to generated text, relative to the engine default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Output {
    /// Bit-identical output.
    Exact,
    /// Rounding-level differences; gated by a KL check.
    Rounding,
    /// Different output; a profile may set it only with `allow_output_change = true`.
    Changes,
    /// Not yet measured; must be gated before the automated search may change it.
    Unmeasured,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Gguf,
    Mlx,
    Both,
}

#[derive(Debug, Clone, Copy)]
pub struct Setting {
    /// Key in the profile's `[settings]` table.
    pub key: &'static str,
    /// Variable the engine reads; `None` for settings with no variable (applied through a dedicated accessor).
    pub env: Option<&'static str>,
    pub kind: Kind,
    pub engine: Engine,
    pub output: Output,
}

const fn s(
    key: &'static str,
    env: &'static str,
    kind: Kind,
    engine: Engine,
    output: Output,
) -> Setting {
    Setting {
        key,
        env: Some(env),
        kind,
        engine,
        output,
    }
}

use Engine::{Both, Gguf, Mlx};
use Kind::{AutoOrInt, Bool, Choice, Float, FloatList, Int};
use Output::{Changes, Exact, Rounding, Unmeasured};

const ROWS: Kind = Int { min: 1, max: 64 };
const SIMDGROUPS: Kind = Int { min: 1, max: 8 };
const DEPTH: Kind = Int { min: 1, max: 7 };
const SLOTS: Kind = Int { min: 0, max: 16 };
const TOKENS: Kind = Int {
    min: 0,
    max: 10_000_000,
};
const COSTS: Kind = FloatList {
    min_len: 1,
    max_len: 16,
};

pub static SETTINGS: &[Setting] = &[
    // ---- A. tuned values: GGUF ----
    // Slots < 2 turn the batcher off.
    s("llama_batch", "AQD_LLAMA_BATCH", SLOTS, Gguf, Exact),
    // Split-stage batch slots (< 2 = off). MLX turns split batching on or off with `split_batch` instead.
    s("split_batch_slots", "AQD_SPLIT_BATCH_SLOTS", SLOTS, Gguf, Exact),
    // Batched contexts' attention: llama.cpp's "Flash Attention over K/V rows" kernel, or attention over the whole
    // unified cache with a mask. Another kernel, so rounding-class (GGUF has no KL check: the tune requires the
    // same greedy output); greedy output was identical on Llama 3.2 3B, gemma-4 26B-A4B, GLM-4.7-Flash, Qwen3.8 27B.
    s("llama_kv_rows", "AQD_LLAMA_KV_ROWS", Bool, Gguf, Rounding),
    s(
        "llama_batch_rows",
        "AQD_LLAMA_BATCH_ROWS",
        ROWS,
        Gguf,
        Exact,
    ),
    s(
        "llama_batch_ctx",
        "AQD_LLAMA_BATCH_CTX",
        Int {
            min: 512,
            max: 1 << 21,
        },
        Gguf,
        Exact,
    ),
    s(
        "split_batch_gather_ms",
        "AQD_SPLIT_BATCH_GATHER_MS",
        Float {
            min: 0.0,
            max: 100.0,
        },
        Gguf,
        Exact,
    ),
    s("split_mtp_rows", "AQD_SPLIT_MTP_ROWS", ROWS, Gguf, Exact),
    s(
        "split_rollback",
        "AQD_SPLIT_ROLLBACK",
        Int { min: 0, max: 15 },
        Gguf,
        Exact,
    ),
    // GGUF MTP draft depth (the model package's `mtp.n_max`); no variable, read with `crate::mtp_n_max`.
    Setting {
        key: "mtp_n_max",
        env: None,
        kind: DEPTH,
        engine: Gguf,
        output: Exact,
    },
    // ---- A. tuned values: both engines ----
    s(
        "split_prefill_chunk",
        "AQD_SPLIT_PREFILL_CHUNK",
        Int {
            min: 1,
            max: 65_536,
        },
        Both,
        Exact,
    ),
    // ---- A. tuned values: MLX ----
    s("mtp_depth", "AQD_MTP_DEPTH", DEPTH, Mlx, Exact),
    s("mtp_max_depth", "AQD_MTP_MAX_DEPTH", DEPTH, Mlx, Exact),
    s("mtp_costs", "AQD_MTP_COSTS", COSTS, Mlx, Exact),
    s(
        "mtp_draft_cost",
        "AQD_MTP_DRAFT_COST",
        Float {
            min: 0.0,
            max: 10.0,
        },
        Mlx,
        Exact,
    ),
    s(
        "mtp_draft_vocab",
        "AQD_MTP_DRAFT_VOCAB",
        Int {
            min: 0,
            max: 1_000_000,
        },
        Mlx,
        Exact,
    ),
    s(
        "dspark_k",
        "AQD_DSPARK_K",
        Int { min: 1, max: 16 },
        Mlx,
        Exact,
    ),
    s(
        "dspark_cool",
        "AQD_DSPARK_COOL",
        Int {
            min: 0,
            max: 100_000,
        },
        Mlx,
        Exact,
    ),
    s("dspark_costs", "AQD_DSPARK_COSTS", COSTS, Mlx, Exact),
    s(
        "dspark_draft_cost",
        "AQD_DSPARK_DRAFT_COST",
        FloatList {
            min_len: 1,
            max_len: 4,
        },
        Mlx,
        Exact,
    ),
    s(
        "dspark_min_acc",
        "AQD_DSPARK_MIN_ACC",
        Float { min: 0.0, max: 1.0 },
        Mlx,
        Exact,
    ),
    s(
        "dspark_vocab",
        "AQD_DSPARK_VOCAB",
        Int {
            min: 0,
            max: 1_000_000,
        },
        Mlx,
        Exact,
    ),
    s(
        "dspark_bits",
        "AQD_DSPARK_BITS",
        Int { min: 2, max: 16 },
        Mlx,
        Exact,
    ),
    s(
        "spec_pipeline",
        "AQD_SPEC_PIPELINE",
        Int { min: 0, max: 64 },
        Mlx,
        Exact,
    ),
    s(
        "prefill_step",
        "AQD_PREFILL_STEP",
        Int {
            min: 64,
            max: 65_536,
        },
        Mlx,
        Unmeasured,
    ),
    s(
        "prefix_cache_gb",
        "AQD_PREFIX_CACHE_GB",
        Float {
            min: 0.0,
            max: 4096.0,
        },
        Mlx,
        Exact,
    ),
    s(
        "prefix_disk_gb",
        "AQD_PREFIX_DISK_GB",
        Float {
            min: 0.0,
            max: 100_000.0,
        },
        Mlx,
        Exact,
    ),
    s(
        "prefix_disk_min_tokens",
        "AQD_PREFIX_DISK_MIN_TOKENS",
        TOKENS,
        Mlx,
        Exact,
    ),
    s(
        "prefix_min_tokens",
        "AQD_PREFIX_MIN_TOKENS",
        TOKENS,
        Mlx,
        Exact,
    ),
    s(
        "inkling_stack_rows",
        "AQD_INKLING_STACK_ROWS",
        ROWS,
        Mlx,
        Rounding,
    ),
    s("split_batch_rows", "AQD_SPLIT_BATCH_ROWS", ROWS, Mlx, Exact),
    s(
        "split_mtp_depth",
        "AQD_SPLIT_MTP_DEPTH",
        AutoOrInt { min: 1, max: 7 },
        Mlx,
        Exact,
    ),
    s(
        "split_mtp_max_depth",
        "AQD_SPLIT_MTP_MAX_DEPTH",
        DEPTH,
        Mlx,
        Exact,
    ),
    s(
        "split_wire",
        "AQD_SPLIT_WIRE",
        Choice(&["bf16", "f16"]),
        Mlx,
        Changes,
    ),
    // ---- B. switches: kernel variants (MLX) ----
    // Classes measured with `aqd profile kl` (switch flipped from its default vs the defaults; 4 prompts x 64
    // tokens, 1-row decode and 4-row verify paths), M5 Pro, 2026-12-09. Exact = KL 0 and top-1 100% in both paths on
    // every model whose path the switch changes.
    // Qwen3.6-35B-A3B and Qwen3.8-27B: logits bit-identical.
    s("add_norm", "AQD_ADD_NORM", Bool, Mlx, Exact),
    // Fused q/k/v projection. Qwen3.6 KL 2.4e-4 / 3.0e-4 (floor 4.8e-4); Qwen3.8 7.5e-5 / 8.2e-5 (floor 3.5e-4).
    s("attn_qkv", "AQD_ATTN_QKV", Bool, Mlx, Rounding),
    // All qwen3.5 projection fusions (includes attn_qkv). Qwen3.6 KL 2.5e-4 / 3.1e-4; Qwen3.8 5.4e-5 / 6.5e-5.
    s("qwen_fuse", "AQD_QWEN_FUSE", Bool, Mlx, Rounding),
    // MoE decode glue (256-expert models): Qwen3.6 bit-identical.
    s("moe_glue", "AQD_MOE_GLUE", Bool, Mlx, Exact),
    // Prefill without the recurrent-layer mask: Qwen3.6, Qwen3.8 and Inkling-2-Mini bit-identical.
    s("ssm_mask_drop", "AQD_SSM_MASK_DROP", Bool, Mlx, Exact),
    // Gated-delta decode glue and 4-row recurrence: Qwen3.6 and Qwen3.8 bit-identical.
    s("gdn_decode", "AQD_GDN_DECODE", Bool, Mlx, Exact),
    s("gdn_rows", "AQD_GDN_ROWS", Bool, Mlx, Exact),
    s("f32_rows", "AQD_F32_ROWS", Bool, Mlx, Rounding),
    s(
        "mtp_rows_kernel",
        "AQD_MTP_ROWS_KERNEL",
        Bool,
        Mlx,
        Rounding,
    ),
    // Split serving only (two machines): not measurable by a one-machine KL check.
    s("split_fused", "AQD_SPLIT_FUSED", Bool, Mlx, Unmeasured),
    // Split-stage batching on or off (rows per pass: `split_batch_rows`). GGUF sets a slot count with
    // `split_batch_slots` instead.
    s("split_batch", "AQD_SPLIT_BATCH", Bool, Mlx, Exact),
    s(
        "split_rows_kernel",
        "AQD_SPLIT_ROWS_KERNEL",
        Bool,
        Mlx,
        Rounding,
    ),
    s("inkling_dconv", "AQD_INKLING_DCONV", Bool, Mlx, Rounding),
    s(
        "inkling_fast_moe",
        "AQD_INKLING_FAST_MOE",
        Bool,
        Mlx,
        Rounding,
    ),
    s(
        "inkling_linear_ring",
        "AQD_INKLING_LINEAR_RING",
        Bool,
        Mlx,
        Rounding,
    ),
    s(
        "inkling_mg_fused",
        "AQD_INKLING_MG_FUSED",
        Bool,
        Mlx,
        Rounding,
    ),
    s("inkling_mgb", "AQD_INKLING_MGB", Bool, Mlx, Rounding),
    s(
        "inkling_router_rows",
        "AQD_INKLING_ROUTER_ROWS",
        Bool,
        Mlx,
        Rounding,
    ),
    s(
        "inkling_sconv_verify",
        "AQD_INKLING_SCONV_VERIFY",
        Bool,
        Mlx,
        Rounding,
    ),
    s(
        "inkling_sdpa_attn",
        "AQD_INKLING_SDPA_ATTN",
        Bool,
        Mlx,
        Rounding,
    ),
    s(
        "inkling_splitk_attn",
        "AQD_INKLING_SPLITK_ATTN",
        Bool,
        Mlx,
        Rounding,
    ),
    // ---- B. switches: policy ----
    s("mtp", "AQD_MTP", Bool, Mlx, Exact),
    // "all" also adapts MoE MTP heads; "auto"/"1" adapt dense heads only.
    s(
        "mtp_adapt",
        "AQD_MTP_ADAPT",
        Choice(&["auto", "all", "0", "1"]),
        Mlx,
        Exact,
    ),
    s("mtp_stoch", "AQD_MTP_STOCH", Bool, Mlx, Changes),
    s("dspark", "AQD_DSPARK", Bool, Mlx, Exact),
    s("dspark_adapt", "AQD_DSPARK_ADAPT", Bool, Mlx, Exact),
    s("dspark_stoch", "AQD_DSPARK_STOCH", Bool, Mlx, Changes),
    // 8-bit attention projections and lm_head (lossy weights): opt-in only, so classed as changing output (a profile
    // needs allow_output_change = true; the tune never picks it). Its KL is rounding-sized all the same:
    // Inkling-2-Mini 1.4e-3 / 2.5e-3 (floor 1.9e-3), top-1 98.4% / 97.3% (floor 98.8%).
    s("inkling_q8", "AQD_INKLING_Q8", Bool, Mlx, Changes),
    s("split_mtp", "AQD_SPLIT_MTP", Bool, Both, Exact),
    // ---- C. kernel constants: searched only by `aqd profile tune --with-kernels` / `--kernels-only` ----
    // GGUF (Metal matmul launches, set in our llama.cpp copy before the model loads). Simdgroup counts regroup output
    // rows across simdgroups; each row's arithmetic is unchanged.
    s("metal_mv_ext_nsg", "AQD_METAL_MV_EXT_NSG", SIMDGROUPS, Gguf, Exact),
    // The multi-row kernel for 2-3 row K-quant batches sums in another order than the one-row kernel.
    s(
        "metal_mv_ext_kq_min",
        "AQD_METAL_MV_EXT_KQ_MIN",
        Int { min: 2, max: 9 },
        Gguf,
        Rounding,
    ),
    s("metal_mv_nsg_q4_k", "AQD_METAL_MV_NSG_Q4_K", SIMDGROUPS, Gguf, Exact),
    s("metal_mv_nsg_q5_k", "AQD_METAL_MV_NSG_Q5_K", SIMDGROUPS, Gguf, Exact),
    s("metal_mv_nsg_q6_k", "AQD_METAL_MV_NSG_Q6_K", SIMDGROUPS, Gguf, Exact),
    s("metal_mv_nsg_iq4_nl", "AQD_METAL_MV_NSG_IQ4_NL", SIMDGROUPS, Gguf, Exact),
    s("metal_mv_nsg_iq4_xs", "AQD_METAL_MV_NSG_IQ4_XS", SIMDGROUPS, Gguf, Exact),
    // MLX: simdgroups per threadgroup of Inkling's fast MoE kernels (each output row is one half-simdgroup's).
    s("inkling_moe_sgs", "AQD_INKLING_MOE_SGS", SIMDGROUPS, Mlx, Exact),
];

/// Kernel variant switches the tune tries flipping (section B, single-machine paths; the split_* ones need two
/// machines). Listed rather than picked by output class, so classifying a switch doesn't change what is searched.
pub const KERNEL_SWITCHES: &[&str] = &[
    "add_norm",
    "attn_qkv",
    "qwen_fuse",
    "moe_glue",
    "ssm_mask_drop",
    "gdn_decode",
    "gdn_rows",
    "f32_rows",
    "mtp_rows_kernel",
    "inkling_dconv",
    "inkling_fast_moe",
    "inkling_linear_ring",
    "inkling_mg_fused",
    "inkling_mgb",
    "inkling_router_rows",
    "inkling_sconv_verify",
    "inkling_sdpa_attn",
    "inkling_splitk_attn",
];

/// Keys of the kernel constants (section C): left out of a default tune.
pub const KERNEL_CONSTANTS: &[&str] = &[
    "metal_mv_ext_nsg",
    "metal_mv_ext_kq_min",
    "metal_mv_nsg_q4_k",
    "metal_mv_nsg_q5_k",
    "metal_mv_nsg_q6_k",
    "metal_mv_nsg_iq4_nl",
    "metal_mv_nsg_iq4_xs",
    "inkling_moe_sgs",
];

pub fn by_key(key: &str) -> Option<&'static Setting> {
    SETTINGS.iter().find(|s| s.key == key)
}

pub fn by_env(env: &str) -> Option<&'static Setting> {
    SETTINGS.iter().find(|s| s.env == Some(env))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn keys_and_envs_are_unique() {
        let keys: HashSet<_> = SETTINGS.iter().map(|s| s.key).collect();
        assert_eq!(keys.len(), SETTINGS.len());
        let envs: Vec<_> = SETTINGS.iter().filter_map(|s| s.env).collect();
        assert_eq!(envs.iter().collect::<HashSet<_>>().len(), envs.len());
        for s in SETTINGS {
            if let Some(e) = s.env {
                assert_eq!(
                    e.strip_prefix("AQD_")
                        .map(str::to_ascii_lowercase)
                        .as_deref(),
                    Some(s.key)
                );
            }
        }
    }

    #[test]
    fn covers_the_inventory() {
        // Inventory: 31 tuned values + 31 switches + the kernel constants. Here cache_type (a CLI flag) is left out,
        // mtp_n_max (the manifest's GGUF depth) is added, and split batching is a GGUF slot count
        // (split_batch_slots, a value) and an MLX switch (split_batch).
        assert_eq!(SETTINGS.len(), 31 + 31 + KERNEL_CONSTANTS.len());
        for k in KERNEL_CONSTANTS {
            assert!(by_key(k).is_some(), "{k}");
        }
        for k in KERNEL_SWITCHES {
            let s = by_key(k).unwrap_or_else(|| panic!("{k}"));
            assert!(s.kind == Bool && s.engine == Mlx && !k.starts_with("split_"), "{k}");
        }
    }
}
