//! Build llama.cpp sampler chains from request sampling params.
//!
//! Order matches llama.cpp `common_params_sampling`: penalties → DRY → top-k →
//! top-p → min-p → temperature → dist. Classic token penalties stay off unless
//! the request sets them; DRY is the sequence-loop breaker.

use std::time::{SystemTime, UNIX_EPOCH};

use aqd_proto::SamplingParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;

/// llama.cpp `llama_sampler_init_penalties` clamps `last_n < 0` to 0, which
/// **disables** the sampler. 64 is llama.cpp's own default window.
pub(crate) const PENALTY_LAST_N: i32 = 64;

/// llama.cpp ships DRY in the default chain at multiplier 0 (off). 0.8 is the
/// usual enable strength (base / allowed length / breakers stay llama.cpp).
const DRY_MULTIPLIER: f32 = 0.8;
const DRY_BASE: f32 = 1.75;
const DRY_ALLOWED_LENGTH: i32 = 2;
/// DRY still honors `-1` = n_ctx_train. Penalties do not.
const DRY_PENALTY_LAST_N: i32 = -1;
const DRY_SEQ_BREAKERS: [&str; 4] = ["\n", ":", "\"", "*"];

fn sampler_seed(params: &SamplingParams) -> u32 {
    if let Some(seed) = params.seed {
        return seed as u32;
    }
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_nanos() as u32) ^ (d.as_secs() as u32).rotate_left(16))
        .unwrap_or(1)
}

fn penalties_enabled(params: &SamplingParams) -> bool {
    params.repeat_penalty != 1.0
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
}

pub fn build_sampler(model: &LlamaModel, params: &SamplingParams) -> LlamaSampler {
    let mut chain = Vec::new();
    if penalties_enabled(params) {
        chain.push(LlamaSampler::penalties(
            model.n_vocab(),
            PENALTY_LAST_N,
            params.repeat_penalty,
            params.frequency_penalty,
            params.presence_penalty,
        ));
    }
    chain.push(LlamaSampler::dry(
        model,
        DRY_MULTIPLIER,
        DRY_BASE,
        DRY_ALLOWED_LENGTH,
        DRY_PENALTY_LAST_N,
        DRY_SEQ_BREAKERS,
    ));
    chain.push(LlamaSampler::top_k(params.top_k));
    chain.push(LlamaSampler::top_p(params.top_p, 1));
    if let Some(min_p) = params.min_p.filter(|p| *p > 0.0) {
        chain.push(LlamaSampler::min_p(min_p, 1));
    }
    chain.push(LlamaSampler::temp(params.temperature));
    chain.push(LlamaSampler::dist(sampler_seed(params)));
    LlamaSampler::chain_simple(chain)
}
