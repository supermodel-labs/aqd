//! KV cache dtype wiring for llama.cpp contexts.

use aqd_model_package::{KvCacheDtype, DEFAULT_KV_CACHE_DTYPE};
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams};

/// Apply KV cache element types for K and V.
///
/// Quantized V requires flash attention in llama.cpp; we force it on for Q8/Q4.
pub fn apply_kv_cache(params: LlamaContextParams, dtype: KvCacheDtype) -> LlamaContextParams {
    let (type_k, type_v) = match dtype {
        KvCacheDtype::F16 => (KvCacheType::F16, KvCacheType::F16),
        KvCacheDtype::Q8_0 => (KvCacheType::Q8_0, KvCacheType::Q8_0),
        KvCacheDtype::Q4_0 => (KvCacheType::Q4_0, KvCacheType::Q4_0),
    };
    let params = params.with_type_k(type_k).with_type_v(type_v);
    if matches!(dtype, KvCacheDtype::Q8_0 | KvCacheDtype::Q4_0) {
        params.with_flash_attention_policy(llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED)
    } else {
        params
    }
}

/// Apply aqd's default KV cache quantization (KV8).
pub fn apply_kv8(params: LlamaContextParams) -> LlamaContextParams {
    apply_kv_cache(params, DEFAULT_KV_CACHE_DTYPE)
}
