//! Metal matmul launch settings from the profile (`metal_*` keys), handed to our llama.cpp copy before the model
//! loads (`ggml_metal_aqd_set` in ggml-metal-device.cpp). Their defaults are upstream's values.
//! Metal is built on macOS only, so the `metal` feature (on by default via aqd-worker, Linux too) is not enough.

/// Profile key -> llama.cpp setting name.
pub const METAL_KERNEL_SETTINGS: &[(&str, &str)] = &[
    ("metal_mv_ext_nsg", "mv_ext_nsg"),
    ("metal_mv_ext_kq_min", "mv_ext_kq_min"),
    ("metal_mv_nsg_q4_k", "mv_nsg_q4_k"),
    ("metal_mv_nsg_q5_k", "mv_nsg_q5_k"),
    ("metal_mv_nsg_q6_k", "mv_nsg_q6_k"),
    ("metal_mv_nsg_iq4_nl", "mv_nsg_iq4_nl"),
    ("metal_mv_nsg_iq4_xs", "mv_nsg_iq4_xs"),
];

#[cfg(all(feature = "metal", target_os = "macos"))]
extern "C" {
    fn ggml_metal_aqd_set(key: *const std::ffi::c_char, value: std::ffi::c_int) -> bool;
}

extern "C" {
    fn llama_aqd_set_kv_rows(on: std::ffi::c_int);
}

/// Set every Metal launch setting, and whether batched contexts attend over K/V rows (`llama_kv_rows`), from the
/// active profile (else its default for this architecture). Call once, before the model loads.
pub fn apply_kernel_settings() {
    let kv_rows = aqd_profile::flag("llama_kv_rows");
    // SAFETY: stores one int in a static of our llama.cpp copy; no context is created yet.
    unsafe { llama_aqd_set_kv_rows(std::ffi::c_int::from(kv_rows)) };
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let mut changed = Vec::new();
        for &(key, name) in METAL_KERNEL_SETTINGS {
            let Some(v) = aqd_profile::value::<i32>(key) else {
                continue;
            };
            let c_name = std::ffi::CString::new(name).expect("setting names have no NUL");
            // SAFETY: stores one int in a static of our llama.cpp copy; no model is loaded yet.
            if !unsafe { ggml_metal_aqd_set(c_name.as_ptr(), v) } {
                tracing::warn!(key, v, "llama.cpp rejected this kernel setting; its upstream value stays");
            } else if aqd_profile::defaults::rendered(key, aqd_profile::Engine::Gguf, None) != Some(v.to_string()) {
                changed.push(format!("{key}={v}"));
            }
        }
        if !changed.is_empty() {
            tracing::info!("Metal kernel settings: {}", changed.join(", "));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::METAL_KERNEL_SETTINGS;

    #[test]
    fn every_gguf_kernel_constant_reaches_llama_cpp() {
        for key in aqd_profile::KERNEL_CONSTANTS {
            let s = aqd_profile::schema::by_key(key).expect("kernel constant in schema");
            let bridged = METAL_KERNEL_SETTINGS.iter().any(|(k, _)| k == key);
            assert_eq!(s.engine == aqd_profile::Engine::Gguf, bridged, "{key}");
        }
    }
}
