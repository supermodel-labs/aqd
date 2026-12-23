//! Detect usable model memory for planning and load guards.
//!
//! On macOS unified memory, uses Metal `recommendedMaxWorkingSetSize` so we do
//! not exceed the OS-recommended GPU working set (avoids OOM kills).
//! On Linux/Windows discrete GPUs, uses VRAM only.
//! ROCm unified APUs still use the GTT/system-RAM pool. Without a detectable
//! GPU, uses 90% of system RAM.

#[cfg(any(target_os = "linux", target_os = "windows"))]
use crate::parsers;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct HardwareSurvey {
    vram_bytes: u64,
    is_unified_memory: bool,
}

fn survey() -> HardwareSurvey {
    detect_survey()
}

fn apply_max_vram_cap(detected_bytes: u64, max_vram_gb: Option<f64>) -> u64 {
    let Some(cap_gb) = max_vram_gb else {
        return detected_bytes;
    };
    let cap_bytes = (cap_gb * 1e9) as u64;
    detected_bytes.min(cap_bytes)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryBudget {
    pub detected_bytes: u64,
    pub effective_bytes: u64,
    pub max_vram_gb: Option<f64>,
}

impl MemoryBudget {
    pub fn from_max_vram_gb(max_vram_gb: Option<f64>) -> Self {
        let detected_bytes = survey().vram_bytes;
        let effective_bytes = apply_max_vram_cap(detected_bytes, max_vram_gb);
        Self {
            detected_bytes,
            effective_bytes,
            max_vram_gb,
        }
    }

    pub fn detected_gb(&self) -> f64 {
        self.detected_bytes as f64 / 1e9
    }

    pub fn effective_gb(&self) -> f64 {
        self.effective_bytes as f64 / 1e9
    }
}

/// Log the resolved memory budget at worker startup.
pub fn log_memory_budget(budget: &MemoryBudget) {
    match budget.max_vram_gb {
        Some(max_gb) if ((max_gb * 1e9) as u64) < budget.detected_bytes => {
            tracing::info!(
                detected_gb = budget.detected_gb(),
                effective_gb = budget.effective_gb(),
                max_vram_gb = max_gb,
                "memory budget (capped by --max-vram)"
            );
        }
        Some(max_gb) => {
            tracing::info!(
                detected_gb = budget.detected_gb(),
                max_vram_gb = max_gb,
                "--max-vram has no effect (cap >= detected memory)"
            );
        }
        None => {
            tracing::info!(
                detected_gb = budget.detected_gb(),
                effective_gb = budget.effective_gb(),
                "memory budget"
            );
        }
    }
}

/// Refuse loads that exceed the effective memory budget.
pub fn ensure_within_budget(required_bytes: u64, budget: &MemoryBudget) -> Result<(), String> {
    if budget.effective_bytes == 0 {
        return Err(
            "could not detect usable memory on this worker; set --max-vram <GB> if detection failed"
                .into(),
        );
    }
    if required_bytes > budget.effective_bytes {
        let required_gb = required_bytes as f64 / 1e9;
        let effective_gb = budget.effective_gb();
        let detected_gb = budget.detected_gb();
        let cap_hint = budget
            .max_vram_gb
            .map(|g| format!(" (--max-vram {g})"))
            .unwrap_or_default();
        return Err(format!(
            "estimated load needs ~{required_gb:.1} GB but memory budget is ~{effective_gb:.1} GB \
             (detected ~{detected_gb:.1} GB{cap_hint}); use a smaller model, lower --ctx, or split across workers"
        ));
    }
    Ok(())
}

fn detect_survey() -> HardwareSurvey {
    #[cfg(target_os = "macos")]
    return detect_macos();
    #[cfg(target_os = "linux")]
    return detect_linux();
    #[cfg(target_os = "windows")]
    return detect_windows();
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    HardwareSurvey::default()
}

#[cfg(target_os = "macos")]
fn detect_macos() -> HardwareSurvey {
    if let Some(bytes) = query_metal_recommended_working_set_bytes() {
        return HardwareSurvey {
            vram_bytes: bytes,
            is_unified_memory: true,
        };
    }
    let ram = read_system_ram_bytes();
    HardwareSurvey {
        vram_bytes: (ram as f64 * 0.75) as u64,
        is_unified_memory: true,
    }
}

#[cfg(target_os = "macos")]
fn query_metal_recommended_working_set_bytes() -> Option<u64> {
    use std::ffi::{c_char, c_void};

    #[link(name = "Metal", kind = "framework")]
    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> *mut c_void;
    }

    #[link(name = "objc")]
    unsafe extern "C" {
        fn sel_registerName(name: *const c_char) -> *mut c_void;
        fn objc_msgSend(receiver: *mut c_void, selector: *mut c_void, ...) -> usize;
    }

    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            return None;
        }
        let selector = c"recommendedMaxWorkingSetSize";
        let selector = sel_registerName(selector.as_ptr());
        if selector.is_null() {
            return None;
        }
        let bytes = objc_msgSend(device, selector) as u64;
        (bytes > 0).then_some(bytes)
    }
}

#[cfg(target_os = "linux")]
fn read_system_ram_bytes() -> u64 {
    (|| -> Option<u64> {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        for line in meminfo.lines() {
            if line.starts_with("MemTotal:") {
                let kb = line.split_whitespace().nth(1)?.parse::<u64>().ok()?;
                return Some(kb * 1024);
            }
        }
        None
    })()
    .unwrap_or(0)
}

#[cfg(target_os = "linux")]
fn detect_linux() -> HardwareSurvey {
    let system_ram = read_system_ram_bytes();

    // Discrete NVIDIA GPU: VRAM only (interactive path).
    if let Some(vram) = detect_nvidia_vram() {
        return HardwareSurvey {
            vram_bytes: vram,
            is_unified_memory: false,
        };
    }

    if let Some((vram, unified)) = detect_rocm_vram(system_ram) {
        return HardwareSurvey {
            vram_bytes: vram,
            is_unified_memory: unified,
        };
    }

    if system_ram > 0 {
        return HardwareSurvey {
            vram_bytes: (system_ram as f64 * 0.90) as u64,
            is_unified_memory: false,
        };
    }

    HardwareSurvey::default()
}

/// Run `nvidia-smi` with the given args, suppressing the console window on Windows.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn run_nvidia_smi(args: &[&str]) -> Option<std::process::Output> {
    let mut cmd = std::process::Command::new("nvidia-smi");
    cmd.args(args);
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        // CREATE_NO_WINDOW: avoid flashing a console window from the GUI app.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.output().ok()
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn detect_nvidia_vram() -> Option<u64> {
    let out = run_nvidia_smi(&[
        "--query-gpu=memory.total,memory.reserved",
        "--format=csv,noheader,nounits",
    ])?;
    if !out.status.success() {
        return try_nvidia_vram_totals_only();
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let parsed = parsers::parse_nvidia_gpu_memory_and_reserved(&s);
    if parsed.is_empty() {
        return try_nvidia_vram_totals_only();
    }
    let total: u64 = parsed.iter().map(|(total, _)| *total).sum();
    (total > 0).then_some(total)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
fn try_nvidia_vram_totals_only() -> Option<u64> {
    let out = run_nvidia_smi(&["--query-gpu=memory.total", "--format=csv,noheader,nounits"])?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let total: u64 = s
        .lines()
        .filter_map(|line| {
            let mib = line.trim().parse::<u64>().ok()?;
            Some(mib * 1024 * 1024)
        })
        .sum();
    (total > 0).then_some(total)
}

#[cfg(target_os = "linux")]
fn detect_rocm_vram(system_ram: u64) -> Option<(u64, bool)> {
    let out = std::process::Command::new("rocm-smi")
        .args(["--showmeminfo", "vram", "--csv"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?;
    let parsed = parsers::parse_rocm_gpu_memory_and_used(&s);
    let vrams: Vec<u64> = parsed.iter().map(|(total, _)| *total).collect();
    if vrams.is_empty() {
        return None;
    }

    let gtt_totals = std::process::Command::new("rocm-smi")
        .args(["--showmeminfo", "gtt", "--csv"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .and_then(|out| String::from_utf8(out.stdout).ok())
        .map(|stdout| {
            parsers::parse_rocm_gpu_memory_and_used(&stdout)
                .into_iter()
                .map(|(total, _)| total)
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();

    if let Some(usable) = parsers::rocm_unified_memory_usable_bytes(&vrams, &gtt_totals, system_ram)
    {
        return Some((usable, true));
    }

    // Discrete ROCm GPU: VRAM only (same policy as NVIDIA / Windows).
    let vram: u64 = vrams.iter().sum();
    Some((vram, false))
}

#[cfg(target_os = "macos")]
fn read_system_ram_bytes() -> u64 {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok();
    if let Some(out) = out {
        if out.status.success() {
            if let Ok(s) = String::from_utf8(out.stdout) {
                if let Ok(bytes) = s.trim().parse::<u64>() {
                    return bytes;
                }
            }
        }
    }
    0
}

#[cfg(target_os = "windows")]
fn detect_windows() -> HardwareSurvey {
    let system_ram = read_system_ram_bytes();

    // Discrete NVIDIA GPU: VRAM only (interactive path).
    if let Some(vram) = detect_nvidia_vram() {
        return HardwareSurvey {
            vram_bytes: vram,
            is_unified_memory: false,
        };
    }

    if system_ram > 0 {
        return HardwareSurvey {
            vram_bytes: (system_ram as f64 * 0.90) as u64,
            is_unified_memory: false,
        };
    }

    HardwareSurvey::default()
}

#[cfg(target_os = "windows")]
fn read_system_ram_bytes() -> u64 {
    // Layout must match the Win32 MEMORYSTATUSEX; most fields are written by the
    // OS but never read here, so silence dead_code for the unread members.
    #[repr(C)]
    #[allow(dead_code)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    unsafe {
        let mut status = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        if GlobalMemoryStatusEx(&mut status) != 0 {
            status.ull_total_phys
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_only_lowers() {
        let detected = 32_000_000_000;
        assert_eq!(apply_max_vram_cap(detected, None), detected);
        assert_eq!(apply_max_vram_cap(detected, Some(8.0)), 8_000_000_000);
        assert_eq!(apply_max_vram_cap(detected, Some(64.0)), detected);
    }

    #[test]
    fn ensure_within_budget_rejects_overflow() {
        let budget = MemoryBudget {
            detected_bytes: 8_000_000_000,
            effective_bytes: 8_000_000_000,
            max_vram_gb: None,
        };
        assert!(ensure_within_budget(4_000_000_000, &budget).is_ok());
        assert!(ensure_within_budget(9_000_000_000, &budget).is_err());
    }
}
