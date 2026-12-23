//! Identify the machine a tuning profile was measured on, on macOS, Linux and Windows.
//!
//! Hardware fields (GPUs, CPU, memory, chassis) decide whether two machines should perform alike. Versions (OS,
//! GPU driver) are recorded but never matched: a change there means "re-verify", not "different machine".
//!
//! A profile applies only on a machine with exactly the same hardware fields; versions are reported for
//! re-verifying. (Profiles picks the closest winner for a new machine with a query that sorts on these fields.)
//!
//! Platform is chosen at run time (no `cfg`), so every path compiles and its parsers are tested on any host.

use serde::{Deserialize, Serialize};
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct GpuInfo {
    /// e.g. "Apple M5 Pro", "NVIDIA GeForce RTX 4090", "AMD Radeon RX 7900 XTX"
    pub model: String,
    /// GPU memory; unified memory size on Apple silicon (0 when unknown).
    #[serde(default)]
    pub memory_bytes: u64,
    /// GPU core count where the vendor exposes it (Apple); binned variants of one chip differ here.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    /// Architecture family, e.g. "apple-m5", "nvidia-sm89", "amd-gfx11", "intel-xe2" (empty when unknown).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub architecture: String,
    /// Driver version; recorded, never matched.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub driver: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MachineFingerprint {
    /// "macos", "linux" or "windows"
    pub os: String,
    /// e.g. "26.5.2", "Ubuntu 24.04.1 LTS", "Microsoft Windows 11 Pro 10.0.26100"; recorded, never matched.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub os_version: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cpu: String,
    /// System memory.
    #[serde(default)]
    pub memory_bytes: u64,
    /// Mac model ("Mac17,9") or system vendor and product name.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub chassis: String,
    #[serde(default)]
    pub gpus: Vec<GpuInfo>,
}

impl MachineFingerprint {
    /// One-line description for logs and `aqd profile show`.
    pub fn summary(&self) -> String {
        let gpus = if self.gpus.is_empty() {
            "no GPU detected".to_string()
        } else {
            self.gpus
                .iter()
                .map(|g| {
                    let mut s = g.model.clone();
                    if let Some(c) = g.cores {
                        s.push_str(&format!(" {c}-core"));
                    }
                    if g.memory_bytes > 0 {
                        s.push_str(&format!(" {} GB", g.memory_bytes >> 30));
                    }
                    if !g.architecture.is_empty() {
                        s.push_str(&format!(" ({})", g.architecture));
                    }
                    s
                })
                .collect::<Vec<_>>()
                .join(" + ")
        };
        format!(
            "{gpus} | CPU {} | {} GB RAM | {} | {} {}",
            if self.cpu.is_empty() { "?" } else { &self.cpu },
            self.memory_bytes >> 30,
            if self.chassis.is_empty() { "?" } else { &self.chassis },
            self.os,
            self.os_version
        )
    }

    /// Versions (OS, GPU drivers) that differ from `other`, for "needs re-verifying" messages.
    pub fn version_changes(&self, other: &MachineFingerprint) -> Vec<String> {
        let mut out = Vec::new();
        if !self.os_version.is_empty() && self.os_version != other.os_version {
            out.push(format!("OS {} (now {})", self.os_version, other.os_version));
        }
        for (a, b) in self.gpus.iter().zip(&other.gpus) {
            if !a.driver.is_empty() && a.driver != b.driver {
                out.push(format!("{} driver {} (now {})", a.model, a.driver, b.driver));
            }
        }
        out
    }
}

impl MachineFingerprint {
    /// Same hardware: GPUs (model, cores, memory, architecture), CPU, system memory, chassis and OS family.
    /// Versions (OS, drivers) are not compared.
    pub fn same_hardware(&self, other: &MachineFingerprint) -> bool {
        self.os == other.os
            && self.cpu == other.cpu
            && self.memory_bytes == other.memory_bytes
            && self.chassis == other.chassis
            && self.gpus.len() == other.gpus.len()
            && self.gpus.iter().zip(&other.gpus).all(|(a, b)| {
                a.model == b.model
                    && a.cores == b.cores
                    && a.memory_bytes == b.memory_bytes
                    && a.architecture == b.architecture
            })
    }
}

/// Fingerprint of this machine. Fields that cannot be read are left empty. Memory sizes are rounded to the nearest
/// GiB: raw readings drift slightly with kernel, firmware or driver versions on the same hardware.
pub fn machine_fingerprint() -> MachineFingerprint {
    let mut f = match std::env::consts::OS {
        "macos" => macos(),
        "linux" => linux(),
        "windows" => windows(),
        other => MachineFingerprint { os: other.to_string(), ..Default::default() },
    };
    f.memory_bytes = round_gib(f.memory_bytes);
    for g in &mut f.gpus {
        g.memory_bytes = round_gib(g.memory_bytes);
    }
    f
}

pub(crate) fn round_gib(bytes: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    (bytes + GIB / 2) / GIB * GIB
}

fn run(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!s.is_empty()).then_some(s)
}

// ---------- macOS ----------

fn macos() -> MachineFingerprint {
    let sysctl = |name: &str| run("sysctl", &["-n", name]);
    let chip = sysctl("machdep.cpu.brand_string").unwrap_or_default();
    let memory_bytes = sysctl("hw.memsize").and_then(|v| v.parse().ok()).unwrap_or(0);
    let cores = run("ioreg", &["-rd1", "-c", "AGXAccelerator"]).and_then(|s| parse_gpu_core_count(&s));
    let gpus = if chip.starts_with("Apple") {
        vec![GpuInfo {
            model: chip.clone(),
            memory_bytes, // unified memory
            cores,
            architecture: apple_architecture(&chip),
            driver: String::new(),
        }]
    } else {
        Vec::new()
    };
    MachineFingerprint {
        os: "macos".into(),
        os_version: sysctl("kern.osproductversion").unwrap_or_default(),
        cpu: chip,
        memory_bytes,
        chassis: sysctl("hw.model").unwrap_or_default(),
        gpus,
    }
}

/// Reads `"gpu-core-count" = N` from `ioreg -rd1 -c AGXAccelerator` output.
pub(crate) fn parse_gpu_core_count(ioreg: &str) -> Option<u32> {
    let at = ioreg.find("\"gpu-core-count\"")?;
    let rest = &ioreg[at..];
    let eq = rest.find('=')?;
    rest[eq + 1..].trim_start().split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// "Apple M5 Pro" -> "apple-m5".
pub(crate) fn apple_architecture(chip: &str) -> String {
    chip.split_whitespace()
        .find(|w| w.len() >= 2 && w.starts_with('M') && w[1..].chars().all(|c| c.is_ascii_digit()))
        .map(|m| format!("apple-{}", m.to_ascii_lowercase()))
        .unwrap_or_default()
}

// ---------- Linux ----------

fn linux() -> MachineFingerprint {
    let read = |p: &str| std::fs::read_to_string(p).unwrap_or_default();
    let cpu = read("/proc/cpuinfo")
        .lines()
        .find_map(|l| l.strip_prefix("model name").and_then(|r| r.split_once(':')).map(|(_, v)| v.trim().to_string()))
        .unwrap_or_default();
    let memory_bytes = parse_meminfo_total(&read("/proc/meminfo"));
    let chassis = [read("/sys/class/dmi/id/sys_vendor"), read("/sys/class/dmi/id/product_name")]
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ");
    let os_version = read("/etc/os-release")
        .lines()
        .find_map(|l| l.strip_prefix("PRETTY_NAME=").map(|v| v.trim_matches('"').to_string()))
        .unwrap_or_default();
    let mut gpus = nvidia_gpus();
    if gpus.is_empty() {
        gpus = run("rocm-smi", &["--showproductname", "--showmeminfo", "vram", "--json"])
            .map(|s| parse_rocm_json(&s))
            .unwrap_or_default();
    }
    if gpus.is_empty() {
        gpus = run("lspci", &["-mm"]).map(|s| parse_lspci(&s)).unwrap_or_default();
    }
    MachineFingerprint { os: "linux".into(), os_version, cpu, memory_bytes, chassis, gpus }
}

pub(crate) fn parse_meminfo_total(meminfo: &str) -> u64 {
    meminfo
        .lines()
        .find_map(|l| l.strip_prefix("MemTotal:"))
        .and_then(|r| r.split_whitespace().next())
        .and_then(|kb| kb.parse::<u64>().ok())
        .map(|kb| kb * 1024)
        .unwrap_or(0)
}

fn nvidia_gpus() -> Vec<GpuInfo> {
    run(
        "nvidia-smi",
        &["--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader,nounits"],
    )
    .map(|s| parse_nvidia_csv(&s))
    .unwrap_or_default()
}

/// `name, memory MiB, driver, compute capability` per line -> GPUs ("nvidia-sm89" from "8.9").
pub(crate) fn parse_nvidia_csv(csv: &str) -> Vec<GpuInfo> {
    csv.lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            if f.len() < 4 || f[0].is_empty() {
                return None;
            }
            let cap: String = f[3].chars().filter(|c| c.is_ascii_digit()).collect();
            Some(GpuInfo {
                model: f[0].to_string(),
                memory_bytes: f[1].parse::<u64>().map(|mib| mib << 20).unwrap_or(0),
                cores: None,
                architecture: if cap.is_empty() { String::new() } else { format!("nvidia-sm{cap}") },
                driver: f[2].to_string(),
            })
        })
        .collect()
}

/// `rocm-smi --showproductname --showmeminfo vram --json`: one object per card. Field names vary between ROCm
/// releases, so match them loosely. Architecture "amd-gfx11" from "gfx1100" (family = all but the last two digits).
pub(crate) fn parse_rocm_json(json: &str) -> Vec<GpuInfo> {
    let Ok(serde_json::Value::Object(cards)) = serde_json::from_str::<serde_json::Value>(json) else {
        return Vec::new();
    };
    let field = |card: &serde_json::Map<String, serde_json::Value>, needles: &[&str]| -> String {
        card.iter()
            .find(|(k, _)| needles.iter().any(|n| k.to_ascii_lowercase().contains(n)))
            .and_then(|(_, v)| v.as_str().map(str::to_string).or_else(|| v.as_u64().map(|n| n.to_string())))
            .unwrap_or_default()
    };
    cards
        .iter()
        .filter(|(k, _)| k.starts_with("card"))
        .filter_map(|(_, v)| v.as_object())
        .map(|card| {
            let gfx = field(card, &["gfx version", "gfx_version"]);
            let digits: String = gfx.trim_start_matches("gfx").chars().filter(|c| c.is_ascii_alphanumeric()).collect();
            let family = if digits.len() > 2 { &digits[..digits.len() - 2] } else { "" };
            let mut model = field(card, &["card series", "card_series"]);
            if model.is_empty() {
                model = field(card, &["card sku", "card model", "device name"]);
            }
            GpuInfo {
                model,
                memory_bytes: field(card, &["vram total memory"]).parse().unwrap_or(0),
                cores: None,
                architecture: if family.is_empty() { String::new() } else { format!("amd-gfx{family}") },
                driver: String::new(),
            }
        })
        .filter(|g| !g.model.is_empty())
        .collect()
}

/// `lspci -mm` fallback: display controllers only, no memory or architecture (Intel gets a name-based guess).
pub(crate) fn parse_lspci(out: &str) -> Vec<GpuInfo> {
    out.lines()
        .filter(|l| l.contains("\"VGA compatible controller\"") || l.contains("\"3D controller\""))
        .filter_map(|l| {
            let q: Vec<&str> = l.split('"').collect();
            // slot "class" "vendor" "device" ...: quoted fields sit at odd indices
            let (vendor, device) = (q.get(3)?, q.get(5)?);
            let model = format!("{vendor} {device}");
            Some(GpuInfo { architecture: intel_architecture(&model), model, ..Default::default() })
        })
        .collect()
}

/// Name-based Intel GPU family guess: Arc B-series / Lunar Lake 1x0V = Xe2, Arc A-series = Xe-HPG.
pub(crate) fn intel_architecture(model: &str) -> String {
    let m = model.to_ascii_lowercase();
    if !m.contains("intel") {
        return String::new();
    }
    let has = |pat: &str| m.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w.starts_with(pat) && w.len() >= 4);
    if has("b5") || has("b7") || m.contains("140v") || m.contains("130v") {
        "intel-xe2".into()
    } else if has("a3") || has("a5") || has("a7") {
        "intel-xe-hpg".into()
    } else {
        String::new()
    }
}

// ---------- Windows ----------

const WINDOWS_QUERY: &str = "$p=Get-CimInstance Win32_Processor; $c=Get-CimInstance Win32_ComputerSystem; \
$o=Get-CimInstance Win32_OperatingSystem; $v=Get-CimInstance Win32_VideoController; \
@{cpu=$p[0].Name; mem=$c.TotalPhysicalMemory; chassis=\"$($c.Manufacturer) $($c.Model)\"; \
os=\"$($o.Caption) $($o.Version)\"; gpus=@($v | ForEach-Object { @{name=$_.Name; ram=$_.AdapterRAM; \
driver=$_.DriverVersion} })} | ConvertTo-Json -Depth 3 -Compress";

fn windows() -> MachineFingerprint {
    let mut f = run("powershell", &["-NoProfile", "-NonInteractive", "-Command", WINDOWS_QUERY])
        .map(|s| parse_windows_json(&s))
        .unwrap_or_else(|| MachineFingerprint { os: "windows".into(), ..Default::default() });
    // nvidia-smi gives exact VRAM and architecture; Win32_VideoController caps AdapterRAM at 4 GB.
    let nvidia = nvidia_gpus();
    if !nvidia.is_empty() {
        f.gpus.retain(|g| !g.model.to_ascii_lowercase().contains("nvidia"));
        f.gpus.extend(nvidia);
    }
    f
}

pub(crate) fn parse_windows_json(json: &str) -> MachineFingerprint {
    let v: serde_json::Value = serde_json::from_str(json).unwrap_or_default();
    let s = |key: &str| v[key].as_str().unwrap_or_default().trim().to_string();
    let gpus = match &v["gpus"] {
        serde_json::Value::Array(a) => a.clone(),
        serde_json::Value::Object(_) => vec![v["gpus"].clone()], // a single GPU serialises as an object
        _ => Vec::new(),
    };
    MachineFingerprint {
        os: "windows".into(),
        os_version: s("os"),
        cpu: s("cpu"),
        memory_bytes: v["mem"].as_u64().unwrap_or(0),
        chassis: s("chassis"),
        gpus: gpus
            .iter()
            .filter_map(|g| {
                let model = g["name"].as_str()?.trim().to_string();
                Some(GpuInfo {
                    architecture: intel_architecture(&model),
                    memory_bytes: g["ram"].as_u64().unwrap_or(0),
                    driver: g["driver"].as_str().unwrap_or_default().to_string(),
                    cores: None,
                    model,
                })
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mac(chip: &str, cores: u32, mem_gb: u64, chassis: &str) -> MachineFingerprint {
        MachineFingerprint {
            os: "macos".into(),
            os_version: "26.5.2".into(),
            cpu: chip.into(),
            memory_bytes: mem_gb << 30,
            chassis: chassis.into(),
            gpus: vec![GpuInfo {
                model: chip.into(),
                memory_bytes: mem_gb << 30,
                cores: Some(cores),
                architecture: apple_architecture(chip),
                driver: String::new(),
            }],
        }
    }

    #[test]
    fn same_hardware_ignores_versions_only() {
        let here = mac("Apple M5 Pro", 20, 64, "Mac17,9");
        assert!(here.same_hardware(&here));
        let mut newer_os = here.clone();
        newer_os.os_version = "26.6".into();
        assert!(newer_os.same_hardware(&here));
        assert_eq!(here.version_changes(&newer_os), vec!["OS 26.5.2 (now 26.6)".to_string()]);
        for other in [
            mac("Apple M5 Pro", 16, 64, "Mac17,9"),
            mac("Apple M5 Pro", 20, 48, "Mac17,9"),
            mac("Apple M5 Pro", 20, 64, "Mac17,8"),
            mac("Apple M5 Max", 40, 64, "Mac17,9"),
        ] {
            assert!(!other.same_hardware(&here), "{}", other.summary());
        }
    }

    #[test]
    fn memory_rounds_to_the_nearest_gib() {
        assert_eq!(round_gib(64 << 30), 64 << 30);
        assert_eq!(round_gib((64 << 30) - 200 * (1 << 20)), 64 << 30); // Linux MemTotal a bit under 64 GiB
        assert_eq!(round_gib((24564u64 << 20)), 24 << 30); // NVIDIA 24 GB card reports 24564 MiB
        assert_eq!(round_gib(0), 0);
    }

    #[test]
    fn parses_mac_and_linux_sources() {
        assert_eq!(parse_gpu_core_count("  | |   \"gpu-core-count\" = 20\n"), Some(20));
        assert_eq!(apple_architecture("Apple M5 Pro"), "apple-m5");
        assert_eq!(apple_architecture("Apple M10 Max"), "apple-m10");
        assert_eq!(parse_meminfo_total("MemTotal:       65536000 kB\nMemFree: 1 kB\n"), 65_536_000 * 1024);
    }

    #[test]
    fn parses_nvidia_smi() {
        let g = parse_nvidia_csv("NVIDIA GeForce RTX 4090, 24564, 560.35.03, 8.9\nNVIDIA H100 80GB HBM3, 81559, 550.54, 9.0\n");
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].model, "NVIDIA GeForce RTX 4090");
        assert_eq!(g[0].memory_bytes, 24564 << 20);
        assert_eq!(g[0].architecture, "nvidia-sm89");
        assert_eq!(g[1].architecture, "nvidia-sm90");
        assert_eq!(g[0].driver, "560.35.03");
    }

    #[test]
    fn parses_rocm_smi_json() {
        let j = r#"{"card0": {"Card Series": "Radeon RX 7900 XTX", "GFX Version": "gfx1100",
                    "VRAM Total Memory (B)": "25753026560"}, "system": {"Driver version": "6.8"}}"#;
        let g = parse_rocm_json(j);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].model, "Radeon RX 7900 XTX");
        assert_eq!(g[0].architecture, "amd-gfx11");
        assert_eq!(g[0].memory_bytes, 25_753_026_560);
    }

    #[test]
    fn parses_lspci_and_intel_names() {
        let out = "00:02.0 \"VGA compatible controller\" \"Intel Corporation\" \"Battlemage G21 [Arc B580]\" -r00 \"\" \"\"\n\
                   01:00.0 \"Audio device\" \"Intel Corporation\" \"Device 1234\" \"\" \"\"\n";
        let g = parse_lspci(out);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].model, "Intel Corporation Battlemage G21 [Arc B580]");
        assert_eq!(g[0].architecture, "intel-xe2");
        assert_eq!(intel_architecture("Intel(R) Arc(TM) A770 Graphics"), "intel-xe-hpg");
        assert_eq!(intel_architecture("NVIDIA GeForce RTX 4090"), "");
    }

    #[test]
    fn parses_windows_cim_json() {
        let one = r#"{"cpu":"AMD Ryzen 9 7950X 16-Core Processor","mem":68719476736,"chassis":"ASUS ROG",
                      "os":"Microsoft Windows 11 Pro 10.0.26100","gpus":{"name":"Intel(R) Arc(TM) B580 Graphics",
                      "ram":4293918720,"driver":"32.0.101.6083"}}"#;
        let f = parse_windows_json(one);
        assert_eq!(f.cpu, "AMD Ryzen 9 7950X 16-Core Processor");
        assert_eq!(f.memory_bytes, 68_719_476_736);
        assert_eq!(f.gpus.len(), 1);
        assert_eq!(f.gpus[0].architecture, "intel-xe2");
    }

    #[test]
    fn reads_this_machine() {
        let f = machine_fingerprint();
        assert_eq!(f.os, std::env::consts::OS);
        if f.os == "macos" {
            assert!(!f.cpu.is_empty());
            assert!(f.memory_bytes > 0);
            assert_eq!(f.gpus.len(), 1);
        }
    }
}
