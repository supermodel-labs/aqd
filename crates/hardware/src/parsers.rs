//! Parsers for GPU inventory CLI output.

#[cfg(any(target_os = "linux", target_os = "windows", test))]
pub(crate) fn parse_nvidia_gpu_memory_and_reserved(output: &str) -> Vec<(u64, Option<u64>)> {
    output
        .lines()
        .filter_map(|line| {
            let mut parts = line.split(',').map(str::trim);
            let total_mib = parts.next()?.parse::<u64>().ok()?;
            let reserved_mib = parts.next().and_then(|value| value.parse::<u64>().ok());
            Some((
                total_mib * 1024 * 1024,
                reserved_mib.map(|mib| mib * 1024 * 1024),
            ))
        })
        .collect()
}

#[cfg(target_os = "linux")]
pub(crate) fn parse_rocm_gpu_memory_and_used(output: &str) -> Vec<(u64, Option<u64>)> {
    let mut rows = output.lines();
    let _header = rows.find(|line| {
        let lower = line.to_ascii_lowercase();
        lower.contains("total") && lower.contains("memory")
    });

    rows.filter_map(|line| {
        let mut columns = line.split(',').map(str::trim);
        let _device = columns.next()?;
        let total = columns.next()?.parse::<u64>().ok()?;
        let used = columns.next().and_then(|value| value.parse::<u64>().ok());
        Some((total, used))
    })
    .collect()
}

#[cfg(target_os = "linux")]
const ROCM_UNIFIED_VRAM_MAX_BYTES: u64 = 2 * 1024 * 1024 * 1024;
#[cfg(target_os = "linux")]
const ROCM_UNIFIED_MIN_GTT_BYTES: u64 = 8 * 1024 * 1024 * 1024;

#[cfg(target_os = "linux")]
pub(crate) fn rocm_unified_memory_usable_bytes(
    vram_totals: &[u64],
    gtt_totals: &[u64],
    system_ram: u64,
) -> Option<u64> {
    if vram_totals.len() != 1 || gtt_totals.len() != 1 {
        return None;
    }
    let vram = vram_totals[0];
    let gtt = gtt_totals[0];
    if vram == 0
        || vram > ROCM_UNIFIED_VRAM_MAX_BYTES
        || gtt < ROCM_UNIFIED_MIN_GTT_BYTES
        || gtt < vram.saturating_mul(8)
    {
        return None;
    }

    let unified_total = if system_ram > 0 {
        gtt.min(system_ram)
    } else {
        gtt
    };
    Some((unified_total as f64 * 0.90) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_memory_csv() {
        let rows = parse_nvidia_gpu_memory_and_reserved("24576, 512\n");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, 24576 * 1024 * 1024);
        assert_eq!(rows[0].1, Some(512 * 1024 * 1024));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rocm_memory_csv() {
        let csv = "Device,Total Memory (B),Used Memory (B)\n0,2147483648,0\n";
        let rows = parse_rocm_gpu_memory_and_used(csv);
        assert_eq!(rows, vec![(2_147_483_648, Some(0))]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn rocm_unified_apu_budget() {
        let usable = rocm_unified_memory_usable_bytes(
            &[512 * 1024 * 1024],
            &[32 * 1024 * 1024 * 1024],
            64 * 1024 * 1024 * 1024,
        );
        let expected = ((32_u64 * 1024 * 1024 * 1024) as f64 * 0.90) as u64;
        assert_eq!(usable, Some(expected));
    }
}
