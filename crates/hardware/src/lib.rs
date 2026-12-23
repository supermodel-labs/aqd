//! Host memory budget detection for aqd workers and planners.

#[cfg(any(target_os = "linux", target_os = "windows", test))]
mod parsers;
mod fingerprint;
mod survey;

pub use fingerprint::{machine_fingerprint, GpuInfo, MachineFingerprint};
pub use survey::{ensure_within_budget, log_memory_budget, MemoryBudget};
