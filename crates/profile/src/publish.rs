//! Wire types for the profiles endpoints (`/api/v1/profiles/runs` and `/match`).

use aqd_hardware::MachineFingerprint;
use serde::{Deserialize, Serialize};

/// Ask for the closest winner for this machine and package.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchRequest {
    pub package: String,
    pub engine: String,
    #[serde(default)]
    pub weights_sha256: String,
    pub aqd_build: String,
    pub machine: MachineFingerprint,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchResponse {
    /// How much of the fingerprint the winner shares, best first: "exact", "chassis", "memory", "cpu",
    /// "architecture".
    pub level: String,
    pub c1_tok_s: f64,
    /// The winner's profile file (TOML), measured on the winner's machine.
    pub profile: String,
}

/// Publish a verify or tune run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRequest {
    /// "verify" or "tune".
    pub kind: String,
    /// The profile file (TOML) as the run left it, `[last_verify]` holding the result and measurements.
    pub profile: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunResponse {
    pub run_id: i64,
    /// True when this run is now the winner for its fingerprint.
    pub winner: bool,
    /// Invalid settings dropped from the stored profile (one note each). Empty when the publisher already dropped
    /// them, as aqd does.
    #[serde(default)]
    pub ignored: Vec<String>,
}
