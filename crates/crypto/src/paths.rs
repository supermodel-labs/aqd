//! Default on-disk layout for **aqd** (worker, profiles, credentials, models, LAN gateway) under `~/.aqd`.
//!
//! A gateway's own state (job database, signing identity) is not stored here.

use std::path::PathBuf;

pub const WORKER_DIR_NAME: &str = ".aqd";

/// aqd data directory: `$AQD_HOME`, else `$HOME/.aqd`.
pub fn worker_data_dir() -> PathBuf {
    if let Some(home) = std::env::var_os("AQD_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(home);
    }
    match std::env::var_os("HOME") {
        Some(home) => PathBuf::from(home).join(WORKER_DIR_NAME),
        None => PathBuf::from(WORKER_DIR_NAME),
    }
}

pub fn worker_models_dir() -> PathBuf {
    worker_data_dir().join("models")
}

pub fn worker_identity_path() -> PathBuf {
    worker_data_dir().join("worker.identity")
}
