//! Process-wide llama.cpp backend (must be initialized once).

use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result};
use llama_cpp_2::llama_backend::LlamaBackend;

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();
static INIT: Mutex<()> = Mutex::new(());

pub fn shared_backend() -> Result<&'static LlamaBackend> {
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    let _guard = INIT.lock().expect("backend init mutex");
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    let backend = LlamaBackend::init().context("init llama backend")?;
    let _ = BACKEND.set(backend);
    Ok(BACKEND.get().expect("backend set"))
}
