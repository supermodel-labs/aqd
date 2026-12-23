use std::path::Path;

use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;

/// Set `AQD_TEST_GGUF` to a GGUF path to check llama.cpp can map the architecture.
#[test]
fn vocab_only_load_optional_gguf() {
    let Ok(path) = std::env::var("AQD_TEST_GGUF") else {
        return;
    };
    let backend = LlamaBackend::init().expect("init llama backend");
    let params = LlamaModelParams::default().with_vocab_only(true);
    LlamaModel::load_from_file(&backend, Path::new(&path), &params)
        .unwrap_or_else(|err| panic!("vocab-only load {}: {err}", path));
}
