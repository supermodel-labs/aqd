//! Golden parity helpers for split vs single-node inference.

use aqd_model_package::{plan_midpoint_shards, ModelPackageManifest};
use aqd_runtime_llama::{
    HandoffWireDtype, PrefillHandoff, FLAG_HAS_KV, FLAG_PREFILL_CHUNK, FLAG_PREFILL_FINAL,
};

#[test]
fn split_plan_covers_all_layers() {
    let json = include_str!("../../../tests/fixtures/model-package/qwen2.5-0.5b-instruct.json");
    let m = ModelPackageManifest::from_json_str(json).unwrap();
    let plan = plan_midpoint_shards(&m, "model.gguf");
    assert_eq!(plan.shards.len(), 2);
    assert_eq!(plan.shards[0].layer_start, 0);
    assert_eq!(plan.shards[1].layer_end, m.n_layers - 1);
}

#[test]
fn handoff_v2_roundtrip() {
    let h = PrefillHandoff {
        seq_len: 3,
        hidden_dim: 4,
        hiddens: (0..12).map(|i| i as f32).collect(),
        kv_state: vec![1, 2, 3],
        prompt_tokens: vec![42, 43],
        flags: FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL,
        chunk_start: 0,
        chunk_len: 3,
        wire_dtype: HandoffWireDtype::F32,
    };
    let bytes = h.encode();
    let back = PrefillHandoff::decode(&bytes).unwrap();
    assert_eq!(back.seq_len, h.seq_len);
    assert_eq!(back.hidden_dim, h.hidden_dim);
    assert_eq!(back.prompt_tokens, h.prompt_tokens);
    assert_eq!(back.flags & FLAG_PREFILL_FINAL, FLAG_PREFILL_FINAL);
    assert_eq!(back.hiddens, h.hiddens);
}

#[test]
fn handoff_logical_split_kv_roundtrip() {
    let h = PrefillHandoff {
        seq_len: 2,
        hidden_dim: 8,
        hiddens: vec![],
        kv_state: vec![9, 8, 7],
        prompt_tokens: vec![1, 2],
        flags: FLAG_HAS_KV,
        chunk_start: 0,
        chunk_len: 2,
        wire_dtype: HandoffWireDtype::F32,
    };
    let bytes = h.encode();
    let back = PrefillHandoff::decode(&bytes).unwrap();
    assert_eq!(back.kv_state, h.kv_state);
}

/// Requires `AQD_GGUF` pointing at a local model file.
/// Asserts a logical split (KV hand-off) produces identical token pieces to single-node prefill+decode.
#[test]
#[ignore = "requires local GGUF at AQD_GGUF"]
fn handoff_continuation_matches_single_node() {
    use aqd_proto::{ChatMessage, ReasoningOptions, ToolCallParams};
    use aqd_runtime_llama::{probe_gguf, RuntimeConfig, StageRuntime};
    use std::path::PathBuf;

    let path = std::env::var("AQD_GGUF").expect("AQD_GGUF");
    let probe = probe_gguf(PathBuf::from(&path).as_path(), None).unwrap();

    let rt = StageRuntime::new(RuntimeConfig {
        model_path: Some(path),
        model_id: None,
        n_ctx: 512,
        n_gpu_layers: 0,
        n_threads: Some(4),
        layer_start: 0,
        layer_end: u32::MAX,
        expert_start: None,
        expert_end: None,
        draft_model_path: None,
        speculative_n_draft: None,
        draft_n_ctx: None,
        draft_gpu_layers: None,
        kv_cache_dtype: aqd_model_package::DEFAULT_KV_CACHE_DTYPE,
        mtp_n_max: None,
    })
    .unwrap();

    assert_eq!(rt.hidden_dim(), probe.hidden_dim);

    let messages = vec![ChatMessage::user_text("Say hello in one sentence.")];

    let engine = rt.engine().expect("engine");
    let max_tokens = 16u32;
    let sampling = aqd_proto::SamplingParams {
        seed: Some(42),
        ..aqd_proto::SamplingParams::default()
    };
    let mut collected = Vec::new();
    engine
        .generate_pieces_with_options(
            &messages,
            max_tokens,
            &ReasoningOptions::default(),
            &ToolCallParams::default(),
            &sampling,
            None,
            None,
            4,
            None,
            Some(&mut collected),
            None,
            None,
            None,
            None,
        )
        .unwrap();
    let single: Vec<String> = collected
        .iter()
        .filter_map(|c| match c {
            aqd_proto::OutputChunk::Content(s) => Some(s.clone()),
            aqd_proto::OutputChunk::Reasoning(_) => None,
        })
        .collect();
    let handoff = engine
        .export_prefill_handoff(
            &messages,
            &ReasoningOptions::default(),
            &ToolCallParams::default(),
            None,
        )
        .unwrap();
    assert!(!handoff.prompt_tokens.is_empty());
    let split = engine.continue_from_handoff(&handoff, max_tokens).unwrap();
    assert_eq!(
        single, split,
        "handoff continuation must match single-node token stream"
    );
}

/// In-process physical split parity (two layer_slice GGUF paths + full model for tokenize baseline).
#[test]
#[ignore = "requires AQD_UPSTREAM_GGUF, AQD_DOWNSTREAM_GGUF, AQD_GGUF"]
fn physical_split_matches_single_node() {
    use aqd_proto::ChatMessage;
    use aqd_runtime_llama::{
        default_ctx_params, run_physical_split, LlamaEngine, LlamaEngineConfig, RuntimeConfig,
        StageRuntime,
    };
    use std::path::PathBuf;

    let upstream = std::env::var("AQD_UPSTREAM_GGUF").expect("AQD_UPSTREAM_GGUF");
    let downstream = std::env::var("AQD_DOWNSTREAM_GGUF").expect("AQD_DOWNSTREAM_GGUF");
    let full = std::env::var("AQD_GGUF").expect("AQD_GGUF");

    let messages = vec![ChatMessage::user_text("Say hello in one sentence.")];
    let max_tokens = 16u32;
    let n_ctx = 512u32;
    let n_threads = Some(4i32);

    let single = StageRuntime::new(RuntimeConfig {
        model_path: Some(full.clone()),
        model_id: None,
        n_ctx,
        n_gpu_layers: 0,
        n_threads,
        layer_start: 0,
        layer_end: u32::MAX,
        expert_start: None,
        expert_end: None,
        draft_model_path: None,
        speculative_n_draft: None,
        draft_n_ctx: None,
        draft_gpu_layers: None,
        kv_cache_dtype: aqd_model_package::DEFAULT_KV_CACHE_DTYPE,
        mtp_n_max: None,
    })
    .unwrap();
    // Greedy on both sides: the default sampler draws at temperature 0.8 from a fresh random seed, so two runs of
    // the same model disagree and the comparison would say nothing about the split.
    let greedy = aqd_proto::SamplingParams {
        temperature: 0.0,
        seed: Some(42),
        ..Default::default()
    };
    let single_pieces = single
        .engine()
        .unwrap()
        .generate_pieces_sampled(&messages, max_tokens, &greedy)
        .unwrap()
        .content_pieces();

    let up_cfg = LlamaEngineConfig {
        model_path: PathBuf::from(&upstream),
        model_id: "upstream".into(),
        n_ctx,
        n_gpu_layers: 0,
        n_threads,
        layer_start: 0,
        layer_end: u32::MAX,
        kv_cache_dtype: aqd_model_package::DEFAULT_KV_CACHE_DTYPE,
        mtp_n_max: None,
    };
    let down_cfg = LlamaEngineConfig {
        model_path: PathBuf::from(&downstream),
        model_id: "downstream".into(),
        n_ctx,
        n_gpu_layers: 0,
        n_threads,
        layer_start: 0,
        layer_end: u32::MAX,
        kv_cache_dtype: aqd_model_package::DEFAULT_KV_CACHE_DTYPE,
        mtp_n_max: None,
    };
    let up_engine = LlamaEngine::load(up_cfg).unwrap();
    let down_engine = LlamaEngine::load(down_cfg).unwrap();
    let ctx_params = default_ctx_params(n_ctx, n_threads);
    let ctx_params_down = default_ctx_params(n_ctx, n_threads);

    let split_pieces = run_physical_split(
        up_engine.model(),
        &up_engine.model_path,
        ctx_params,
        up_engine.layer_start(),
        up_engine.layer_end(),
        down_engine.model(),
        ctx_params_down,
        down_engine.layer_start(),
        down_engine.layer_end(),
        &messages,
        max_tokens,
        64,
        &greedy,
    )
    .unwrap();

    assert_eq!(single_pieces, split_pieces);
}

/// Decode token ids to text pieces (requires local downstream or full GGUF).
#[test]
#[ignore = "requires GGUF env var"]
fn print_qwen_token_pieces() {
    use encoding_rs::UTF_8;
    use llama_cpp_2::model::params::LlamaModelParams;
    use llama_cpp_2::model::LlamaModel;
    use llama_cpp_2::token::LlamaToken;
    use std::path::Path;

    let path = std::env::var("GGUF").expect("GGUF");
    let backend = llama_cpp_2::llama_backend::LlamaBackend::init().unwrap();
    let model =
        LlamaModel::load_from_file(&backend, Path::new(&path), &LlamaModelParams::default())
            .unwrap();
    let ids = [
        0i32, 220, 11, 13, 9707, 1084, 594, 264, 16656, 311, 3367, 498, 81581, 151645,
    ];
    for id in ids {
        let mut dec = UTF_8.new_decoder();
        let piece = model
            .token_to_piece(LlamaToken(id), &mut dec, true, None)
            .unwrap();
        println!(
            "token_id={id} eog={} piece={piece:?}",
            model.is_eog_token(LlamaToken(id))
        );
    }
}
