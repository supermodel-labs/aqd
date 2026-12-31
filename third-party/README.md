# Third-party dependencies

## llama-cpp-sys-2 / llama-cpp-2 (patched)

Physical layer-split inference requires upstream GGUF shards **without** `output_norm`.
Stock llama.cpp requires that tensor and always applies final RMS norm before embedding export.

The Rust crates stay at `llama-cpp-sys-2@0.1.154` / `llama-cpp-2@0.1.154`. The C++ tree under `llama.cpp/` is ggml-org master `79c69f4` (2026-11-24), which includes `inkling2`, `inkling2_loop` (Inkling 2 Mini, including the NVFP4 loop-pass scale fix), and upstream `qwen4exp`. aqd then re-applies:

1. **`llama-graph.cpp`**: `build_norm` is a no-op when both weight tensors are absent (pre-norm boundary export).
2. **`llama.cpp/src/models/*.cpp`**: `output_norm.weight` is `TENSOR_NOT_REQUIRED` at load time.
3. **`build.rs`**: compile restored `wrapper_oai.cpp`; `-Wno-unused-function` on the OAI wrapper (upstream jinja headers; harmless noise).
4. **`qwen35.cpp` / `qwen35moe.cpp` / `qwen3next.cpp` / `qwen4exp.cpp`**: hybrid models read `aqd.layer_global_start` so physical layer shards keep correct SSM vs full-attention typing after block renumbering.
5. **OpenAI chat FFI**: `wrapper_oai.h` / `wrapper_oai.cpp` restored from llama-cpp-sys-2 0.1.146 (upstream deleted them in 0.1.147). `common_chat_msg_diff_to_json_oaicompat` is inlined because llama.cpp moved it into llama-server. The PEG grammar is an in-memory `llama_rs_peg_parser` handle (`ChatParser`), since this llama.cpp no longer serializes the arena to a string.
6. **`qwen4exp` residual handoff**: full-model `n_embd_out` stays `n_embd`. Physical upstream shards (no real `output` weight) set `n_embd_out` to `hc×n_embd`, skip `hc_head`, and export the wide residual. Downstream shards with `aqd.layer_global_start` set `n_embd_inp` to `hc×n_embd` and import that residual. The MTP graph sizes its hidden state as `hc×n_embd` on its own, so a full model can keep the mixed-stream width. The upstream export reshapes by the rows left after the output crop, so a batch with fewer outputs than tokens (the load warmup) does not abort.
7. **`llama-model-loader.cpp`**: mmap loads `pread` the file in 8 MiB chunks, then load tensors in file-offset order.
8. **`common/chat.cpp` / `common/peg-parser.cpp`**: a failed PEG parse keeps nodes from the matched prefix, returns that salvage, and otherwise returns the raw text. It does not throw.
9. **`llama-vocab.cpp`**: the `qwen4` pre-tokenizer (Qwen4 GGUFs) maps to `QWEN35` with `ignore_merges`, as in ggml-org master (this tree predates it).
10. **`qwen4exp` MTP** (from ggml-org master): `llama_hparams::n_embd_nextn()` (qwen4exp: `hc×n_embd`) sizes the h_nextn device buffer, the nextn output rows, the MTP context's state rows (`llama_batch_ext_select_n_embd_state`) and the draft-MTP row width (`llama_model_n_embd_nextn`); this tree sized them all `n_embd_out`, so the MTP head read 2048-wide rows into an 8192-wide input. `nextn.hnorm` is one RMSNorm over the whole hc-wide residual (SGLang `qwen4_exp_mtp`), not one per stream. The MTP graph also allocates the recurrent-state replay inputs it never reads, which `set_input_rep` writes.

`./scripts/vendor-llama-cpp.sh` rsyncs crates.io 0.1.154 first and **drops** the `79c69f4` tree plus items 6–10. Do not run it to refresh this pin.

`llama-cpp-2@0.1.154` is vendored with the matching `openai` module and `ChatTemplateResult` helpers restored from 0.1.146. It also adds `LlamaModel::n_pos_per_embd()` (4 for `mrope` / `imrope` models), which `EmbdBatch` uses to give every embedding row all its M-RoPE positions. Native MTP is `llama_cpp_2::speculative::MtpSpeculative` behind the `common` feature.

Regenerate after upgrading the crates.io version:

```bash
# fetch both 0.1.154 crates plus 0.1.146 (OpenAI sources)
./scripts/vendor-llama-cpp.sh
```

The workspace `[patch.crates-io]` in the root `Cargo.toml` redirects `llama-cpp-2` and `llama-cpp-sys-2` to these directories.
