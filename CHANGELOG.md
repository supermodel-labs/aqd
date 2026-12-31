# Changelog

All notable changes to aqd are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Add a line under **[Unreleased]** in the same pull request as the change. When releasing, rename `[Unreleased]` to `## [x.y.z] - YYYY-MM-DD` and add a fresh empty `[Unreleased]` above it.

## [Unreleased]

### Fixed

- GGUF splits of Llama, Qwen3 (dense) and Inkling-2-Mini answer correctly. Their upstream stage sent stale data downstream: the batched split stage reads each token's boundary row as the graph's nextn hidden state, which those graphs never set. They set it now, and the batched stage checks at startup that the model's graph produces it, falling back to one context per job when it doesn't.
- A split stage reads the GGUF tensor index past tensor types the reader doesn't know (Inkling-2-Mini's MXFP4 experts failed every split job with "Unknown GGUF tensor type: 40").
- MLX splits of Gemma 4 (Gemma-4-26B-A4B) run. The first stage failed every job with "model has no embedding layer": the engine didn't find Gemma 4's text model under `Model.model.language_model`. The split stages now run it as the whole model does: scaled embeddings, a sliding-window or full-attention mask per layer, and the final logit softcap. Split output matches the full model's exactly. `mlx_split.py` refuses to cut the small Gemma 4 models (per-layer inputs, KV-shared layers), which can't be split.
- `mlx_split.py` reports each layer's KV cache size (`kv_elems_per_layer`) from `layer_types` and each kind's head geometry, as `gguf-shard` does for GGUF. Gemma 4 MLX packages had counted only the full-attention layers, at the sliding layers' head size: 40,960 bytes per token of context instead of 225,280.
- GGUF split stages of M-RoPE models (Qwen3.5 family, Qwen3.8-Flash-Next / `qwen4exp`) now decode exactly like the whole model. The downstream stage injected boundary rows with one position each, but llama.cpp reads all four M-RoPE sections for an embedding row and took sections 1–3 from past the allocation, so full-attention layers rotated by garbage positions and greedy output drifted from the full model, differently from run to run.
- MLX 4-bit conversion of Qwen3.8-Flash-Next quantizes its PLE n-gram tables (at group size 32). They are 160 wide, which the 4-bit group size (64) does not divide, so mlx-lm left them in bf16 and the "4-bit" package came out at 161 GB, over half of it in those tables. The pinned mlx-lm fork now has `quant_group_size_fallback`, which `qwen4_exp` sets.
- MLX split serving returns tool calls. Stage 1 now gets the request's tools and splits tool-call markup out of each round's text, as a single-machine MLX worker does, so a call comes back as `tool_calls` (finish reason `tool_calls`) instead of raw `<tool_call>` text in `content`.
- MLX split serving honours `enable_thinking` and separates the reasoning. Stage 0 rendered the prompt without the request's reasoning options, so a split model answered without thinking; and stage 1, which never renders the prompt, assumed a reply opens a think block only for Inkling. Stage 0 now renders with them, and stage 1 reads an open think block from the prompt's ids, as a single-machine worker does.

## [0.4.2] - 2026-12-29

### Changed

- `mlx_convert.py` writes the checkpoint's MTP head into the MLX package (`mtp.safetensors`) for GLM-4.x, the Qwen3.5 family and Qwen4, which `mlx_lm.convert` drops. `mlx_mtp.py` adds one to a package converted earlier.

### Removed

- `scripts/extract-glm-mtp.py` and `scripts/extract-qwen-mtp.py`, replaced by `mlx_mtp.py`.
- `aqd_model_package::load_manifest_dir` and `merge_catalogs`, which nothing calls any more (hosted hubs read their catalog from a Hugging Face collection).

## [0.4.1] - 2026-12-28

### Added

- Qwen4-35B-A3B (`qwen4_exp`) on MLX and GGUF, including layer splits. MLX needs the supermodel-labs mlx-lm fork, now pinned.
- MTP for Qwen4: an MLX MTP head (depth 2 by default) and llama.cpp native MTP for GGUFs that carry the block.
- MLX conversion of repos whose tokenizer lives in `tokenizer-compat/`.

### Changed

- f32 split handoffs travel as f32 instead of f16 (`AQD_SPLIT_WIRE=f16` keeps the old wire).
- The MLX sidecar is reinstalled when its packages no longer match aqd's requirements.

### Fixed

- GLM-4.7-Flash on MLX ran without its MTP head, decode compile and fused prefill.
- GLM-4.7-Flash MLX splits: the second shard got the wrong dense/MoE layer boundary, and the first prefill crashed on its attention mask.
- Inkling-2 MLX splits differed from single node; they are now bit-identical.
- Qwen3.8-27B MLX split decode crashed on the upstream stage.
- Qwen3.x MLX splits at a layer off the 4-layer attention period are refused instead of failing at load.
- GGUF MTP blocks were counted as KV layers and broke per-layer array slicing in splits.

## [0.4.0] - 2026-12-23

Initial release.
