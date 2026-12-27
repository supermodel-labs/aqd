#!/usr/bin/env python3
"""A hybrid Qwen (qwen3_5) as wide as Qwen3.8-27B (hidden 5120) decodes across a split.

The split stages' fused residual + RMSNorm kernel runs hidden // 4 threads per threadgroup, and Metal allows 1024, so
a 5120-wide stage has to take the unfused path. Builds a tiny random 4-bit package at that width, splits it, and runs a
greedy generation through the engine's split calls (fused path on, the default). Every step's logits must equal the
whole model's. Needs Metal.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import aqd_test_settings  # noqa: F401  (the settings aqd passes at launch; before mlx_engine)

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm.utils as lm_utils
    from mlx_lm.models import qwen3_5

    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

from test_mlx_qwen4_split import VOCAB, write_tokenizer

HIDDEN = 5120
N_LAYERS = 8
CUT = 4
TEXT = dict(
    model_type="qwen3_5_text",
    hidden_size=HIDDEN,
    intermediate_size=256,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=128,
    vocab_size=VOCAB,
    rms_norm_eps=1e-6,
    linear_num_key_heads=1,
    linear_num_value_heads=2,
    linear_key_head_dim=64,
    linear_value_head_dim=64,
    linear_conv_kernel_dim=4,
    full_attention_interval=4,
    tie_word_embeddings=False,
    rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
)


def write_package(dest: Path) -> None:
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs(model_type="qwen3_5", text_config=dict(TEXT)))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, 32, 4, class_predicate=lambda p, m: hasattr(m, "to_quantized") and m.weight.shape[-1] % 32 == 0)
    dest.mkdir(parents=True)
    lm_utils.save_model(dest, model)
    config = {"model_type": "qwen3_5", "text_config": dict(TEXT), "quantization": {"group_size": 32, "bits": 4},
              "eos_token_id": 1}
    (dest / "config.json").write_text(json.dumps(config))
    write_tokenizer(dest)


@unittest.skipUnless(HAVE_MLX, "needs mlx and mlx-lm")
class WideSplitDecodes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import mlx_engine
        from mlx_split import split_model

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_package(root / "full")
        split_model(root / "full", root / "shards", CUT)
        cls.full, cls.up, cls.down = (mlx_engine.MlxEngine() for _ in range(3))
        cls.full.load(str(root / "full"), "t/wide", 0, 0)
        cls.up.load(str(root / "shards" / f"layers-0-{CUT}"), "t/wide", 0, CUT - 1)
        cls.down.load(str(root / "shards" / f"layers-{CUT}-{N_LAYERS}"), "t/wide", CUT, N_LAYERS - 1)
        cls.engine = mlx_engine

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_width_guard(self) -> None:
        self.assertTrue(self.engine._add_norm_width_ok(4096))
        self.assertFalse(self.engine._add_norm_width_ok(HIDDEN))

    def test_split_generation_matches(self) -> None:
        engine, up, down = self.engine, self.up, self.down
        prompt = [5, 17, 42, 9, 3, 77, 120, 64]
        steps = 6
        cache = self.full._new_cache()
        logits = self.full.model(mx.array([prompt]), cache=cache)[:, -1, :]
        want_tokens, want_rows = [], []
        for _ in range(steps):
            mx.eval(logits)
            want_rows.append(logits.astype(mx.float32))
            want_tokens.append(int(mx.argmax(logits, axis=-1).item()))
            logits = self.full.model(mx.array([[want_tokens[-1]]]), cache=cache)[:, -1, :]

        job = "j1"
        slot = up._split_state(job, reset=True)
        slot.caches = up._new_cache()
        h = up._run_layers(up._embed(prompt), slot.caches)
        mx.eval(h)
        down.ingest_prefill(engine.encode_handoff(
            flags=engine.FLAG_PREFILL_CHUNK | engine.FLAG_PREFILL_FINAL, seq_len=len(prompt), hidden_dim=up.hidden_dim,
            chunk_start=0, chunk_len=len(prompt), hiddens=engine.mx_to_wire(h[0]), prompt_tokens=prompt), job)
        slot.seq_len = len(prompt)

        got_tokens, got_rows, round_payload = [], [], None
        for _ in range(steps):
            r = down.split_round(round_payload, {"temperature": 0.0}, steps + 1, job)
            got_rows.append(down._logits_from_hidden(down._split_state(job).last_h)[:, -1, :].astype(mx.float32))
            got_tokens.extend(r["tokens"])
            # The upstream decode step: the fused path raised "Thread group size (1280) ... (1024)" here.
            round_payload = up.decode_rows(r["send"], r["pos"], job)

        self.assertEqual(got_tokens, want_tokens)
        for step, (got, want) in enumerate(zip(got_rows, want_rows)):
            diff = float(mx.max(mx.abs(got - want)).item())
            self.assertEqual(diff, 0.0, f"step {step}: logits differ by {diff}")


if __name__ == "__main__":
    unittest.main()
