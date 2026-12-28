#!/usr/bin/env python3
"""Every architecture split across two stages decodes exactly like the whole model.

For each tiny package in tiny_models.ARCHS: split it with mlx_split at the architecture's cut, then run a greedy
generation through the engine's split calls (stage 0 prefill export, ingest, split rounds, decode rows). Every step's
logits must equal the whole model's, bit for bit. Needs Metal.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import aqd_test_settings  # noqa: F401  (the settings aqd passes at launch; before mlx_engine)

from tiny_models import ARCHS, HAVE_MLX, Arch

if HAVE_MLX:
    import mlx.core as mx

PROMPT = [5, 17, 42, 9, 3, 77, 120, 64, 8, 31, 200, 11]
STEPS = 8


class SplitParity:
    arch: Arch

    @classmethod
    def setUpClass(cls) -> None:
        if not cls.arch.available():
            raise unittest.SkipTest(f"this mlx-lm can't build {cls.arch.name}")
        import mlx_engine
        from mlx_split import split_model

        cls.engine = mlx_engine
        cls.tmp = tempfile.TemporaryDirectory()
        root, cut, n = Path(cls.tmp.name), cls.arch.cut, cls.arch.n_layers
        cls.arch.build(root / "full")
        split_model(root / "full", root / "shards", cut)
        cls.full, cls.up, cls.down = (mlx_engine.MlxEngine() for _ in range(3))
        model_id = f"t/{cls.arch.name}"
        cls.full.load(str(root / "full"), model_id, 0, 0)
        cls.up.load(str(root / "shards" / f"layers-0-{cut}"), model_id, 0, cut - 1)
        cls.down.load(str(root / "shards" / f"layers-{cut}-{n}"), model_id, cut, n - 1)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_stages(self) -> None:
        self.assertEqual((self.up.role, self.down.role), ("upstream", "downstream"))
        self.assertEqual(self.up.hidden_dim, self.down.hidden_dim)

    def whole_model(self) -> tuple[list[int], list]:
        """Greedy tokens and each step's last-position logits: the prompt, then one token at a time on a cache."""
        cache = self.full._new_cache()
        logits = self.full.model(mx.array([PROMPT]), cache=cache)[:, -1, :]
        tokens, rows = [], []
        for _ in range(STEPS):
            mx.eval(logits)
            rows.append(logits.astype(mx.float32))
            tokens.append(int(mx.argmax(logits, axis=-1).item()))
            logits = self.full.model(mx.array([[tokens[-1]]]), cache=cache)[:, -1, :]
        return tokens, rows

    def test_split_generation_matches(self) -> None:
        engine, up, down = self.engine, self.up, self.down
        want_tokens, want_rows = self.whole_model()

        job = "j1"
        # Stage 0 prefill, as prefill_export: embed + layers, one handoff (the prompt is under one prefill step).
        slot = up._split_state(job, reset=True)
        slot.caches = up._new_cache()
        h = up._run_layers(up._embed(PROMPT), slot.caches)
        mx.eval(h)
        self.assertEqual(int(h.shape[-1]), up.hidden_dim)
        down.ingest_prefill(engine.encode_handoff(
            flags=engine.FLAG_PREFILL_CHUNK | engine.FLAG_PREFILL_FINAL, seq_len=len(PROMPT),
            hidden_dim=up.hidden_dim, chunk_start=0, chunk_len=len(PROMPT), hiddens=engine.mx_to_wire(h[0]),
            prompt_tokens=PROMPT), job)
        slot.seq_len = len(PROMPT)

        got_tokens, got_rows, payload = [], [], None
        for _ in range(STEPS):
            # A budget past STEPS keeps the job's state between rounds (the last round would drop it).
            r = down.split_round(payload, {"temperature": 0.0}, STEPS + 1, job)
            self.assertFalse(r["stop"])
            # The round sampled from the hidden it just ingested (the prompt's, on the first round).
            got_rows.append(down._logits_from_hidden(down._split_state(job).last_h)[:, -1, :].astype(mx.float32))
            got_tokens.extend(r["tokens"])
            payload = up.decode_rows(r["send"], r["pos"], job)

        self.assertEqual(got_tokens, want_tokens)
        for step, (got, want) in enumerate(zip(got_rows, want_rows)):
            diff = float(mx.max(mx.abs(got - want)).item())
            self.assertEqual(diff, 0.0, f"step {step}: logits differ by {diff}")


@unittest.skipUnless(HAVE_MLX, "needs mlx and mlx-lm")
class FusedAddNormWidth(unittest.TestCase):
    """The fused residual + RMSNorm kernel runs hidden // 4 threads, and Metal allows 1024 per threadgroup: wider stages
    (Qwen3.8-27B's 5120, the qwen3_5_wide package) take the unfused path."""

    def test_width_guard(self) -> None:
        import mlx_engine

        self.assertTrue(mlx_engine._add_norm_width_ok(4096))
        self.assertFalse(mlx_engine._add_norm_width_ok(5120))


for _arch in ARCHS:
    _name = f"SplitParity_{_arch.name}"
    globals()[_name] = unittest.skipUnless(HAVE_MLX, "needs mlx and mlx-lm")(
        type(_name, (SplitParity, unittest.TestCase), {"arch": _arch}))


if __name__ == "__main__":
    unittest.main()
