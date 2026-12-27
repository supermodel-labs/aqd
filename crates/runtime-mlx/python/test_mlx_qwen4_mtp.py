#!/usr/bin/env python3
"""Qwen4 (qwen4_exp) MTP: speculative decoding is lossless, and rolling back a rejected draft restores the recurrent state.

Builds a tiny random 4-bit Qwen4 MoE package (test_mlx_qwen4_split) with a random MTP head. A random head drafts mostly
wrong tokens, so nearly every round rolls the deltanet, PLE short-conv and n-gram slots back. Greedy generations with
MTP on (depth 1 and 2) must equal MTP off. Needs Metal and an mlx-lm that loads qwen4_moe.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import aqd_test_settings  # noqa: F401  (the settings aqd passes at launch; before mlx_engine)

from test_mlx_qwen4_split import HAVE_QWEN4, write_package

if HAVE_QWEN4:
    import mlx.core as mx

PROMPT = "w5 w17 w42 w9 w3 w77 w120 w64 w8 w31"
TEMPLATE = "{% for m in messages %}{{ m['content'] }} {% endfor %}"


def write_mtp_head(model_dir: Path) -> None:
    """A random qwen4_exp MTP head saved as scripts/extract-qwen-mtp.py writes one."""
    from mlx.utils import tree_flatten
    from mlx_lm import load
    import mlx_engine as engine

    model, _ = load(str(model_dir), lazy=True)
    mx.random.seed(1)
    head = engine.qwen4_mtp_head(model)
    head.set_dtype(mx.bfloat16)
    engine.quantize_qwen4_mtp_head(head, 32, 4)
    params = dict(tree_flatten(head.parameters()))
    meta = {"format": engine.MTP_FORMAT, "model_type": "qwen4_exp", "bits": "4", "group_size": "32"}
    mx.save_safetensors(str(model_dir / engine.MTP_FILE), engine.mtp_export_names(params), meta)


def generate(model_dir: Path, mtp: bool, depth: int = 1, steps: int = 24) -> tuple[str, dict]:
    """One greedy generation, (text, spec_stats), in its own process: aqd runs one engine per process, and the MTP prime
    hook binds to the first engine that loads a head."""
    env = {**os.environ, "AQD_MTP": "1" if mtp else "0", "AQD_MTP_DEPTH": str(depth)}
    out = subprocess.run([sys.executable, __file__, "--child", str(model_dir), str(steps)], env=env, check=True,
                         capture_output=True, text=True, cwd=Path(__file__).parent).stdout
    result = json.loads(out.splitlines()[-1])
    return result["text"], result["stats"]


def _child(model_dir: str, steps: int) -> None:
    import mlx_engine as engine

    eng = engine.MlxEngine()
    eng.load(model_dir, "t/qwen4", 0, 0)
    if os.environ["AQD_MTP"] == "1" and eng.mtp is None:
        raise SystemExit("the MTP head did not load")
    buf = io.StringIO()
    with redirect_stdout(buf):
        # The serving path (the MTP loop takes the lone sequence over from the batch), not the direct generate().
        eng.submit_generate([{"role": "user", "content": PROMPT}], steps, {"temperature": 0.0}, 1)
        while eng.has_batch_jobs():
            eng.pump()
    events = [json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")]
    parsed = next(e for e in events if e.get("event") == "done").get("parsed") or {}
    text = (parsed.get("reasoning_content") or "") + (parsed.get("content") or "")
    print(json.dumps({"text": text, "stats": dict(eng.spec_stats)}))


@unittest.skipUnless(HAVE_QWEN4, "needs an mlx-lm that loads qwen4_moe (ml-explore/mlx-lm#2140)")
class Qwen4MtpIsLossless(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "full"
        write_package(cls.dir)
        config = json.loads((cls.dir / "tokenizer_config.json").read_text())
        (cls.dir / "tokenizer_config.json").write_text(json.dumps({**config, "chat_template": TEMPLATE}))
        write_mtp_head(cls.dir)
        cls.plain, _ = generate(cls.dir, mtp=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_depth_1_matches_plain_decode(self) -> None:
        text, stats = generate(self.dir, mtp=True, depth=1)
        self.assertGreater(stats["drafts"], 0, "no speculative rounds ran")
        self.assertLess(stats["accepted"], stats["drafts"], "no draft was rejected: rollback untested")
        self.assertEqual(text, self.plain)

    def test_depth_2_matches_plain_decode(self) -> None:
        text, stats = generate(self.dir, mtp=True, depth=2)
        self.assertGreater(stats["drafts"], 0)
        self.assertEqual(text, self.plain)


@unittest.skipUnless(HAVE_QWEN4, "needs an mlx-lm that loads qwen4_moe (ml-explore/mlx-lm#2140)")
class Qwen4RollbackRestoresState(unittest.TestCase):
    """Verify S tokens, roll back to k: every recurrent slot equals the state after decoding the first k one by one."""

    def test_rollback(self) -> None:
        import mlx_engine as engine
        from mlx_lm import load
        from mlx_lm.models.cache import ArraysCache

        with tempfile.TemporaryDirectory() as tmp:
            write_package(Path(tmp) / "m")
            model, _ = load(str(Path(tmp) / "m"))
        self.assertTrue(engine._install_qwen4_verify())
        trunk = engine._qwen4_trunk(model.model)
        prompt, tokens = [5, 17, 42, 9, 3, 77, 120, 64], [8, 31, 200, 11]

        def prefilled():
            cache = model.make_cache()
            mx.eval(trunk(mx.array([prompt]), cache))
            return cache

        def slots(cache):
            return [[c[i] for i in range(len(c.cache))] for c in cache if isinstance(c, ArraysCache)]

        S = len(tokens)
        cache = prefilled()
        engine._SPEC_VERIFY[0] = True
        try:
            mx.eval(trunk(mx.array([tokens]), cache))
        finally:
            engine._SPEC_VERIFY[0] = False
        # ArraysCache.state is its live slot list: copy it.
        after_verify = [list(c.cache) if isinstance(c, ArraysCache) else c.state for c in cache]
        for kept in range(1, S):
            for c, st in zip(cache, after_verify):
                if isinstance(c, ArraysCache):
                    c.cache = list(st)
                else:
                    c.state = st
            engine.rollback_caches(cache, S - kept, S)
            ref = prefilled()
            for t in tokens[:kept]:
                mx.eval(trunk(mx.array([[t]]), ref))
            for layer, (got, want) in enumerate(zip(slots(cache), slots(ref))):
                for slot, (g, w) in enumerate(zip(got, want)):
                    diff = float(mx.max(mx.abs(g.astype(mx.float32) - w.astype(mx.float32))).item())
                    self.assertLess(diff, 1e-2, f"kept {kept}: recurrent layer {layer} slot {slot} off by {diff}")
            offsets = {c[0].offset for c in cache if not isinstance(c, ArraysCache)}
            self.assertEqual(offsets, {len(prompt) + kept})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child(sys.argv[2], int(sys.argv[3]))
    else:
        unittest.main()
