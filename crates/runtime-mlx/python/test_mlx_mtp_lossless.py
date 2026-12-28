#!/usr/bin/env python3
"""Speculative decoding is lossless on every architecture the engine drafts for.

For each tiny package in tiny_models.ARCHS with a draft head: write a random head (it drafts mostly wrong tokens, so
almost every round rejects and rolls back), then compare greedy generations with drafting on (depth 1 and 2) against
drafting off. They must be equal. For recurrent architectures, also check that rolling back a verify pass restores
every recurrent slot to the state plain decode reaches. Needs Metal.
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

from tiny_models import ARCHS, HAVE_MLX, Arch

if HAVE_MLX:
    import mlx.core as mx

PROMPT = "w5 w17 w42 w9 w3 w77 w120 w64 w8 w31"
STEPS = 24


def generate(arch: Arch, model_dir: Path, mtp: bool, depth: int = 1) -> tuple[str, dict]:
    """One greedy generation, (text, spec_stats), in its own process: aqd runs one engine per process, and the MTP prime
    hook binds to the first engine that loads a head."""
    # A fixed depth: the adaptive controller (on for dense heads) backs off to no drafts with a random head.
    env = {**os.environ, **arch.env, "AQD_MTP": "1" if mtp else "0", "AQD_MTP_DEPTH": str(depth),
           "AQD_DSPARK_K": str(depth), "AQD_MTP_ADAPT": "0"}
    run = subprocess.run([sys.executable, __file__, "--child", str(model_dir), arch.name], env=env,
                         capture_output=True, text=True, cwd=Path(__file__).parent)
    if run.returncode:
        raise AssertionError(f"{arch.name} generation (mtp={mtp}, depth={depth}) failed:\n{run.stderr[-3000:]}")
    result = json.loads(run.stdout.splitlines()[-1])
    return result["text"], result["stats"]


def _child(model_dir: str, name: str) -> None:
    import mlx_engine as engine

    eng = engine.MlxEngine()
    eng.load(model_dir, f"t/{name}", 0, 0)
    if os.environ["AQD_MTP"] == "1" and eng.mtp is None:
        raise SystemExit("the draft head did not load")
    buf = io.StringIO()
    with redirect_stdout(buf):
        # The serving path (the MTP loop takes the lone sequence over from the batch), not the direct generate().
        eng.submit_generate([{"role": "user", "content": PROMPT}], STEPS, {"temperature": 0.0}, 1)
        while eng.has_batch_jobs():
            eng.pump()
    events = [json.loads(line) for line in buf.getvalue().splitlines() if line.startswith("{")]
    parsed = next(e for e in events if e.get("event") == "done").get("parsed") or {}
    text = (parsed.get("reasoning_content") or "") + (parsed.get("content") or "")
    print(json.dumps({"text": text, "stats": dict(eng.spec_stats)}))


class MtpLossless:
    arch: Arch

    @classmethod
    def setUpClass(cls) -> None:
        if not cls.arch.available():
            raise unittest.SkipTest(f"this mlx-lm can't build {cls.arch.name}")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name) / "full"
        cls.arch.build(cls.dir)
        cls.arch.write_head(cls.dir)
        cls.plain, _ = generate(cls.arch, cls.dir, mtp=False)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_depth_1_matches_plain_decode(self) -> None:
        text, stats = generate(self.arch, self.dir, mtp=True, depth=1)
        self.assertGreater(stats["drafts"], 0, "no speculative rounds ran")
        self.assertLess(stats["accepted"], stats["drafts"], "no draft was rejected: rollback untested")
        self.assertEqual(text, self.plain)

    def test_depth_2_matches_plain_decode(self) -> None:
        text, stats = generate(self.arch, self.dir, mtp=True, depth=2)
        self.assertGreater(stats["drafts"], 0)
        self.assertEqual(text, self.plain)


def _recurrent(arch: Arch):
    """(trunk forward, verify-hook installer) for an architecture whose verify pass records recurrent state."""
    import mlx_engine as engine

    if arch.name.startswith("qwen3_5"):
        return (lambda model: engine._q35_parts(model)[0]), engine._install_gdn_verify
    if arch.name == "qwen4_exp":
        return (lambda model: engine._qwen4_trunk(model.model)), engine._install_qwen4_verify
    return None


class RollbackRestoresState:
    """Verify S tokens, roll back to k: every recurrent slot equals the state after decoding the first k one by one,
    and every attention cache is back at prompt + k."""

    arch: Arch

    def test_rollback(self) -> None:
        if not self.arch.available():
            self.skipTest(f"this mlx-lm can't build {self.arch.name}")
        import mlx_engine as engine
        from mlx_lm import load
        from mlx_lm.models.cache import ArraysCache

        trunk_of, install = _recurrent(self.arch)
        with tempfile.TemporaryDirectory() as tmp:
            self.arch.build(Path(tmp) / "m")
            model, _ = load(str(Path(tmp) / "m"))
        self.assertTrue(install())
        trunk = trunk_of(model)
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
            attention = [c for c in cache if not isinstance(c, ArraysCache)]
            offsets = {(c[0] if hasattr(c, "caches") else c).offset for c in attention}
            self.assertEqual(offsets, {len(prompt) + kept})


for _arch in ARCHS:
    if _arch.write_head is None:
        continue
    _skip = unittest.skipUnless(HAVE_MLX, "needs mlx and mlx-lm")
    _name = f"MtpLossless_{_arch.name}"
    globals()[_name] = _skip(type(_name, (MtpLossless, unittest.TestCase), {"arch": _arch}))
    if HAVE_MLX and _recurrent(_arch) is not None:
        _name = f"RollbackRestoresState_{_arch.name}"
        globals()[_name] = _skip(type(_name, (RollbackRestoresState, unittest.TestCase), {"arch": _arch}))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _child(sys.argv[2], sys.argv[3])
    else:
        unittest.main()
