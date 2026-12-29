#!/usr/bin/env python3
"""mlx_mtp: a converted package gets the MTP head its Hugging Face checkpoint carries.

A tiny qwen3_5 / qwen3_5_moe package stands in for the conversion; its random reference head, renamed back to the
checkpoint's `mtp.*` layout (zero-centred norms, fused MoE gate/up), stands in for the checkpoint. write_head must
rebuild exactly the reference head, and the engine must load it. Needs Metal.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import aqd_settings  # noqa: F401  (the settings aqd passes at launch; before mlx_engine)

from tiny_models import HAVE_MLX, build_llama, build_qwen3_5

if HAVE_MLX:
    import mlx.core as mx


def checkpoint_layout(params: dict) -> dict:
    """The head's parameters as a Qwen3.5 checkpoint stores them under `mtp.`."""
    raw = {}
    for name, v in params.items():
        if name.startswith("layer."):
            name = "layers.0." + name[len("layer."):]
        if name.endswith("switch_mlp.up_proj.weight"):
            continue
        if name.endswith("switch_mlp.gate_proj.weight"):
            up = params[name.replace("gate_proj", "up_proj").replace("layers.0.", "layer.", 1)]
            raw["mtp." + name[: -len("switch_mlp.gate_proj.weight")] + "experts.gate_up_proj"] = (
                mx.concatenate([v, up], axis=-2))
            continue
        if name.endswith("switch_mlp.down_proj.weight"):
            name = name[: -len("switch_mlp.down_proj.weight")] + "experts.down_proj"
        raw["mtp." + name] = v.astype(mx.float32) - 1.0 if v.ndim == 1 else v
    return raw


@unittest.skipUnless(HAVE_MLX, "needs mlx and mlx-lm")
class WriteHead(unittest.TestCase):
    def roundtrip(self, moe: bool) -> None:
        import mlx_engine as engine
        from mlx.utils import tree_flatten
        from mlx_lm import load
        from mlx_mtp import write_head

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_qwen3_5(root / "mlx", moe=moe)
            model, _ = load(str(root / "mlx"), lazy=True)
            head = engine.qwen_mtp_head(model)
            head.set_dtype(mx.bfloat16)
            want = dict(tree_flatten(head.parameters()))
            # The head in a shard of its own, beside a trunk shard the index says holds no mtp.* tensor.
            src = root / "hf"
            src.mkdir()
            raw = checkpoint_layout(want)
            mx.save_safetensors(str(src / "model-00002-of-00002.safetensors"), raw)
            mx.save_safetensors(str(src / "model-00001-of-00002.safetensors"), {"mtp.decoy": mx.zeros((2,))})
            (src / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
                **{k: "model-00002-of-00002.safetensors" for k in raw},
                "model.embed_tokens.weight": "model-00001-of-00002.safetensors"}}))

            out = write_head(root / "mlx", [src], bits=16)
            self.assertEqual(out, root / "mlx" / engine.MTP_FILE)
            got = mx.load(str(out))
            self.assertEqual(set(got), set(engine.mtp_export_names(want)))
            for name, export in engine.mtp_export_names(want).items():
                diff = float(mx.max(mx.abs(got[name].astype(mx.float32) - export.astype(mx.float32))).item())
                self.assertEqual(diff, 0.0, name)

            write_head(root / "mlx", [src], bits=4)
            self.assertIsNotNone(engine.load_mtp(model, root / "mlx"))

    def test_dense(self) -> None:
        self.roundtrip(moe=False)

    def test_moe(self) -> None:
        self.roundtrip(moe=True)

    def test_runs_without_aqd(self) -> None:
        """mlx_convert runs outside aqd, so write_head must not need the AQD_* settings aqd passes the engine."""
        import os
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            build_llama(Path(tmp) / "llama")
            env = {k: v for k, v in os.environ.items() if not k.startswith("AQD_")}
            code = f"from pathlib import Path; from mlx_mtp import write_head; print(write_head(Path({tmp!r}) / 'llama', []))"
            run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                                 cwd=Path(__file__).parent)
            self.assertEqual(run.returncode, 0, run.stderr[-2000:])
            self.assertEqual(run.stdout.strip().splitlines()[-1], "None")

    def test_no_head(self) -> None:
        from mlx_mtp import write_head

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_qwen3_5(root / "q35")
            build_llama(root / "llama")
            # A checkpoint without mtp.* tensors, and a model with no MLX head.
            self.assertIsNone(write_head(root / "q35", [root / "llama"]))
            self.assertIsNone(write_head(root / "llama", [root / "q35"]))
            self.assertFalse((root / "q35" / "mtp.safetensors").exists())


if __name__ == "__main__":
    unittest.main()
