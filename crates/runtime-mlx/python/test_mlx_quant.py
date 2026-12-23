#!/usr/bin/env python3
"""NVFP4 scale inference for Inkling's mixed expert checkpoint."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mlx_quant import dtype_name, nvfp4_from_float8_scales, preserves_source_quant


class PackedScaleTests(unittest.TestCase):
    def test_float8_group16_is_nvfp4(self) -> None:
        params = nvfp4_from_float8_scales("float8_e4m3fn", 4, 16)
        self.assertEqual(params, {"group_size": 16, "bits": 4, "mode": "nvfp4"})

    def test_uint8_scales_stay_with_mlx_infer(self) -> None:
        self.assertIsNone(nvfp4_from_float8_scales("uint8", 8, 32))
        self.assertIsNone(nvfp4_from_float8_scales("bfloat16", 4, 64))

    def test_modelopt_checkpoint_is_not_affine_quantized(self) -> None:
        config = {"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}
        self.assertTrue(preserves_source_quant(config))
        self.assertFalse(preserves_source_quant({"torch_dtype": "bfloat16"}))
        self.assertFalse(preserves_source_quant({"quantization": {"bits": 4, "group_size": 64}}))


class MlxInferTests(unittest.TestCase):
    def test_patched_infer_keeps_nvfp4_and_mxfp8(self) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx_lm import utils
        except Exception as exc:
            self.skipTest(str(exc))

        from mlx_quant import install_packed_quant_infer, reset_recorded_quant

        install_packed_quant_infer()
        reset_recorded_quant()

        class Weights(nn.Module):
            def __init__(self, in_dims: int):
                super().__init__()
                self.weight = mx.zeros((1, 4, in_dims))

        nv_path = "model.layers.0.mlp.experts.gate_up_proj"
        in_dims = 32
        # mlx 0.32 loads safetensors F8_E4M3 as uint8, which is also what mx.quantize writes.
        nv_weight = mx.zeros((1, 4, in_dims * 4 // 32), dtype=mx.uint32)
        nv_scales = mx.zeros((1, 4, in_dims // 16), dtype=mx.uint8)
        nv = utils.infer_quant_config(
            nv_path,
            Weights(in_dims),
            {f"{nv_path}.weight": nv_weight, f"{nv_path}.scales": nv_scales},
        )
        self.assertEqual(nv, {"group_size": 16, "bits": 4, "mode": "nvfp4"})
        self.assertIn("uint8", dtype_name(nv_scales.dtype))

        mx_path = "model.layers.20.mlp.experts.gate_up_proj"
        mx_weight = mx.zeros((1, 4, in_dims * 8 // 32), dtype=mx.uint32)
        mx_scales = mx.zeros((1, 4, in_dims // 32), dtype=mx.uint8)
        mx_params = utils.infer_quant_config(
            mx_path,
            Weights(in_dims),
            {f"{mx_path}.weight": mx_weight, f"{mx_path}.scales": mx_scales},
        )
        self.assertEqual(mx_params, {"group_size": 32, "bits": 8, "mode": "mxfp8"})

        from mlx_quant import _recorded

        _recorded["model.layers.0.mlp.experts.gate_up_proj"] = {
            "group_size": 16,
            "bits": 4,
            "mode": "nvfp4",
            "global_scale": True,
        }
        config = {"quantization": {"group_size": 16, "bits": 4, "mode": "nvfp4"}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            utils.save_config(config, path)
            saved = path.read_text(encoding="utf-8")
        self.assertIn('"mode": "nvfp4"', saved)
        self.assertIn("gate_up_proj", saved)
        self.assertIn("global_scale", saved)


if __name__ == "__main__":
    unittest.main()
