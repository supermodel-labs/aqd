#!/usr/bin/env python3
"""Unit tests for MLX shard key classification (no MLX runtime required)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mlx_split import (
    _remap_quant_paths,
    apply_shard_layers,
    bank_block_count,
    classify_key,
    gemma4_cut_error,
    inkling_cut_error,
    kv_elems_from_config,
    n_layers_from_config,
    qwen35_cut_error,
    qwen4_cut_error,
    remap_layer_key,
    read_safetensors_header,
    save_safetensors,
    split_model,
)


class ClassifyKeyTests(unittest.TestCase):
    def test_layers_split_at_cut(self) -> None:
        self.assertEqual(classify_key("model.layers.0.self_attn.q_proj.weight", 14, 28), "up")
        self.assertEqual(classify_key("model.layers.13.mlp.down_proj.weight", 14, 28), "up")
        self.assertEqual(classify_key("model.layers.14.self_attn.q_proj.weight", 14, 28), "down")
        self.assertEqual(classify_key("model.layers.27.mlp.down_proj.weight", 14, 28), "down")

    def test_tied_embeddings_go_to_both(self) -> None:
        self.assertEqual(classify_key("model.embed_tokens.weight", 14, 28), "both")

    def test_lm_head_is_downstream(self) -> None:
        self.assertEqual(classify_key("lm_head.weight", 14, 28), "down")

    def test_final_norm_goes_to_both(self) -> None:
        self.assertEqual(classify_key("model.norm.weight", 14, 28), "both")
        self.assertEqual(classify_key("model.output_norm.weight", 14, 28), "both")

    def test_remap_downstream_layers(self) -> None:
        self.assertEqual(
            remap_layer_key("model.layers.14.self_attn.q_proj.weight", 14),
            "model.layers.0.self_attn.q_proj.weight",
        )


class Bf16SplitTests(unittest.TestCase):
    def test_split_preserves_bfloat16_blobs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            out_dir = Path(tmp) / "shards"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "num_hidden_layers": 4,
                        "hidden_size": 8,
                        "num_key_value_heads": 2,
                        "num_attention_heads": 4,
                    }
                ),
                encoding="utf-8",
            )
            save_safetensors(
                model_dir / "model.safetensors",
                {
                    "model.embed_tokens.weight": {"dtype": "BF16", "shape": [2, 2], "data": b"\x00\x3c\x00\x40\x00\x42\x00\x38"},
                    "model.layers.0.mlp.down_proj.weight": {"dtype": "U32", "shape": [1], "data": b"\x01\x00\x00\x00"},
                    "model.layers.0.mlp.down_proj.scales": {"dtype": "BF16", "shape": [1], "data": b"\x00\x3c"},
                    "model.layers.2.mlp.down_proj.weight": {"dtype": "U32", "shape": [1], "data": b"\x02\x00\x00\x00"},
                    "model.norm.weight": {"dtype": "BF16", "shape": [1], "data": b"\x00\x3c"},
                    "lm_head.weight": {"dtype": "BF16", "shape": [2, 2], "data": b"\x00\x3c\x00\x40\x00\x42\x00\x38"},
                },
                {"format": "mlx"},
            )
            # The MTP head beside the weights stays out of both slices.
            save_safetensors(model_dir / "mtp.safetensors", {"fc.weight": {"dtype": "BF16", "shape": [1], "data": b"\x00\x3c"}})
            result = split_model(model_dir, out_dir, 2)
            up = out_dir / "layers-0-2" / "model.safetensors"
            down = out_dir / "layers-2-4" / "model.safetensors"
            self.assertTrue(up.is_file())
            self.assertTrue(down.is_file())
            _, up_header = read_safetensors_header(up)
            _, down_header = read_safetensors_header(down)
            self.assertEqual(up_header["__metadata__"]["format"], "mlx")
            self.assertEqual(up_header["model.embed_tokens.weight"]["dtype"], "BF16")
            self.assertEqual(up_header["model.layers.0.mlp.down_proj.weight"]["dtype"], "U32")
            self.assertNotIn("lm_head.weight", up_header)
            self.assertNotIn("fc.weight", up_header)
            self.assertNotIn("fc.weight", down_header)
            self.assertIn("model.norm.weight", up_header)
            self.assertIn("model.norm.weight", down_header)
            self.assertEqual(down_header["model.layers.0.mlp.down_proj.weight"]["dtype"], "U32")
            self.assertEqual(down_header["lm_head.weight"]["dtype"], "BF16")
            self.assertEqual(result["cut"], 2)
            self.assertEqual(result["n_layers"], 4)


class NestedTextConfigTests(unittest.TestCase):
    def test_reads_qwen35_text_config(self) -> None:
        config = {
            "model_type": "qwen3_5",
            "text_config": {
                "num_hidden_layers": 64,
                "hidden_size": 5120,
                "num_key_value_heads": 4,
                "num_attention_heads": 24,
                "head_dim": 256,
                "layer_types": (
                    ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
                    * 16
                ),
            },
        }
        self.assertEqual(n_layers_from_config(config), 64)
        shard = apply_shard_layers(config, 32, 63)
        self.assertEqual(shard["text_config"]["num_hidden_layers"], 32)
        self.assertEqual(len(shard["text_config"]["layer_types"]), 32)
        self.assertEqual(config["text_config"]["num_hidden_layers"], 64)

    def test_layer_types_follow_the_shard(self) -> None:
        # A cut off the 4-layer pattern: the second stage's types start at the cut, not at layer 0.
        types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 3
        config = {"text_config": {"num_hidden_layers": 12, "layer_types": types}}
        down = apply_shard_layers(config, 6, 11)["text_config"]
        self.assertEqual(down["layer_types"], types[6:])
        self.assertEqual(down["layer_types"][1], "full_attention")


    def test_split_nested_text_config_package(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            out_dir = Path(tmp) / "shards"
            model_dir.mkdir()
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_5",
                        "text_config": {
                            "num_hidden_layers": 4,
                            "hidden_size": 8,
                            "num_key_value_heads": 2,
                            "num_attention_heads": 4,
                            "head_dim": 2,
                            "layer_types": [
                                "linear_attention",
                                "linear_attention",
                                "linear_attention",
                                "full_attention",
                            ],
                        },
                    }
                ),
                encoding="utf-8",
            )
            save_safetensors(
                model_dir / "model.safetensors",
                {
                    "language_model.model.embed_tokens.weight": {
                        "dtype": "BF16",
                        "shape": [2, 2],
                        "data": b"\x00\x3c\x00\x40\x00\x42\x00\x38",
                    },
                    "language_model.model.layers.0.mlp.down_proj.weight": {
                        "dtype": "U32",
                        "shape": [1],
                        "data": b"\x01\x00\x00\x00",
                    },
                    "language_model.model.layers.2.mlp.down_proj.weight": {
                        "dtype": "U32",
                        "shape": [1],
                        "data": b"\x02\x00\x00\x00",
                    },
                    "language_model.model.norm.weight": {
                        "dtype": "BF16",
                        "shape": [1],
                        "data": b"\x00\x3c",
                    },
                    "language_model.lm_head.weight": {
                        "dtype": "BF16",
                        "shape": [2, 2],
                        "data": b"\x00\x3c\x00\x40\x00\x42\x00\x38",
                    },
                },
                {"format": "mlx"},
            )
            result = split_model(model_dir, out_dir, None)
            self.assertEqual(result["n_layers"], 4)
            self.assertEqual(result["cut"], 2)
            self.assertEqual(result["n_kv_heads"], 2)
            self.assertEqual(result["head_dim"], 2)
            self.assertEqual(result["kv_layers"], [3])
            down_cfg = json.loads((out_dir / "layers-2-4" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(down_cfg["text_config"]["num_hidden_layers"], 2)


class Qwen4SplitTests(unittest.TestCase):
    TYPES = ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10
    CONFIG = {"model_type": "qwen4_moe", "text_config": {
        "num_hidden_layers": 40, "hc_count": 4, "ple_layer_ids": [2], "layer_types": TYPES}}

    def test_ple_ids_stay_on_the_first_stage(self) -> None:
        up = apply_shard_layers(self.CONFIG, 0, 19)["text_config"]
        down = apply_shard_layers(self.CONFIG, 20, 39)["text_config"]
        self.assertEqual(up["ple_layer_ids"], [2])
        self.assertEqual(down["ple_layer_ids"], [])

    def test_cut_checks(self) -> None:
        self.assertIsNone(qwen4_cut_error(self.CONFIG, 20))
        self.assertIsNone(qwen4_cut_error(self.CONFIG, 6))
        self.assertIn("PLE layer 1", qwen4_cut_error(self.CONFIG, 1) or "")
        # [39, 40) is attention only; [0, 3) is deltanet only.
        self.assertIn("both an attention and a deltanet", qwen4_cut_error(self.CONFIG, 39) or "")
        self.assertIn("both an attention and a deltanet", qwen4_cut_error(self.CONFIG, 3) or "")
        self.assertIsNone(qwen4_cut_error({"text_config": {"num_hidden_layers": 40}}, 1))


class Qwen35CutTests(unittest.TestCase):
    def test_cut_must_follow_the_attention_period(self) -> None:
        config = {"model_type": "qwen3_5_moe", "text_config": {"full_attention_interval": 4, "num_hidden_layers": 40}}
        self.assertIsNone(qwen35_cut_error(config, 20))
        self.assertIn("multiple of full_attention_interval", qwen35_cut_error(config, 6) or "")
        self.assertIsNone(qwen35_cut_error({"model_type": "llama", "full_attention_interval": 4}, 6))


class Gemma4CutTests(unittest.TestCase):
    def test_only_models_without_ple_or_kv_sharing_split(self) -> None:
        big = {"model_type": "gemma4", "text_config": {"hidden_size_per_layer_input": 0, "num_kv_shared_layers": 0}}
        self.assertIsNone(gemma4_cut_error(big, 15))
        ple = {"model_type": "gemma4", "text_config": {"hidden_size_per_layer_input": 256, "num_kv_shared_layers": 0}}
        self.assertIn("per-layer inputs", gemma4_cut_error(ple, 15) or "")
        shared = {"model_type": "gemma4", "text_config": {"hidden_size_per_layer_input": 0, "num_kv_shared_layers": 20}}
        self.assertIn("KV-shared", gemma4_cut_error(shared, 15) or "")
        # Missing fields take mlx-lm's defaults (the small models'), as the engine loads them.
        self.assertIsNotNone(gemma4_cut_error({"model_type": "gemma4", "text_config": {}}, 15))
        self.assertIsNone(gemma4_cut_error({"model_type": "llama"}, 15))


class KvElemsTests(unittest.TestCase):
    def test_gemma4_sliding_and_full_layers(self) -> None:
        # Gemma-4-26B-A4B: 8 KV heads of 256 on sliding layers; 2 of 512 on full layers (K and V share weights).
        text = {"layer_types": ["sliding_attention"] * 5 + ["full_attention"], "num_key_value_heads": 8,
                "num_attention_heads": 16, "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 2,
                "attention_k_eq_v": True}
        self.assertEqual(kv_elems_from_config({"model_type": "gemma4", "text_config": text}), [4096] * 5 + [2048])

    def test_linear_layers_cache_nothing(self) -> None:
        config = {"text_config": {"layer_types": ["linear_attention"] * 3 + ["full_attention"],
                                  "num_key_value_heads": 2, "num_attention_heads": 16, "head_dim": 256}}
        self.assertEqual(kv_elems_from_config(config), [0, 0, 0, 1024])

    def test_without_layer_types(self) -> None:
        self.assertIsNone(kv_elems_from_config({"num_key_value_heads": 2, "head_dim": 64}))


class DenseLayerBoundaryTests(unittest.TestCase):
    CONFIG = {"model_type": "glm4_moe_lite", "num_hidden_layers": 47, "first_k_dense_replace": 1, "moe_layer_freq": 1}

    def test_boundary_follows_the_shard(self) -> None:
        self.assertEqual(apply_shard_layers(self.CONFIG, 0, 23)["first_k_dense_replace"], 1)
        # Local layer 0 of the second shard is global layer 24: MoE, not dense.
        self.assertEqual(apply_shard_layers(self.CONFIG, 24, 46)["first_k_dense_replace"], 0)

    def test_cut_off_the_moe_period_is_refused(self) -> None:
        with self.assertRaises(SystemExit):
            apply_shard_layers({**self.CONFIG, "moe_layer_freq": 2}, 3, 46)


class InklingSplitTests(unittest.TestCase):
    def test_bank_width_at_loop_end(self) -> None:
        self.assertEqual(bank_block_count(18, 6, 18, 6), 3)
        self.assertEqual(bank_block_count(6, 6, 18, 6), 1)

    def test_cut_inside_the_loop_is_rejected(self) -> None:
        config = {
            "model_type": "inkling2_loop",
            "text_config": {
                "n_layers_per_attn_res_block": 6,
                "loop_config": {"core_start": 6, "core_end": 18},
            },
        }
        self.assertIn("cuts the loop", inkling_cut_error(config, 12) or "")
        self.assertIsNone(inkling_cut_error(config, 18))
        self.assertIsNone(inkling_cut_error(config, 6))

    def test_quant_paths_follow_the_shard(self) -> None:
        config = {
            "quantization": {
                "group_size": 16,
                "bits": 4,
                "mode": "nvfp4",
                "model.language_model.layers.0.mlp.experts.down_proj": {"mode": "nvfp4"},
                "model.language_model.layers.18.mlp.experts.down_proj": {"mode": "nvfp4"},
                "model.language_model.layers.23.mlp.experts.down_proj": {"mode": "mxfp8"},
            }
        }
        _remap_quant_paths(config, 18, 18, 23)
        quant = config["quantization"]
        self.assertEqual(quant["mode"], "nvfp4")
        self.assertEqual(quant["model.language_model.layers.0.mlp.experts.down_proj"]["mode"], "nvfp4")
        self.assertEqual(quant["model.language_model.layers.5.mlp.experts.down_proj"]["mode"], "mxfp8")
        self.assertFalse(any(key.startswith("model.") and "layers.-" in key for key in quant))


if __name__ == "__main__":
    unittest.main()
