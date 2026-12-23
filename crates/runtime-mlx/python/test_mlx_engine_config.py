#!/usr/bin/env python3
"""Config/trunk helpers for nested MLX packages (no Metal required)."""

from __future__ import annotations

import unittest

import numpy as np

import aqd_test_settings  # noqa: F401  (the settings aqd passes at launch; before mlx_engine)
from mlx_engine import (
    _config_positive_int,
    _hidden_dim_from_args,
    _promote_nested_args,
    _transformer_trunk,
    reusable_token_prefix,
    unpacked_prompt_cache,
    is_memory_error,
    mtp_export_names,
    mtp_module_names,
    progress_line,
)


class NestedConfigTests(unittest.TestCase):
    def test_reads_qwen35_text_config(self) -> None:
        config = {
            "model_type": "qwen3_5",
            "text_config": {"hidden_size": 5120, "num_hidden_layers": 64},
        }
        self.assertEqual(_config_positive_int(config, "hidden_size"), 5120)
        self.assertEqual(_config_positive_int(config, "num_hidden_layers"), 64)

    def test_hidden_dim_from_wrapper_args(self) -> None:
        class ModelArgs:
            model_type = "qwen3_5"
            text_config = {"hidden_size": 5120}

        self.assertEqual(_hidden_dim_from_args(ModelArgs()), 5120)
        self.assertEqual(_hidden_dim_from_args(object()), 0)


class Qwen35Trunk:
    def __init__(self) -> None:
        class TextArgs:
            hidden_size = 5120

        class Trunk:
            layers = [0, 1]
            args = TextArgs()
            embed_tokens = object()

        class LanguageModel:
            model = Trunk()
            args = TextArgs()

        class Wrapper:
            def __init__(self) -> None:
                self.language_model = LanguageModel()
                self.args = type(
                    "ModelArgs",
                    (),
                    {"model_type": "qwen3_5", "text_config": {"hidden_size": 5120}},
                )()

            @property
            def layers(self):
                return self.language_model.model.layers

        self.wrapper = Wrapper()


class TransformerTrunkTests(unittest.TestCase):
    def test_walks_past_qwen35_wrapper_layers_property(self) -> None:
        fixture = Qwen35Trunk()
        trunk = _transformer_trunk(fixture.wrapper)
        self.assertTrue(hasattr(trunk, "embed_tokens"))
        self.assertEqual(_hidden_dim_from_args(getattr(trunk, "args", None)), 5120)

    def test_llama_style_model_dot_model(self) -> None:
        class Trunk:
            layers = [0]
            args = type("A", (), {"hidden_size": 2048})()

        class Llama:
            def __init__(self) -> None:
                self.model = Trunk()

        llama = Llama()
        trunk = _transformer_trunk(llama)
        self.assertIs(trunk, llama.model)


class PromoteNestedArgsTests(unittest.TestCase):
    def test_copies_hidden_size_onto_qwen35_wrapper(self) -> None:
        class TextArgs:
            hidden_size = 5120
            num_hidden_layers = 64

        class LanguageModel:
            def __init__(self) -> None:
                self.args = TextArgs()

        class WrapperArgs:
            model_type = "qwen3_5"
            text_config = {"hidden_size": 5120}

        class Wrapper:
            def __init__(self) -> None:
                self.language_model = LanguageModel()
                self.args = WrapperArgs()

        wrapper = Wrapper()
        _promote_nested_args(wrapper)
        self.assertEqual(wrapper.args.hidden_size, 5120)
        self.assertEqual(wrapper.args.num_hidden_layers, 64)

    def test_skips_when_wrapper_already_has_hidden_size(self) -> None:
        class Args:
            hidden_size = 2048

        class Model:
            def __init__(self) -> None:
                self.args = Args()

        model = Model()
        _promote_nested_args(model)
        self.assertEqual(model.args.hidden_size, 2048)


class SplitCacheTests(unittest.TestCase):
    def test_split_cache_does_not_import_removed_base_kvcache(self) -> None:
        import inspect

        from mlx_engine import MlxEngine

        source = inspect.getsource(MlxEngine._new_cache)
        self.assertIn("_make_prompt_cache", source)
        self.assertNotIn("mlx_lm.models.base", source)


class SplitPrefillResetTests(unittest.TestCase):
    def test_new_prefill_resets_on_chunk_start_zero(self) -> None:
        from mlx_engine import (
            FLAG_DECODE_BOUNDARY,
            FLAG_PREFILL_CHUNK,
            FLAG_PREFILL_FINAL,
            is_new_split_prefill,
            split_job_key,
        )

        self.assertEqual(split_job_key(None), "_default")
        self.assertEqual(split_job_key("  abc  "), "abc")
        self.assertTrue(is_new_split_prefill(FLAG_PREFILL_CHUNK, 0, True))
        self.assertTrue(
            is_new_split_prefill(FLAG_PREFILL_CHUNK | FLAG_PREFILL_FINAL, 0, True)
        )
        self.assertFalse(is_new_split_prefill(FLAG_PREFILL_CHUNK, 64, True))
        self.assertTrue(is_new_split_prefill(FLAG_PREFILL_CHUNK, 64, False))
        self.assertFalse(is_new_split_prefill(FLAG_DECODE_BOUNDARY, 0, True))


class MxToNumpyTests(unittest.TestCase):
    def test_bfloat16_roundtrips_to_float32(self) -> None:
        try:
            import mlx.core as mx
        except Exception as err:
            self.skipTest(str(err))
        from mlx_engine import mx_to_numpy_f32

        try:
            src = mx.array([[1.5, -2.0, 0.0]], dtype=mx.bfloat16)
            mx.eval(src)
        except Exception as err:
            self.skipTest(str(err))
        out = mx_to_numpy_f32(src)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out, [[1.5, -2.0, 0.0]], rtol=1e-2, atol=1e-2)


class MemoryProgressTests(unittest.TestCase):
    def test_recognizes_metal_allocation_failure(self) -> None:
        exc = RuntimeError("[malloc] Unable to allocate 134217728 bytes.")
        self.assertTrue(is_memory_error(exc))
        self.assertFalse(is_memory_error(RuntimeError("job cancelled")))

    def test_progress_line_names_the_phase(self) -> None:
        prefill = progress_line({"phase": "prefill", "done": 2048, "total": 8192}, 8_000_000_000, 9_000_000_000)
        self.assertIn("prefill 2048/8192", prefill)
        self.assertIn("active 8.0GB", prefill)
        decode = progress_line({"phase": "decode", "sampled": 12}, 1_000_000_000, 1_000_000_000)
        self.assertIn("decode 12 tokens", decode)


class MtpKeyLayoutTests(unittest.TestCase):
    V1 = ["fc.weight", "fc.scales", "pre_fc_norm_hidden.weight", "norm.weight", "layer.self_attn.q_proj.weight",
          "layer.mlp.switch_mlp.up_proj.weight", "eh_proj.weight", "enorm.weight"]

    def test_export_uses_published_layout(self):
        v2 = mtp_export_names({k: k for k in self.V1})
        self.assertIn("mtp.fc.weight", v2)
        self.assertIn("mtp.layers.0.self_attn.q_proj.weight", v2)
        self.assertIn("mtp.eh_proj.weight", v2)
        self.assertTrue(all(k.startswith("mtp.") for k in v2))

    def test_both_layouts_load_to_module_names(self):
        v1 = {k: k for k in self.V1}
        self.assertIs(mtp_module_names(v1), v1)
        back = mtp_module_names(mtp_export_names(v1))
        self.assertEqual(back, v1)

    def test_mixed_layouts_rejected(self):
        with self.assertRaises(ValueError):
            mtp_module_names({"mtp.fc.weight": 1, "norm.weight": 2})


class TokenPrefixTests(unittest.TestCase):
    def test_a_changed_tail_keeps_the_head(self) -> None:
        self.assertEqual(reusable_token_prefix([1, 2, 3, 4], [1, 2, 9, 9]), 2)

    def test_a_longer_prompt_keeps_the_whole_cache(self) -> None:
        self.assertEqual(reusable_token_prefix([1, 2, 3], [1, 2, 3, 4, 5]), 3)

    def test_an_unchanged_prompt_leaves_one_token(self) -> None:
        self.assertEqual(reusable_token_prefix([1, 2, 3], [1, 2, 3]), 2)

    def test_nothing_shared_is_a_cold_prefill(self) -> None:
        self.assertEqual(reusable_token_prefix([1, 2], [9, 2]), 0)
        self.assertEqual(reusable_token_prefix([], [1]), 0)

    def test_extract_cache_pairs_the_cache_with_its_tokens(self) -> None:
        cache, tokens = unpacked_prompt_cache((["layer"], [7, 8]))
        self.assertEqual(cache, ["layer"])
        self.assertEqual(tokens, [7, 8])
        cache, tokens = unpacked_prompt_cache(["layer"])
        self.assertEqual(cache, ["layer"])
        self.assertIsNone(tokens)
        self.assertEqual(unpacked_prompt_cache(None), (None, None))


if __name__ == "__main__":
    unittest.main()
