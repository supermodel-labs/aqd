#!/usr/bin/env python3
"""A hyper-connection Qwen (qwen4_exp; Qwen4 MoE) split across two stages matches the whole model.

Builds a tiny random 4-bit Qwen4 MoE package, splits it with mlx_split at a cut off the 4-layer attention pattern, and
runs a greedy generation through the engine's split calls (prefill export, ingest, split rounds, decode rows). Every
step's logits must equal the whole model's. Needs Metal and an mlx-lm that loads qwen4_moe.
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
    from mlx_lm.models import qwen4_exp

    HAVE_QWEN4 = lm_utils.MODEL_REMAPPING.get("qwen4_moe") == "qwen4_exp"
except ImportError:
    HAVE_QWEN4 = False

N_LAYERS = 12
CUT = 6  # off the 4-layer pattern: the second stage starts two layers before an attention layer
VOCAB = 256
TYPES = (["linear_attention"] * 3 + ["full_attention"]) * (N_LAYERS // 4)
TEXT = dict(
    hidden_size=64,
    num_hidden_layers=N_LAYERS,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    vocab_size=VOCAB,
    rms_norm_eps=1e-6,
    layer_types=TYPES,
    num_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    linear_num_key_heads=2,
    linear_num_value_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    hc_count=4,
    hc_lowrank=16,
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    ngram_size=3,
    heads_per_ngram=2,
    ngram_vocab_size_base=101,
    ple_embed_dim=128,
    ple_layer_ids=[2],
    eos_token_id=1,
    rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
)


def write_tokenizer(dest: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<eos>": 1, **{f"w{i}": i for i in range(2, VOCAB)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(dest / "tokenizer.json"))
    (dest / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
    }))


def write_package(dest: Path) -> None:
    """A random qwen4_moe package as mlx_lm.convert -q writes one: bf16, 4-bit where the shapes allow."""
    mx.random.seed(0)
    args = qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=dict(TEXT))
    model = qwen4_exp.Model(args)
    model.set_dtype(mx.bfloat16)
    quant = {"group_size": 32, "bits": 4}
    nn.quantize(model, 32, 4, class_predicate=lambda p, m: hasattr(m, "to_quantized")
                and m.weight.shape[-1] % 32 == 0 and not p.endswith("mlp.gate"))
    dest.mkdir(parents=True)
    lm_utils.save_model(dest, model)
    config = {"model_type": "qwen4_moe", "text_config": dict(TEXT), "quantization": quant, "eos_token_id": 1}
    (dest / "config.json").write_text(json.dumps(config))
    write_tokenizer(dest)


@unittest.skipUnless(HAVE_QWEN4, "needs an mlx-lm that loads qwen4_moe (ml-explore/mlx-lm#2140)")
class Qwen4SplitMatchesWholeModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import mlx_engine
        from mlx_split import split_model

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        write_package(root / "full")
        split_model(root / "full", root / "shards", CUT)
        cls.full, cls.up, cls.down = (mlx_engine.MlxEngine() for _ in range(3))
        cls.full.load(str(root / "full"), "t/qwen4", 0, 0)
        cls.up.load(str(root / "shards" / f"layers-0-{CUT}"), "t/qwen4", 0, CUT - 1)
        cls.down.load(str(root / "shards" / f"layers-{CUT}-{N_LAYERS}"), "t/qwen4", CUT, N_LAYERS - 1)
        cls.engine = mlx_engine

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_stages(self) -> None:
        self.assertEqual((self.up.role, self.down.role), ("upstream", "downstream"))
        self.assertEqual(self.up.hidden_dim, 64 * 4)
        self.assertEqual(self.down.hidden_dim, 64 * 4)
        self.assertEqual(self.full.hidden_dim, 64)
        kinds = [layer.layer_type for layer in self.down._inner().layers]
        self.assertEqual(kinds, TYPES[CUT:])
        self.assertIsNotNone(self.up._inner().layers[1].ple)

    def whole_model_logits(self, prompt: list[int], steps: int) -> tuple[list[int], list]:
        """Greedy tokens and each step's last-position logits, prompt then one token at a time with a cache."""
        cache = self.full._new_cache()
        logits = self.full.model(mx.array([prompt]), cache=cache)[:, -1, :]
        tokens, rows = [], []
        for _ in range(steps):
            mx.eval(logits)
            rows.append(logits.astype(mx.float32))
            tokens.append(int(mx.argmax(logits, axis=-1).item()))
            logits = self.full.model(mx.array([[tokens[-1]]]), cache=cache)[:, -1, :]
        return tokens, rows

    def test_split_generation_matches(self) -> None:
        engine, up, down = self.engine, self.up, self.down
        prompt = [5, 17, 42, 9, 3, 77, 120, 64, 8, 31, 200, 11]
        steps = 8
        want_tokens, want_rows = self.whole_model_logits(prompt, steps)

        job = "j1"
        # Stage 0 prefill, as prefill_export: embed + layers, one handoff (the prompt is under one prefill step).
        slot = up._split_state(job, reset=True)
        slot.caches = up._new_cache()
        h = up._run_layers(up._embed(prompt), slot.caches)
        mx.eval(h)
        self.assertEqual(int(h.shape[-1]), up.hidden_dim)
        payload = engine.encode_handoff(
            flags=engine.FLAG_PREFILL_CHUNK | engine.FLAG_PREFILL_FINAL,
            seq_len=len(prompt), hidden_dim=up.hidden_dim, chunk_start=0, chunk_len=len(prompt),
            hiddens=engine.mx_to_wire(h[0]), prompt_tokens=prompt)
        slot.seq_len = len(prompt)
        down.ingest_prefill(payload, job)

        got_tokens, got_rows = [], []
        greedy = {"temperature": 0.0}
        round_payload = None
        for _ in range(steps):
            # A budget past `steps` keeps the job's state between rounds (the last round would drop it).
            r = down.split_round(round_payload, greedy, steps + 1, job)
            self.assertFalse(r["stop"])
            # The round sampled from the hidden it just ingested (the prompt's, on the first round).
            last_h = down._split_state(job).last_h
            got_rows.append(down._logits_from_hidden(last_h)[:, -1, :].astype(mx.float32))
            got_tokens.extend(r["tokens"])
            round_payload = up.decode_rows(r["send"], r["pos"], job)

        self.assertEqual(got_tokens, want_tokens)
        for step, (got, want) in enumerate(zip(got_rows, want_rows)):
            diff = float(mx.max(mx.abs(got - want)).item())
            self.assertEqual(diff, 0.0, f"step {step}: logits differ by {diff}")

    def test_ple_on_second_stage_is_refused(self) -> None:
        from mlx_split import qwen4_cut_error

        self.assertIn("PLE", qwen4_cut_error({"text_config": TEXT}, 1) or "")


if __name__ == "__main__":
    unittest.main()
