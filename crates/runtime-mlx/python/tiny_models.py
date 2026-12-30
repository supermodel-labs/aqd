"""Tiny random 4-bit MLX packages, one per architecture the engine serves, for tests that hold for every architecture
(test_mlx_split_parity, test_mlx_mtp_lossless).

Each `Arch` builds a package as `mlx_lm.convert -q` writes one (bf16, 4-bit where the shapes allow, a word-level
tokenizer), names a split point, and, if the engine drafts for it, writes a random draft head as the extractor would.
A random head drafts mostly wrong tokens, so the MTP tests exercise rejection and rollback on almost every round.
Adding an architecture to the engine means adding one `Arch` here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm.utils as lm_utils

    HAVE_MLX = True
except ImportError:
    HAVE_MLX = False

VOCAB = 320  # 256 byte tokens, the two specials, padding to a multiple of the quantization group
EOS = 256
GROUP = 64  # as every published 4-bit MLX package; aqd's exact multi-row kernels are built for it


def write_tokenizer(dest: Path) -> None:
    """A byte-level BPE with no merges (one token per byte), as real Qwen and Llama tokenizers are built: transformers
    picks Qwen's tokenizer class from the model type, and that class reads only a BPE tokenizer.json."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({ch: i for i, ch in enumerate(alphabet)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<eos>", "<pad>"])  # ids 256, 257
    tok.save(str(dest / "tokenizer.json"))
    (dest / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "<eos>",
        "pad_token": "<pad>",
        "chat_template": "{% for m in messages %}{{ m['content'] }} {% endfor %}",
    }))


def _never_stop(model) -> None:
    """Zero the output rows of the two specials: their logit is exactly 0 while the largest of the other random logits
    is positive, so greedy decoding never ends early (a random model can pick <eos> first and leave nothing to test)."""
    heads = [m for path, m in model.named_modules() if path.endswith("lm_head")]
    if not heads:  # tied embeddings: the embedding is the output head
        heads = [m for path, m in model.named_modules() if path.endswith("embed_tokens")]
    for head in heads:
        w = head.weight
        w[EOS : EOS + 2] = 0
        head.weight = w


def _save(dest: Path, model, config: dict) -> None:
    """Quantize with mlx_lm.convert's own routine, so each model's quant_predicate (Inkling keeps its embedding bf16,
    Qwen4 its routers, ...) shapes the package as it does a real conversion."""
    model.set_dtype(mx.bfloat16)
    _never_stop(model)
    model, config = lm_utils.quantize_model(model, {**config, "eos_token_id": EOS}, GROUP, 4)
    dest.mkdir(parents=True)
    lm_utils.save_model(dest, model)
    (dest / "config.json").write_text(json.dumps(config))
    write_tokenizer(dest)


def _save_head(model_dir: Path, head, meta: dict, quantize: Callable) -> None:
    import mlx_engine as engine
    from mlx.utils import tree_flatten

    head.set_dtype(mx.bfloat16)
    quantize(head)
    params = dict(tree_flatten(head.parameters()))
    mx.eval(params)
    meta = {"format": engine.MTP_FORMAT, "bits": "4", "group_size": str(GROUP), **meta}
    mx.save_safetensors(str(model_dir / engine.MTP_FILE), engine.mtp_export_names(params), meta)


def _loaded(model_dir: Path):
    from mlx_lm import load

    model, _ = load(str(model_dir), lazy=True)
    mx.random.seed(1)
    return model


# ---- llama (Llama 3.2) ----

LLAMA = dict(model_type="llama", hidden_size=128, num_hidden_layers=6, intermediate_size=256, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, vocab_size=VOCAB, rms_norm_eps=1e-5, rope_theta=500000.0,
             tie_word_embeddings=True)


def build_llama(dest: Path) -> None:
    from mlx_lm.models import llama

    mx.random.seed(0)
    _save(dest, llama.Model(llama.ModelArgs(**LLAMA)), dict(LLAMA))


# ---- qwen3_5 (Qwen3.8-27B dense, Qwen3.6-35B-A3B MoE) ----

def _q35_text(hidden: int, moe: bool) -> dict:
    text = dict(
        model_type="qwen3_5_moe_text" if moe else "qwen3_5_text", hidden_size=hidden, intermediate_size=256,
        num_hidden_layers=8, num_attention_heads=2, num_key_value_heads=1, head_dim=128, vocab_size=VOCAB,
        rms_norm_eps=1e-6, linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=64,
        linear_value_head_dim=64, linear_conv_kernel_dim=4, full_attention_interval=4, tie_word_embeddings=False,
        attn_output_gate=True, rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
    )
    if moe:
        text.update(num_experts=8, num_experts_per_tok=2, moe_intermediate_size=64, shared_expert_intermediate_size=64)
    return text


def build_qwen3_5(dest: Path, hidden: int = 256, moe: bool = False) -> None:
    from mlx_lm.models import qwen3_5

    mx.random.seed(0)
    text = _q35_text(hidden, moe)
    model_type = "qwen3_5_moe" if moe else "qwen3_5"
    model = qwen3_5.Model(qwen3_5.ModelArgs(model_type=model_type, text_config=dict(text)))
    _save(dest, model, {"model_type": model_type, "text_config": dict(text)})


def qwen3_5_head(model_dir: Path) -> None:
    """As mlx_mtp writes a qwen3_5 head: routers at 8 bits, the rest at 4."""
    import mlx_engine as engine

    head = engine.qwen_mtp_head(_loaded(model_dir))
    _save_head(model_dir, head, {"model_type": "qwen3_5", "router_bits": "8"},
               lambda h: engine.quantize_mtp_head(h, GROUP, 4))


# ---- qwen4_exp (Qwen4 MoE: hyper-connections, PLE n-gram embedding, QSA indexer) ----

QWEN4_LAYERS = 12
QWEN4_TEXT = dict(
    hidden_size=64, num_hidden_layers=QWEN4_LAYERS, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    vocab_size=VOCAB, rms_norm_eps=1e-6,
    layer_types=(["linear_attention"] * 3 + ["full_attention"]) * (QWEN4_LAYERS // 4),
    num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
    linear_conv_kernel_dim=4, hc_count=4, hc_lowrank=16, indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
    indexer_budget=8, indexer_compress_ratio=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=101,
    ple_embed_dim=128, ple_layer_ids=[2], eos_token_id=EOS,
    rope_parameters={"rope_theta": 10000000, "partial_rotary_factor": 0.25},
)


def have_qwen4() -> bool:
    return HAVE_MLX and lm_utils.MODEL_REMAPPING.get("qwen4_moe") == "qwen4_exp"


def build_qwen4(dest: Path) -> None:
    from mlx_lm.models import qwen4_exp

    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs(model_type="qwen4_moe", text_config=dict(QWEN4_TEXT)))
    _save(dest, model, {"model_type": "qwen4_moe", "text_config": dict(QWEN4_TEXT)})


def qwen4_head(model_dir: Path) -> None:
    import mlx_engine as engine

    head = engine.qwen4_mtp_head(_loaded(model_dir))
    _save_head(model_dir, head, {"model_type": "qwen4_exp"}, lambda h: engine.quantize_qwen4_mtp_head(h, GROUP, 4))


# ---- glm4_moe_lite (GLM-4.7-Flash: MLA attention, MoE after the first dense layer) ----

GLM = dict(
    model_type="glm4_moe_lite", hidden_size=128, num_hidden_layers=6, intermediate_size=256, moe_intermediate_size=64,
    n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2, first_k_dense_replace=1, n_group=1, topk_group=1,
    topk_method="noaux_tc", norm_topk_prob=True, routed_scaling_factor=1.8, num_attention_heads=4,
    num_key_value_heads=4, q_lora_rank=64, kv_lora_rank=64, qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=64,
    vocab_size=VOCAB, rms_norm_eps=1e-5, rope_theta=1000000, partial_rotary_factor=1.0, attention_bias=False,
    tie_word_embeddings=False, max_position_embeddings=4096, rope_scaling=None, num_nextn_predict_layers=1,
)


def build_glm(dest: Path) -> None:
    from mlx_lm.models import glm4_moe_lite

    mx.random.seed(0)
    _save(dest, glm4_moe_lite.Model(glm4_moe_lite.ModelArgs.from_dict(dict(GLM))), dict(GLM))


def glm_head(model_dir: Path) -> None:
    """As mlx_mtp writes one (and load_mtp rebuilds it): every quantizable layer at 4 bits."""
    import mlx_engine as engine

    head = engine.glm_mtp_head(_loaded(model_dir))
    _save_head(model_dir, head, {"model_type": "glm4_moe_lite"}, lambda h: nn.quantize(h, group_size=GROUP, bits=4))


# ---- inkling2_loop (Inkling 2: a looped core, attention residual blocks, DSpark drafter) ----

# Inkling's real width: split shards drop the vision tower, and transformers then validates the text config against
# its default vision config, which assumes 2304 (see BUGS "Inkling shards need hidden 2304").
INKLING_TEXT = dict(
    model_type="inkling2_loop_text", hidden_size=2304, num_hidden_layers=6, vocab_size=VOCAB, unpadded_vocab_size=EOS + 2,
    num_attention_heads=4, num_key_value_heads=2, head_dim=32, swa_num_attention_heads=4, swa_num_key_value_heads=2,
    swa_head_dim=32, sliding_window_size=16, local_layer_ids=[0, 2, 4], d_rel=8, rel_extent=64, log_scaling_n_floor=64,
    log_scaling_alpha=0.1, rms_norm_eps=1e-6, qk_l2_clip_threshold=22.627416997969522, rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4, n_layers_per_attn_res_block=2, n_routed_experts=8, num_experts_per_tok=2,
    intermediate_size=64, mlp_gate_softcap=4.0, mlp_up_softcap=25.0, route_scale=8.0, final_logit_softcapping=30.0,
    attn_res_normalize_values=True, use_value_norm_no_gamma=True, use_gate_bias=True, n_shared_experts=0,
    eos_token_id=EOS,
    # Layers [2, 4) run twice: 2 + 2 * 2 + 2 = 8 layer visits.
    loop_config={"core_start": 2, "core_end": 4, "num_passes": 2, "gate_rank": 8, "is_varloop": False},
)
# The drafter reads the inputs of visits 1, 4 and 6 and the final norm output (visit 8), like the real one's 5/23/41/48.
INKLING_MTP = dict(
    hidden_size=INKLING_TEXT["hidden_size"], num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    intermediate_size=256, rms_norm_eps=1e-6, rope_theta=1000000.0, local_layer_ids=[0], sliding_window_size=16,
    block_size=4, markov_rank=64, markov_head_type="rnn_hidden", target_layer_ids=[1, 4, 6, 8],
)


# A vision tower too, as published: transformers validates it against the text width, and the splitter must keep it
# on the first stage.
INKLING_VISION = dict(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, projection_hidden_dim=64,
                      posemb_grid_size=4, text_hidden_size=INKLING_TEXT["hidden_size"])


def build_inkling(dest: Path) -> None:
    from mlx_lm.models import inkling2

    mx.random.seed(0)
    args = inkling2.ModelArgs(model_type="inkling2_loop", text_config=dict(INKLING_TEXT),
                              vision_config=dict(INKLING_VISION))
    _save(dest, inkling2.Model(args), {"model_type": "inkling2_loop", "vision_config": dict(INKLING_VISION),
                                       "text_config": {**INKLING_TEXT, "mtp_config": INKLING_MTP}})


def inkling_head(model_dir: Path) -> None:
    """A random DSpark drafter with the tensor names and shapes Inkling's mtp.safetensors has (bf16, as published)."""
    import mlx_engine as engine

    m = INKLING_MTP
    d, r, i = m["hidden_size"], m["markov_rank"], m["intermediate_size"]
    q, kv, hd = m["num_attention_heads"] * m["head_dim"], m["num_key_value_heads"] * m["head_dim"], m["head_dim"]
    mx.random.seed(2)

    def w(*shape):
        return (mx.random.normal(shape) * shape[-1] ** -0.5).astype(mx.bfloat16)

    def norm(n):
        return (1.0 + 0.1 * mx.random.normal((n,))).astype(mx.bfloat16)

    weights = {
        "fuse_weight": w(m["num_hidden_layers"] + 1, len(m["target_layer_ids"])),
        "mask_embed": w(d), "norm.weight": norm(d),
        "markov_head.dflare_norm.weight": norm(d), "markov_head.hidden_out.weight": w(d, r),
        "markov_head.hidden_out.bias": w(d), "markov_head.markov_w1.weight": w(VOCAB, r),
        "markov_head.rnn_proj.weight": w(3 * r, 2 * d + 2 * r), "markov_head.rnn_proj.bias": w(3 * r),
    }
    for n in range(m["num_hidden_layers"]):
        p = f"layers.{n}."
        weights.update({
            p + "dflare_norm.weight": norm(d), p + "input_layernorm.weight": norm(d),
            p + "post_attention_layernorm.weight": norm(d),
            p + "mlp.gate_proj.weight": w(i, d), p + "mlp.up_proj.weight": w(i, d), p + "mlp.down_proj.weight": w(d, i),
            p + "self_attn.q_proj.weight": w(q, d), p + "self_attn.o_proj.weight": w(d, q),
            p + "self_attn.q_norm.weight": norm(hd), p + "self_attn.k_norm.weight": norm(hd),
            p + "self_attn.k_norm_ctx.weight": norm(hd),
            **{p + f"self_attn.{x}.weight": w(kv, d) for x in ("k_proj", "v_proj", "k_proj_ctx", "v_proj_ctx")},
        })
    mx.save_safetensors(str(model_dir / engine.MTP_FILE), weights, {"format": "pt"})


# ---- gemma4 (Gemma-4-26B-A4B: sliding + full attention, MoE, tied and softcapped head) ----

GEMMA4_TEXT = dict(
    model_type="gemma4_text", hidden_size=128, num_hidden_layers=6, intermediate_size=256, num_attention_heads=4,
    head_dim=32, global_head_dim=64, num_key_value_heads=2, num_global_key_value_heads=1, attention_k_eq_v=True,
    vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, hidden_size_per_layer_input=0, num_kv_shared_layers=0,
    # A window shorter than the parity prompt plus its decode steps, so the sliding layers' caches rotate.
    sliding_window=8, layer_types=["sliding_attention", "sliding_attention", "full_attention"] * 2,
    final_logit_softcapping=30.0, use_double_wide_mlp=False, enable_moe_block=True, num_experts=8, top_k_experts=2,
    moe_intermediate_size=64, tie_word_embeddings=True, rms_norm_eps=1e-6,
)


def have_gemma4() -> bool:
    if not HAVE_MLX:
        return False
    try:
        from mlx_lm.models import gemma4  # noqa: F401
    except ImportError:
        return False
    return True


def build_gemma4(dest: Path) -> None:
    from mlx_lm.models import gemma4

    mx.random.seed(0)
    model = gemma4.Model(gemma4.ModelArgs(model_type="gemma4", text_config=dict(GEMMA4_TEXT), vocab_size=VOCAB))
    _save(dest, model, {"model_type": "gemma4", "text_config": dict(GEMMA4_TEXT), "vocab_size": VOCAB})


# ---- registry ----

@dataclass(frozen=True)
class Arch:
    name: str
    build: Callable[[Path], None]
    n_layers: int
    cut: int
    write_head: Callable[[Path], None] | None = None
    available: Callable[[], bool] = lambda: HAVE_MLX
    env: dict = field(default_factory=dict)


ARCHS = [
    Arch("llama", build_llama, LLAMA["num_hidden_layers"], 3),
    # qwen3_5 cuts must sit on the 4-layer attention period (mlx_split.qwen35_cut_error).
    Arch("qwen3_5", build_qwen3_5, 8, 4, write_head=qwen3_5_head),
    Arch("qwen3_5_moe", lambda d: build_qwen3_5(d, moe=True), 8, 4, write_head=qwen3_5_head),
    # Qwen3.8-27B's width: the fused residual + RMSNorm kernel runs hidden // 4 threads, past Metal's 1024.
    Arch("qwen3_5_wide", lambda d: build_qwen3_5(d, hidden=5120), 8, 4),
    # Off the 4-layer pattern: qwen4_exp types layers from layer_types, which the splitter cuts per shard.
    Arch("qwen4_exp", build_qwen4, QWEN4_LAYERS, 6, write_head=qwen4_head, available=have_qwen4),
    Arch("glm4_moe_lite", build_glm, GLM["num_hidden_layers"], 3, write_head=glm_head),
    # Off the 3-layer pattern: each stage gets its layer kinds (and full-attention shapes) from layer_types.
    Arch("gemma4", build_gemma4, GEMMA4_TEXT["num_hidden_layers"], 4, available=have_gemma4),
    # Cut at the loop's end (the splitter refuses cuts inside the loop or off the residual block). DSpark is opt-in.
    Arch("inkling2_loop", build_inkling, INKLING_TEXT["num_hidden_layers"], 4, write_head=inkling_head,
         env={"AQD_DSPARK": "1"}),
]
