#!/usr/bin/env python3
"""Extract the MTP (next-token prediction) head of a Qwen3.5-family checkpoint (model_type qwen3_5,
e.g. Qwen3.8-27B, or the MoE qwen3_5_moe, e.g. Qwen3.6-35B-A3B) or a Qwen4 MoE checkpoint (qwen4_exp, e.g.
Qwen4-35B-A3B) into an MLX model dir.

MLX conversions drop the `mtp.*` tensors. This rebuilds the head from the original Hugging Face
shard that holds them, quantizes it, and writes `<mlx_model_dir>/mtp.safetensors`, which
mlx_engine.py loads to enable self-speculative decoding.

usage: extract-qwen-mtp.py MLX_MODEL_DIR HF_SHARD.safetensors [HF_SHARD ...] [--bits 4] [--group-size 64]

For Qwen/Qwen3.8-27B the head lives in model-00018-of-00018.safetensors (3.4 GB); for
Qwen/Qwen3.6-35B-A3B in model-00025/00026-of-00026 (the MoE layer's fused experts.gate_up_proj is
split into switch_mlp gate/up, and the router gates stay 8-bit like the trunk's).
The checkpoint stores RMSNorm weights zero-centred (applied as 1 + w); mlx-lm uses plain
weights, so every 1-D MTP weight is shifted by +1, as mlx-lm's sanitize does for the trunk.
Embeddings and the output head are shared with the main model and are not copied.

Qwen4 (mtp.* in model-00031..33-of-00033): the head's decoder layer and mixer go through mlx-lm's own qwen4_exp
sanitize (as trunk layer <first attention layer> and the trunk mixer), so they get the trunk's transforms (1 + w norms,
expert split, block inject merged into the mix down); the pre-fc norms are zero-centred too. Quantized like
mlx_lm.convert quantizes the trunk: everything but the MoE router.
"""
import argparse
import sys
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent.parent / "crates" / "runtime-mlx" / "python"
sys.path.insert(0, str(ENGINE_DIR))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--bits", type=int, default=4, help="4 or 8; 16 keeps bf16")
    ap.add_argument("--group-size", type=int, default=64)
    a = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_lm import load
    import mlx_engine as engine

    model, _ = load(a.model_dir, lazy=True)
    qwen4 = engine._is_qwen4_exp(model)
    if not engine._is_q35(model) and not qwen4:
        print(f"unsupported model type {type(model).__module__}; only qwen3_5 / qwen3_5_moe / qwen4_exp", file=sys.stderr)
        return 2
    raw = {}
    for shard in a.shards:
        for k, v in mx.load(shard).items():
            if k.startswith("mtp."):
                raw[k] = v
    if not raw:
        print("no mtp.* tensors in the given shards", file=sys.stderr)
        return 2
    if qwen4:
        return write_qwen4(a, model, raw)
    weights = []
    for k, v in raw.items():
        name = k[len("mtp."):].replace("layers.0.", "layer.")
        if v.ndim == 1:  # zero-centred RMSNorm weight
            v = v.astype(mx.float32) + 1.0
        if name.endswith("mlp.experts.gate_up_proj"):  # MoE: [E, 2I, D] -> gate, up
            mid = v.shape[-2] // 2
            pre = name[: -len("experts.gate_up_proj")]
            weights.append((pre + "switch_mlp.gate_proj.weight", v[..., :mid, :].astype(mx.bfloat16)))
            weights.append((pre + "switch_mlp.up_proj.weight", v[..., mid:, :].astype(mx.bfloat16)))
            continue
        if name.endswith("mlp.experts.down_proj"):
            name = name[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"
        weights.append((name, v.astype(mx.bfloat16)))

    head = engine.qwen_mtp_head(model)
    head.load_weights(weights, strict=True)
    if a.bits < 16:
        engine.quantize_mtp_head(head, a.group_size, a.bits)
    params = dict(tree_flatten(head.parameters()))
    mx.eval(params)
    out = Path(a.model_dir) / engine.MTP_FILE
    meta = {"format": engine.MTP_FORMAT, "model_type": "qwen3_5", "bits": str(a.bits), "router_bits": "8",
            "group_size": str(a.group_size)}
    mx.save_safetensors(str(out), engine.mtp_export_names(params), meta)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(params)} tensors, bits={a.bits})")
    return 0


def write_qwen4(a, model, raw: dict) -> int:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.models.qwen4_exp import checkpoint
    import mlx_engine as engine

    lid = model.args.text.layer_types.index("full_attention")
    layer, trunk_like, own = f"model.layers.{lid}.", {}, []
    for k, v in raw.items():
        name = k[len("mtp."):]
        if name.startswith("layers.0."):
            trunk_like[f"model.language_model.layers.{lid}." + name[len("layers.0."):]] = v
        elif name.startswith("hyper_connection_mixer."):
            trunk_like["model.language_model." + name] = v
        elif name.startswith("pre_fc_norm_"):  # zero-centred RMSNorm weight
            own.append((name, (v.astype(mx.float32) + 1.0).astype(mx.bfloat16)))
        else:
            own.append((name, v.astype(mx.bfloat16)))
    weights = list(own)
    for k, v in checkpoint.sanitize(model, trunk_like).items():
        if k.startswith(layer):
            weights.append(("layer." + k[len(layer):], v))
        elif k.startswith("model.hyper_connection_mixer."):
            weights.append((k[len("model."):], v))
        else:
            raise SystemExit(f"unexpected tensor after sanitize: {k}")

    head = engine.qwen4_mtp_head(model)
    head.load_weights(weights, strict=True)
    if a.bits < 16:
        engine.quantize_qwen4_mtp_head(head, a.group_size, a.bits)
    params = dict(tree_flatten(head.parameters()))
    mx.eval(params)
    out = Path(a.model_dir) / engine.MTP_FILE
    meta = {"format": engine.MTP_FORMAT, "model_type": "qwen4_exp", "bits": str(a.bits), "group_size": str(a.group_size)}
    mx.save_safetensors(str(out), engine.mtp_export_names(params), meta)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(params)} tensors, bits={a.bits})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
