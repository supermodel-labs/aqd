#!/usr/bin/env python3
"""Write an MLX package's MTP head (`mtp.safetensors`) from the Hugging Face checkpoint it was converted from.

mlx_lm.convert drops a checkpoint's MTP weights: the `mtp.*` tensors of the Qwen3.5 family (qwen3_5, qwen3_5_moe) and
Qwen4 (qwen4_exp), and GLM-4.x's extra decoder layer at index num_hidden_layers (glm4_moe_lite). mlx_convert calls
write_head after converting, so a package carries its head; run this file to add one to a package converted earlier:

    mlx_mtp.py MLX_MODEL_DIR HF_CHECKPOINT_DIR_OR_SHARDS... [--bits 4] [--group-size 64]

Embeddings and the output head are shared with the main model and are not copied. mlx_engine.load_mtp reads the file.

- Qwen3.5 family: the checkpoint stores RMSNorm weights zero-centred (applied as 1 + w); mlx-lm uses plain weights, so
  every 1-D head weight is shifted by +1, as mlx-lm's sanitize does for the trunk. A MoE layer's fused
  experts.gate_up_proj is split into switch_mlp gate/up, and the router gates stay 8-bit like the trunk's.
- Qwen4: the head's decoder layer and mixer go through mlx-lm's own qwen4_exp sanitize (as trunk layer <first attention
  layer> and the trunk mixer), so they get the trunk's transforms (1 + w norms, expert split, block inject merged into
  the mix down); the pre-fc norms are zero-centred too. Quantized like the trunk: everything but the MoE router.
- GLM-4.x: the extra layer goes through mlx-lm's sanitize as a one-layer model (stacks experts, splits kv_b_proj).
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path


def checkpoint_shards(src: Path, prefix: str) -> list[Path]:
    """The safetensors files in a checkpoint dir that hold tensors under ``prefix`` (all of them without an index)."""
    index = src / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        return sorted({src / name for key, name in weight_map.items() if key.startswith(prefix)})
    return sorted(src.glob("*.safetensors"))


def _head_kind(model) -> str | None:
    import mlx_engine as engine

    if engine._is_qwen4_exp(model):
        return "qwen4_exp"
    if engine._is_q35(model):
        return "qwen3_5"
    if type(model).__module__.endswith(".glm4_moe_lite"):
        return "glm4_moe_lite"
    return None


def write_head(mlx_dir: Path, sources: list[Path], bits: int = 4, group_size: int = 64) -> Path | None:
    """Build the head of the model in ``mlx_dir`` from ``sources`` (a checkpoint dir, or safetensors files) and save it
    as ``mlx_dir/mtp.safetensors``. None when the model has no MLX head or the checkpoint carries none. ``bits`` 16
    keeps bf16."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    import aqd_settings  # noqa: F401  (mlx_engine reads aqd's settings at import; run from mlx_convert, aqd isn't there)
    import mlx_engine as engine

    model, _ = load(str(mlx_dir), lazy=True)
    kind = _head_kind(model)
    if kind is None:
        return None
    prefix = f"model.layers.{model.args.num_hidden_layers}." if kind == "glm4_moe_lite" else "mtp."
    files = [f for s in sources for f in (checkpoint_shards(s, prefix) if s.is_dir() else [s])]
    raw = {k: v for f in files for k, v in mx.load(str(f)).items() if k.startswith(prefix)}
    if not raw:
        return None

    build = {"qwen3_5": _qwen3_5, "qwen4_exp": _qwen4, "glm4_moe_lite": _glm}[kind]
    head, meta = build(model, raw, prefix, bits, group_size)
    params = dict(tree_flatten(head.parameters()))
    mx.eval(params)
    out = mlx_dir / engine.MTP_FILE
    meta = {"format": engine.MTP_FORMAT, "model_type": kind, "bits": str(bits), "group_size": str(group_size), **meta}
    mx.save_safetensors(str(out), engine.mtp_export_names(params), meta)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(params)} tensors, bits={bits})", flush=True)
    return out


def _qwen3_5(model, raw: dict, prefix: str, bits: int, group_size: int):
    import mlx.core as mx

    import mlx_engine as engine

    weights = []
    for k, v in raw.items():
        name = k[len(prefix):].replace("layers.0.", "layer.")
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
    if bits < 16:
        engine.quantize_mtp_head(head, group_size, bits)
    return head, {"router_bits": "8"}


def _qwen4(model, raw: dict, prefix: str, bits: int, group_size: int):
    import mlx.core as mx
    from mlx_lm.models.qwen4_exp import checkpoint

    import mlx_engine as engine

    lid = model.args.text.layer_types.index("full_attention")
    layer, trunk_like, weights = f"model.layers.{lid}.", {}, []
    for k, v in raw.items():
        name = k[len(prefix):]
        if name.startswith("layers.0."):
            trunk_like[f"model.language_model.layers.{lid}." + name[len("layers.0."):]] = v
        elif name.startswith("hyper_connection_mixer."):
            trunk_like["model.language_model." + name] = v
        elif name.startswith("pre_fc_norm_"):  # zero-centred RMSNorm weight
            weights.append((name, (v.astype(mx.float32) + 1.0).astype(mx.bfloat16)))
        else:
            weights.append((name, v.astype(mx.bfloat16)))
    for k, v in checkpoint.sanitize(model, trunk_like).items():
        if k.startswith(layer):
            weights.append(("layer." + k[len(layer):], v))
        elif k.startswith("model.hyper_connection_mixer."):
            weights.append((k[len("model."):], v))
        else:
            raise ValueError(f"unexpected tensor after sanitize: {k}")
    head = engine.qwen4_mtp_head(model)
    head.load_weights(weights, strict=True)
    if bits < 16:
        engine.quantize_qwen4_mtp_head(head, group_size, bits)
    return head, {}


def _glm(model, raw: dict, prefix: str, bits: int, group_size: int):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm.models.glm4_moe_lite as glm

    import mlx_engine as engine

    side = {
        "eh_proj.weight": prefix + "eh_proj.weight",
        "enorm.weight": prefix + "enorm.weight",
        "hnorm.weight": prefix + "hnorm.weight",
        "head_norm.weight": prefix + "shared_head.norm.weight",
    }
    shared = (".eh_proj.", ".enorm.", ".hnorm.", ".shared_head.", ".embed_tokens.")
    one = copy.deepcopy(model.args)
    one.num_hidden_layers = 1
    renamed = {k.replace(prefix, "model.layers.0."): v for k, v in raw.items() if not any(s in k for s in shared)}
    sanitized = glm.Model(one).sanitize(dict(renamed))
    weights = [("layer." + k[len("model.layers.0."):], v) for k, v in sanitized.items() if k.startswith("model.layers.0.")]
    weights += [(name, raw[src]) for name, src in side.items()]
    head = engine.glm_mtp_head(model)
    head.load_weights(weights, strict=True)
    head.set_dtype(mx.bfloat16)
    if bits < 16:
        nn.quantize(head, group_size=group_size, bits=bits)
    return head, {"source_layer": str(model.args.num_hidden_layers)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("sources", nargs="+", type=Path, help="the Hugging Face checkpoint dir, or its safetensors")
    parser.add_argument("--bits", type=int, default=4, help="4 or 8; 16 keeps bf16")
    parser.add_argument("--group-size", type=int, default=64)
    args = parser.parse_args()
    if write_head(args.model_dir, args.sources, args.bits, args.group_size) is None:
        print("no MTP head: the model has no MLX head, or the checkpoint carries none")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
