#!/usr/bin/env python3
"""Extract the MTP (next-token prediction) layer of a GLM-4.x MoE checkpoint into an MLX model dir.

MLX conversions drop the MTP layer (layer index == num_hidden_layers). This rebuilds it from the
original Hugging Face shard that holds `model.layers.<N>.*`, quantizes it, and writes
`<mlx_model_dir>/mtp.safetensors`, which mlx_engine.py loads to enable self-speculative decoding.

usage: extract-glm-mtp.py MLX_MODEL_DIR HF_SHARD.safetensors [HF_SHARD ...] [--bits 4] [--group-size 64]

For zai-org/GLM-4.7-Flash the layer lives in model-00048-of-00048.safetensors (1.3 GB).
Embeddings and the output head are shared with the main model and are not copied.
"""
import argparse
import copy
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
    import mlx_lm.models.glm4_moe_lite as G
    import mlx_engine as engine

    model, _ = load(a.model_dir, lazy=True)
    if type(model).__module__ != G.__name__:
        print(f"unsupported model type {type(model).__module__}; only glm4_moe_lite", file=sys.stderr)
        return 2
    n = model.args.num_hidden_layers
    prefix = f"model.layers.{n}."
    raw = {}
    for shard in a.shards:
        for k, v in mx.load(shard).items():
            if k.startswith(prefix):
                raw[k] = v
    if not raw:
        print(f"no {prefix}* tensors in the given shards", file=sys.stderr)
        return 2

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
    sanitized = G.Model(one).sanitize(dict(renamed))  # stacks experts, splits kv_b_proj into embed_q/unembed_out
    weights = [("layer." + k[len("model.layers.0."):], v) for k, v in sanitized.items() if k.startswith("model.layers.0.")]
    weights += [(name, raw[src]) for name, src in side.items()]

    head = engine.glm_mtp_head(model)
    head.load_weights(weights, strict=True)
    head.set_dtype(mx.bfloat16)
    if a.bits < 16:
        nn.quantize(head, group_size=a.group_size, bits=a.bits)
    params = dict(tree_flatten(head.parameters()))
    mx.eval(params)
    out = Path(a.model_dir) / engine.MTP_FILE
    meta = {"format": engine.MTP_FORMAT, "model_type": "glm4_moe_lite", "bits": str(a.bits),
            "group_size": str(a.group_size), "source_layer": str(n)}
    mx.save_safetensors(str(out), engine.mtp_export_names(params), meta)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {len(params)} tensors, bits={a.bits})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
