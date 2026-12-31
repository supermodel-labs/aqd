#!/usr/bin/env python3
"""Slice an MLX (safetensors) package into two physical layer shards."""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path
from typing import Iterable

TensorBlob = dict


TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
)


NESTED_CONFIG_KEYS = ("text_config", "llm_config", "language_config", "decoder_config")
# mlx_engine.MTP_FILE (this script runs without the engine).
MTP_FILE = "mtp.safetensors"


def load_config(model_dir: Path) -> dict:
    path = model_dir / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def config_sections(config: dict) -> list[dict]:
    """Qwen3.5 / VL packages nest the transformer under text_config."""
    sections: list[dict] = []
    for key in NESTED_CONFIG_KEYS:
        nested = config.get(key)
        if isinstance(nested, dict):
            sections.append(nested)
    sections.append(config)
    return sections


def first_positive_int(config: dict, keys: tuple[str, ...]) -> int | None:
    for section in config_sections(config):
        for key in keys:
            value = section.get(key)
            if isinstance(value, int) and value > 0:
                return value
    return None


def n_layers_from_config(config: dict) -> int:
    value = first_positive_int(config, ("num_hidden_layers", "n_layers", "num_layers"))
    if value is None:
        raise SystemExit("config.json missing num_hidden_layers")
    return value


def hidden_dim_from_config(config: dict) -> int:
    value = first_positive_int(config, ("hidden_size", "dim", "n_embd"))
    if value is None:
        raise SystemExit("config.json missing hidden_size")
    return value


def kv_layers_from_config(config: dict) -> list[int] | None:
    for section in config_sections(config):
        types = section.get("layer_types")
        if not isinstance(types, list) or not types:
            continue
        layers = [index for index, kind in enumerate(types) if kind == "full_attention"]
        if layers:
            return layers
    return None


def kv_elems_from_config(config: dict) -> list[int] | None:
    """KV elements (K + V) each layer caches per token, from layer_types and each kind's head geometry, as gguf-shard
    writes kv_elems_per_layer: linear-attention layers cache none, sliding and full layers their heads × head size × 2.
    Gemma 4's full layers have their own geometry (global_head_dim, and num_global_key_value_heads when K and V share
    weights). None without layer_types: the manifest's uniform fields describe the model then."""
    for section in config_sections(config):
        types = section.get("layer_types")
        if not isinstance(types, list) or not types:
            continue
        n_kv_heads = first_positive_int(section, ("num_key_value_heads", "n_kv_heads")) or 1
        n_heads = first_positive_int(section, ("num_attention_heads", "n_heads")) or n_kv_heads
        hidden = first_positive_int(section, ("hidden_size", "dim", "n_embd")) or 0
        head_dim = first_positive_int(section, ("head_dim",)) or max(hidden // n_heads, 1)
        global_head_dim = first_positive_int(section, ("global_head_dim",)) or head_dim
        global_kv_heads = first_positive_int(section, ("num_global_key_value_heads",))
        shared_kv = bool(section.get("attention_k_eq_v")) and global_kv_heads is not None
        elems = []
        for kind in types:
            if kind == "linear_attention":
                elems.append(0)
            elif kind == "full_attention":
                elems.append((global_kv_heads if shared_kv else n_kv_heads) * global_head_dim * 2)
            else:
                elems.append(n_kv_heads * head_dim * 2)
        return elems
    return None


def inkling_geometry(config: dict) -> tuple[int, int, int] | None:
    """(core_start, core_end, block) for an Inkling loop, else None."""
    if config.get("model_type") != "inkling2_loop":
        return None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    loop = text.get("loop_config") if isinstance(text, dict) else None
    if not isinstance(loop, dict):
        return None
    try:
        core_start = int(loop["core_start"])
        core_end = int(loop["core_end"])
        block = int(text.get("n_layers_per_attn_res_block") or 6)
    except (KeyError, TypeError, ValueError):
        return None
    if core_start < 0 or core_end <= core_start or block < 1:
        return None
    return core_start, core_end, block


def bank_block_count(boundary: int, core_start: int, core_end: int, block: int) -> int:
    """Residual blocks exported with the hidden state at a layer boundary.

    Matches the GGUF split: prefix block-starts before the loop, and once the
    boundary is at or past the loop, one pass of the loop's block-starts plus
    any coda block-starts before the boundary.
    """

    def starts(lo: int, hi: int) -> int:
        if hi <= lo:
            return 0
        first = lo + (block - lo % block) % block
        if first >= hi:
            return 0
        return 1 + (hi - 1 - first) // block

    count = starts(0, min(boundary, core_start))
    if boundary >= core_end:
        count += starts(core_start, core_end)
        count += starts(core_end, boundary)
    return count


def inkling_cut_error(config: dict, cut: int) -> str | None:
    geometry = inkling_geometry(config)
    if geometry is None:
        return None
    core_start, core_end, block = geometry
    if cut % block != 0:
        return f"Inkling split layer {cut} must be a multiple of the residual block ({block})"
    if core_start < cut < core_end:
        return f"Inkling split layer {cut} cuts the loop [{core_start}, {core_end})"
    return None


def qwen35_cut_error(config: dict, cut: int) -> str | None:
    """mlx-lm's qwen3_5 types each layer from its index ((i + 1) % full_attention_interval), not from layer_types, and a
    shard numbers its layers from 0: a cut off that period builds the second stage with the wrong layer kinds."""
    if not str(config.get("model_type", "")).startswith("qwen3_5"):
        return None
    for section in config_sections(config):
        interval = section.get("full_attention_interval")
        if isinstance(interval, int) and interval > 1 and cut % interval:
            return f"split layer {cut} must be a multiple of full_attention_interval ({interval})"
    return None


def qwen4_text_config(config: dict) -> dict | None:
    """The text config of a hyper-connection Qwen (qwen4_exp; Qwen4 MoE loads into it), else None."""
    for section in config_sections(config):
        if isinstance(section.get("hc_count"), int) and section["hc_count"] > 1:
            return section
    return None


def qwen4_cut_error(config: dict, cut: int) -> str | None:
    """A cut both stages of a qwen4_exp split can run.

    PLE layers read the token ids, which only the first stage has. Each stage's model takes its masks from its first
    attention and first deltanet layer, so both kinds must be on each side.
    """
    text = qwen4_text_config(config)
    if text is None:
        return None
    ple = [int(i) for i in text.get("ple_layer_ids") or []]  # counted from 1
    if ple and cut < max(ple):
        return f"split layer {cut} puts PLE layer {max(ple) - 1} on the second stage; cut at {max(ple)} or later"
    types = text.get("layer_types")
    if isinstance(types, list):
        for lo, hi in ((0, cut), (cut, len(types))):
            kinds = {"linear" if kind == "linear_attention" else "attention" for kind in types[lo:hi]}
            if kinds != {"linear", "attention"}:
                return f"split layer {cut}: layers [{lo}, {hi}) need both an attention and a deltanet layer"
    return None


def gemma4_cut_error(config: dict, cut: int) -> str | None:
    """Gemma 4 splits only without per-layer inputs (every layer reads every token id, which only the first stage
    has) and without KV-shared layers (they read earlier layers' caches): Gemma-4-26B-A4B, not E2B/E4B.
    Missing fields take mlx-lm's gemma4_text defaults, which have both."""
    if not str(config.get("model_type", "")).startswith("gemma4"):
        return None
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    if text.get("hidden_size_per_layer_input", 256):
        return f"split layer {cut}: Gemma 4 per-layer inputs need the token ids on every stage; this model can't be split"
    if text.get("num_kv_shared_layers", 20):
        return f"split layer {cut}: Gemma 4 KV-shared layers read earlier layers' caches; this model can't be split"
    return None


def apply_shard_layers(config: dict, layer_start: int, layer_end: int) -> dict:
    """A shard's config: its layer count, and the per-layer lists cut to its layers (local indexes)."""
    shard_config = json.loads(json.dumps(config))
    n_layers = n_layers_from_config(config)
    for section in config_sections(shard_config):
        if isinstance(section.get("num_hidden_layers"), int):
            section["num_hidden_layers"] = layer_end - layer_start + 1
        types = section.get("layer_types")
        if isinstance(types, list) and len(types) == n_layers:
            section["layer_types"] = types[layer_start : layer_end + 1]
        ple = section.get("ple_layer_ids")  # counted from 1
        if isinstance(ple, list):
            section["ple_layer_ids"] = [i - layer_start for i in ple if layer_start < i <= layer_end + 1]
        # DeepSeek-style MoE (GLM-4.7-Flash): layers below first_k_dense_replace are dense, then every
        # moe_layer_freq-th layer is MoE. A shard numbers its layers from 0, so shift the boundary with them.
        dense = section.get("first_k_dense_replace")
        if isinstance(dense, int):
            freq = int(section.get("moe_layer_freq") or 1)
            if freq != 1 and layer_start % freq:
                raise SystemExit(f"split layer {layer_start} is not a multiple of moe_layer_freq {freq}")
            section["first_k_dense_replace"] = max(0, dense - layer_start)
    return shard_config


def list_safetensors(model_dir: Path) -> list[Path]:
    """The model's weight files. The MTP head (mtp.safetensors) stays at the package root for the engine, not in a slice."""
    files = sorted(p for p in model_dir.glob("*.safetensors") if p.name != MTP_FILE)
    if not files:
        raise SystemExit(f"no .safetensors files in {model_dir}")
    return files


def read_safetensors_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len))
    if not isinstance(header, dict):
        raise SystemExit(f"invalid safetensors header in {path}")
    return header_len, header


def iter_tensors(model_dir: Path):
    """Yield (name, blob) without decoding dtypes.

    MLX 4-bit packages keep embeddings/scales as BF16. numpy's safetensors
    loader cannot construct those arrays (`data type 'bfloat16' not understood`).
    """
    for path in list_safetensors(model_dir):
        header_len, header = read_safetensors_header(path)
        header.pop("__metadata__", None)
        data_start = 8 + header_len
        with path.open("rb") as handle:
            for key, info in header.items():
                if not isinstance(info, dict):
                    continue
                start, end = info["data_offsets"]
                handle.seek(data_start + start)
                blob = handle.read(end - start)
                if len(blob) != end - start:
                    raise SystemExit(f"truncated tensor {key} in {path}")
                yield key, {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "data": blob,
                }


def safetensors_metadata(model_dir: Path) -> dict[str, str] | None:
    _, header = read_safetensors_header(list_safetensors(model_dir)[0])
    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        return None
    return {str(key): str(value) for key, value in meta.items()}


def save_safetensors(path: Path, tensors: dict[str, TensorBlob], metadata: dict[str, str] | None = None) -> None:
    header: dict = {}
    if metadata:
        header["__metadata__"] = metadata
    blobs: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        tensor = tensors[key]
        data = bytes(tensor["data"])
        header[key] = {
            "dtype": tensor["dtype"],
            "shape": list(tensor["shape"]),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((8 - (len(encoded) % 8)) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for blob in blobs:
            handle.write(blob)


def layer_index(key: str) -> int | None:
    marker = "layers."
    if marker not in key:
        return None
    rest = key.split(marker, 1)[1]
    head = rest.split(".", 1)[0]
    if head.isdigit():
        return int(head)
    return None


def _remap_quant_paths(config: dict, offset: int, layer_start: int, layer_end: int) -> None:
    """Keep this shard's quant entries and point them at local layer indexes."""
    quant = config.get("quantization")
    if not isinstance(quant, dict):
        return
    remapped = {}
    for key, value in quant.items():
        if not isinstance(key, str):
            remapped[key] = value
            continue
        idx = layer_index(key)
        if idx is not None and not (layer_start <= idx <= layer_end):
            continue
        remapped[remap_layer_key(key, offset)] = value
    config["quantization"] = remapped


def remap_layer_key(key: str, offset: int) -> str:
    idx = layer_index(key)
    if idx is None:
        return key
    return key.replace(f"layers.{idx}.", f"layers.{idx - offset}.", 1)


def classify_key(key: str, cut: int, n_layers: int) -> str | None:
    """Return 'up', 'down', or 'both'.

    mlx-lm instantiates the full architecture for every shard (Llama always
    constructs ``model.norm``). Final RMSNorm is tiny and unused on the
    upstream stage of a physical split, but the tensor must be in both shards so
    ``load()`` succeeds. ``lm_head`` stays downstream (tied models omit it).
    """
    idx = layer_index(key)
    if idx is not None:
        if idx < 0 or idx >= n_layers:
            return None
        return "up" if idx < cut else "down"
    lowered = key.lower()
    if "embed_tokens" in lowered or lowered.endswith("tok_embeddings.weight"):
        return "both"
    if "lm_head" in lowered or lowered.endswith("output.weight"):
        return "down"
    if ".norm." in lowered or lowered.endswith("model.norm.weight") or "output_norm" in lowered:
        if "layers." in lowered:
            return None
        return "both"
    if "rotary" in lowered or "rope" in lowered:
        return "both"
    return "both"


def copy_tokenizer(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for name in TOKENIZER_FILES:
        file = src / name
        if file.is_file():
            shutil.copy2(file, dest / name)


def write_shard(
    src: Path,
    dest: Path,
    tensors: dict,
    config: dict,
    *,
    role: str,
    layer_start: int,
    layer_end: int,
    n_layers: int,
    remap_offset: int,
    metadata: dict[str, str] | None = None,
) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    remapped = {remap_layer_key(key, remap_offset): value for key, value in tensors.items()}
    save_safetensors(dest / "model.safetensors", remapped, metadata)
    shard_config = apply_shard_layers(config, layer_start, layer_end)
    shard_config["aqd_engine"] = "mlx"
    shard_config["aqd_role"] = role
    shard_config["aqd_layer_start"] = layer_start
    shard_config["aqd_layer_end"] = layer_end
    shard_config["aqd_global_layers"] = n_layers
    _remap_quant_paths(shard_config, remap_offset, layer_start, layer_end)
    if inkling_geometry(shard_config) is not None:
        # Text-only shards. A partial vision tower does not load.
        shard_config.pop("vision_config", None)
    (dest / "config.json").write_text(json.dumps(shard_config, indent=2) + "\n", encoding="utf-8")
    copy_tokenizer(src, dest)


def split_model(model_dir: Path, out_dir: Path, cut: int | None) -> dict:
    config = load_config(model_dir)
    n_layers = n_layers_from_config(config)
    hidden_dim = hidden_dim_from_config(config)
    if cut is None:
        cut = (n_layers + 1) // 2
    if cut < 1 or cut >= n_layers:
        raise SystemExit(f"split layer {cut} out of range for {n_layers} layers")
    cut_error = (inkling_cut_error(config, cut) or qwen4_cut_error(config, cut) or qwen35_cut_error(config, cut)
                 or gemma4_cut_error(config, cut))
    if cut_error:
        raise SystemExit(cut_error)

    metadata = safetensors_metadata(model_dir)
    drop_vision = inkling_geometry(config) is not None
    up: dict = {}
    down: dict = {}
    for key, tensor in iter_tensors(model_dir):
        if drop_vision and ("vision_tower" in key or ".visual." in key):
            continue
        side = classify_key(key, cut, n_layers)
        if side in ("up", "both"):
            up[key] = tensor
        if side in ("down", "both"):
            down[key] = tensor

    out_dir.mkdir(parents=True, exist_ok=True)
    up_name = f"layers-0-{cut}"
    down_name = f"layers-{cut}-{n_layers}"
    write_shard(
        model_dir,
        out_dir / up_name,
        up,
        config,
        role="upstream",
        layer_start=0,
        layer_end=cut - 1,
        n_layers=n_layers,
        remap_offset=0,
        metadata=metadata,
    )
    write_shard(
        model_dir,
        out_dir / down_name,
        down,
        config,
        role="downstream",
        layer_start=cut,
        layer_end=n_layers - 1,
        n_layers=n_layers,
        remap_offset=cut,
        metadata=metadata,
    )

    up_bytes = (out_dir / up_name / "model.safetensors").stat().st_size
    down_bytes = (out_dir / down_name / "model.safetensors").stat().st_size
    full_bytes = sum(path.stat().st_size for path in list_safetensors(model_dir))
    n_kv_heads = first_positive_int(config, ("num_key_value_heads", "n_kv_heads")) or 1
    n_attn_heads = first_positive_int(config, ("num_attention_heads", "n_heads")) or n_kv_heads
    head_dim = first_positive_int(config, ("head_dim",)) or (hidden_dim // max(n_attn_heads, 1))
    kv_layers = kv_layers_from_config(config)
    result = {
        "n_layers": n_layers,
        "hidden_dim": hidden_dim,
        "n_kv_heads": n_kv_heads,
        "n_attn_heads": n_attn_heads,
        "head_dim": head_dim,
        "cut": cut,
        "full_bytes": full_bytes,
        "shards": [
            {
                "path": f"{up_name}/model.safetensors",
                "dir": up_name,
                "layer_start": 0,
                "layer_end": cut - 1,
                "bytes": up_bytes,
                "shard_kind": "layer_slice",
            },
            {
                "path": f"{down_name}/model.safetensors",
                "dir": down_name,
                "layer_start": cut,
                "layer_end": n_layers - 1,
                "bytes": down_bytes,
                "shard_kind": "layer_slice",
            },
        ],
    }
    if kv_layers:
        result["kv_layers"] = kv_layers
    kv_elems = kv_elems_from_config(config)
    if kv_elems:
        result["kv_elems_per_layer"] = kv_elems
    return result


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split-layer", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = split_model(Path(args.model_dir), Path(args.out_dir), args.split_layer)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
