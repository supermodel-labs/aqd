#!/usr/bin/env python3
"""Download a Hugging Face checkpoint and convert it to MLX 4-bit.

Do not ingest bitsandbytes (bnb-4bit) repos — those are CUDA-only. Quantization
is applied here with mlx_lm.convert (group-wise MLX 4-bit, same family Exo uses).
If the ingest repo is already an MLX package, snapshot it without converting.
A checkpoint's MTP head, which mlx_lm.convert drops, is written beside the
weights as mtp.safetensors (mlx_mtp).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from mlx_mtp import write_head
from mlx_quant import preserves_source_quant

from huggingface_hub import snapshot_download


MLX_SNAPSHOT_GLOBS = (
    "config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.model",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "generation_config.json",
    "model-package.json",
    "README.md",
    "tokenizer-compat/*",
)

# Repos whose root tokenizer needs remote code (Qwen4: tiktoken + a Python chat encoder) ship a standard
# tokenizers + Jinja set under this folder. MLX and aqd load that one.
COMPAT_TOKENIZER_DIR = "tokenizer-compat"


def promote_compat_tokenizer(model_dir: Path) -> bool:
    """With no root tokenizer.json, use the repo's tokenizer-compat/ files in its place (tokenizer_config.json too:
    the root one names a remote-code class). True when promoted."""
    compat = model_dir / COMPAT_TOKENIZER_DIR
    if (model_dir / "tokenizer.json").is_file() or not (compat / "tokenizer.json").is_file():
        return False
    for source in compat.iterdir():
        if source.is_file():
            shutil.copy2(source, model_dir / source.name)
    return True


def read_config(model_dir: Path) -> dict:
    path = model_dir / "config.json"
    if not path.is_file():
        raise SystemExit(f"missing config.json in {model_dir}")
    return json.loads(path.read_text(encoding="utf-8"))


def is_bitsandbytes(config: dict) -> bool:
    quant = config.get("quantization_config") or config.get("quantization") or {}
    method = str(quant.get("quant_method") or quant.get("quant_method") or "").lower()
    return "bitsandbytes" in method or "bnb" in method


def is_mlx_quantized(config: dict) -> bool:
    quant = config.get("quantization") or config.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return False
    bits = quant.get("bits")
    return isinstance(bits, int) and bits > 0 and "quant_method" not in quant


def snapshot(repo: str, dest: Path, revision: str | None) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo,
        local_dir=str(dest),
        revision=revision,
        allow_patterns=list(MLX_SNAPSHOT_GLOBS),
    )
    return dest


def convert_to_mlx(src: Path, dest: Path, q_bits: int, *, quantize: bool) -> None:
    """Load ``src`` with mlx-lm and save an MLX package.

    ``quantize=False`` keeps a ModelOpt NVFP4/MXFP8 checkpoint. Passing a dtype
    outside mlx-lm's cast list skips the bfloat16 cast, which would rewrite
    float8 NVFP4 scales.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    from mlx_lm.convert import convert
    from mlx_quant import install_packed_quant_infer, reset_recorded_quant

    install_packed_quant_infer()
    reset_recorded_quant()
    kwargs: dict = {
        "hf_path": str(src),
        "mlx_path": str(dest),
        "quantize": quantize,
    }
    if quantize:
        kwargs["q_bits"] = q_bits
        print(f"mlx_lm.convert --hf-path {src} --mlx-path {dest} -q --q-bits {q_bits}", flush=True)
    else:
        kwargs["dtype"] = "keep"
        print(f"mlx_lm.convert --hf-path {src} --mlx-path {dest} (keep source quant)", flush=True)
    convert(**kwargs)


def _chat_template_from_config(config: dict):
    tmpl = config.get("chat_template") if isinstance(config, dict) else None
    if isinstance(tmpl, str) and tmpl.strip():
        return tmpl
    if isinstance(tmpl, list):
        for item in tmpl:
            if not isinstance(item, dict):
                continue
            body = item.get("template")
            if isinstance(body, str) and body.strip() and item.get("name") in (None, "default"):
                return body
        for item in tmpl:
            if isinstance(item, dict) and isinstance(item.get("template"), str) and item["template"].strip():
                return item["template"]
    return None


def restore_tokenizer_artifacts(src: Path, dest: Path) -> None:
    """Keep HF chat/stop metadata that mlx_lm.convert may drop."""
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
        source = src / name
        target = dest / name
        if source.is_file() and not target.is_file():
            shutil.copy2(source, target)
    src_cfg_path = src / "tokenizer_config.json"
    dest_cfg_path = dest / "tokenizer_config.json"
    if not src_cfg_path.is_file() or not dest_cfg_path.is_file():
        return
    try:
        src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
        dest_cfg = json.loads(dest_cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(src_cfg, dict) or not isinstance(dest_cfg, dict):
        return
    src_tmpl = _chat_template_from_config(src_cfg)
    if src_tmpl and not _chat_template_from_config(dest_cfg):
        dest_cfg["chat_template"] = src_tmpl
        dest_cfg_path.write_text(json.dumps(dest_cfg, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-path", required=True, help="Hugging Face repo id (BF16/F16 or already-MLX)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--q-bits", type=int, default=4, help="0 = keep bf16/f16; 4 = MLX 4-bit (Exo-class)")
    parser.add_argument("--revision", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    mlx_dir = out_dir / "mlx"
    if (mlx_dir / "config.json").is_file() and any(mlx_dir.glob("*.safetensors")):
        mlx_config = read_config(mlx_dir)
        bits = (mlx_config.get("quantization") or {}).get("bits") if isinstance(mlx_config.get("quantization"), dict) else None
        if is_mlx_quantized(mlx_config) and isinstance(bits, int):
            tag = f"{bits}bit"
        elif args.q_bits <= 0:
            tag = "bf16"
        else:
            tag = f"{args.q_bits}bit"
        print(json.dumps({"mlx_dir": str(mlx_dir), "tag": tag}))
        return

    raw_dir = out_dir / ".hf-src"
    if not (raw_dir / "config.json").is_file():
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        snapshot(args.hf_path, raw_dir, args.revision)
    if not (raw_dir / "tokenizer.json").is_file():
        # An earlier download (before tokenizer-compat/ was fetched) or a compat-only repo.
        snapshot_download(repo_id=args.hf_path, local_dir=str(raw_dir), revision=args.revision,
                          allow_patterns=[f"{COMPAT_TOKENIZER_DIR}/*"])
    if promote_compat_tokenizer(raw_dir):
        print(f"tokenizer: using {COMPAT_TOKENIZER_DIR}/ (the root tokenizer needs remote code)", flush=True)
    config = read_config(raw_dir)
    if is_bitsandbytes(config):
        raise SystemExit(
            f"{args.hf_path} is bitsandbytes 4-bit (CUDA). MLX cannot load it.\n"
            "Ingest the original BF16 repo (e.g. meta-llama/Llama-3.2-3B-Instruct) "
            "or an mlx-community 4-bit package, then convert with --q-bits 4."
        )
    if mlx_dir.exists():
        shutil.rmtree(mlx_dir)
    if is_mlx_quantized(config):
        shutil.copytree(raw_dir, mlx_dir)
        tag = "4bit"
    elif preserves_source_quant(config):
        # Already NVFP4/MXFP8. -q would affine-quantize the bfloat16 trunk.
        convert_to_mlx(raw_dir, mlx_dir, args.q_bits, quantize=False)
        restore_tokenizer_artifacts(raw_dir, mlx_dir)
        tag = "nvfp4"
    elif args.q_bits <= 0:
        shutil.copytree(raw_dir, mlx_dir)
        write_head(mlx_dir, [raw_dir], bits=16)
        tag = "bf16"
    else:
        convert_to_mlx(raw_dir, mlx_dir, args.q_bits, quantize=True)
        restore_tokenizer_artifacts(raw_dir, mlx_dir)
        write_head(mlx_dir, [raw_dir], bits=args.q_bits)
        tag = f"{args.q_bits}bit"

    shutil.rmtree(raw_dir, ignore_errors=True)
    print(json.dumps({"mlx_dir": str(mlx_dir), "tag": tag}))


if __name__ == "__main__":
    main()
