"""Load mixed NVFP4 / MXFP8 checkpoints and remember each layer's mode.

Inkling 2 Mini stores NVFP4 expert scales as float8 e4m3. mlx 0.32 loads that
safetensors dtype as uint8, and stock ``infer_quant_config`` then picks NVFP4.
A floating float8 scale dtype takes the affine branch instead, and the NVFP4
tensor scale is rejected. This patch keeps group-16 float8 scales on NVFP4.
MXFP8 experts (uint8 scales, group 32) already infer correctly.

The patch records the mode used for each quantized module so the saved
``config.json`` reloads without guessing. Catalog convert also skips affine
``-q`` for a ModelOpt checkpoint, which would requantize the bfloat16 trunk.
"""

from __future__ import annotations

_installed = False
_recorded: dict[str, dict] = {}


def dtype_name(dtype: object) -> str:
    return str(getattr(dtype, "name", dtype)).lower()


def nvfp4_from_float8_scales(scales_dtype_name: str, bits: int, group_size: int) -> dict | None:
    """NVFP4 block scales are float8 e4m3 with group 16. Other dtypes stay on mlx-lm's infer."""
    name = scales_dtype_name.lower()
    if (bits, group_size) != (4, 16):
        return None
    if "float8" not in name and "fp8" not in name:
        return None
    return {"group_size": group_size, "bits": bits, "mode": "nvfp4"}


def preserves_source_quant(config: dict) -> bool:
    """True when the Hugging Face repo is already a ModelOpt NVFP4/MXFP8 checkpoint.

    Affine ``-q`` would requantize the bfloat16 trunk. Convert should load and save.
    """
    quant = config.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return False
    method = str(quant.get("quant_method") or "").lower()
    algo = str(quant.get("quant_algo") or "").upper()
    return method == "modelopt" or algo in {"NVFP4", "MXFP8"}


def reset_recorded_quant() -> None:
    _recorded.clear()


def install_packed_quant_infer() -> None:
    """Patch this process's mlx-lm so mixed expert checkpoints load and save."""
    global _installed
    if _installed:
        return

    import mlx.nn as nn
    from mlx_lm import utils as mlx_utils

    original_infer = getattr(mlx_utils, "infer_quant_config", None)
    original_quantize = nn.quantize
    original_save_config = getattr(mlx_utils, "save_config", None)

    def infer_quant_config(path, module, weights):
        scales = weights[f"{path}.scales"]
        in_dims = module.weight.shape[-1]
        group_size = in_dims // scales.shape[-1]
        bits = (weights[f"{path}.weight"].shape[-1] * 32) // in_dims
        packed = nvfp4_from_float8_scales(dtype_name(scales.dtype), bits, group_size)
        if packed is not None:
            return packed
        if original_infer is None:
            raise RuntimeError(f"mlx-lm cannot infer the quantization of {path}")
        return original_infer(path, module, weights)

    def quantize(model, group_size=None, bits=None, *, mode="affine", quantize_input=False, class_predicate=None):
        def wrapped(path, module):
            predicate = class_predicate or (lambda _, leaf: hasattr(leaf, "to_quantized"))
            result = predicate(path, module)
            if isinstance(result, dict):
                _recorded[path] = dict(result)
            elif result:
                _recorded[path] = {"group_size": group_size, "bits": bits, "mode": mode}
            return result

        return original_quantize(
            model,
            group_size,
            bits,
            mode=mode,
            quantize_input=quantize_input,
            class_predicate=wrapped,
        )

    def save_config(config, config_path, **kwargs):
        quant = config.get("quantization")
        if isinstance(quant, dict):
            for path, params in _recorded.items():
                quant.setdefault(path, dict(params))
        return original_save_config(config, config_path, **kwargs)

    if original_infer is not None:
        mlx_utils.infer_quant_config = infer_quant_config
    nn.quantize = quantize
    if original_save_config is not None:
        mlx_utils.save_config = save_config
    _installed = True
