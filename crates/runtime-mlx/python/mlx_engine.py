#!/usr/bin/env python3
"""MLX engine for aqd-runtime-mlx.

Loads an MLX package (full or physical layer shard). Chat generate uses
mlx-lm BatchGenerator so concurrent requests share one model the same way
llama.cpp shares weights across contexts. Prefill/decode remain exclusive.
"""

from __future__ import annotations

import itertools
import json
import os
import signal
import struct
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np


def _setting(name: str) -> str:
    """A tuning setting's value. aqd passes every setting at launch: the profile's value, else the default from
    crates/profile/defaults.toml (compiled into aqd). The engine holds no defaults of its own."""
    value = os.environ.get(name)
    if value is None:
        raise RuntimeError(f"{name} is not set: the MLX engine takes its settings from aqd (crates/profile/defaults.toml)")
    return value

def _install_inkling_global_layers(global_start: int) -> None:
    """Build a coda shard's layers with their global indexes.

    Remapped weights live at local positions, but layer 0 of the coda is global
    layer 18: it still has an attention residual query, and block boundaries
    follow the global index.
    """
    from mlx_lm.models.inkling2.layers import FullDecoderLayer, SlidingDecoderLayer
    from mlx_lm.models.inkling2.model import TextModel

    TextModel._aqd_layer_global_start = int(global_start)
    if getattr(TextModel.__init__, "_aqd_global_layers", False):
        return
    original = TextModel.__init__

    def init(self, args):
        original(self, args)
        start = int(getattr(TextModel, "_aqd_layer_global_start", 0) or 0)
        if start <= 0:
            return
        local_ids = set(getattr(args, "local_layer_ids", ()) or ())
        rebuilt = []
        for index in range(args.num_hidden_layers):
            global_index = start + index
            kind = SlidingDecoderLayer if global_index in local_ids else FullDecoderLayer
            rebuilt.append(kind(args, global_index))
        self.layers = rebuilt

    init._aqd_global_layers = True
    TextModel.__init__ = init


def _set_shard_load_strict(strict: bool) -> None:
    """Upstream shards omit ``lm_head``. Load those weights without requiring it.

    Downstream stays strict so a missing attention residual still fails the load.
    """
    import mlx_lm.utils as mlx_utils

    mlx_utils._aqd_load_strict = bool(strict)
    if getattr(mlx_utils.load_model, "_aqd_shard_strict", False):
        return
    original = mlx_utils.load_model

    def load_model(*args, **kwargs):
        if not getattr(mlx_utils, "_aqd_load_strict", True):
            kwargs["strict"] = False
        return original(*args, **kwargs)

    load_model._aqd_shard_strict = True
    mlx_utils.load_model = load_model


def _install_mlx_quant_fix() -> None:
    """Teach mlx-lm to read Inkling's float8 NVFP4 expert scales."""
    py_dir = Path(__file__).resolve().parent
    if str(py_dir) not in sys.path:
        sys.path.insert(0, str(py_dir))
    try:
        from mlx_quant import install_packed_quant_infer
    except ImportError:
        return
    install_packed_quant_infer()


HANDOFF_MAGIC = b"AQD1"
HANDOFF_VERSION = 2
FLAG_PREFILL_CHUNK = 1 << 1
FLAG_PREFILL_FINAL = 1 << 2
FLAG_DECODE_BOUNDARY = 1 << 3
MAX_SPLIT_JOBS = 8
# How often a live generation writes a progress line.
PROGRESS_LOG_SECS = 5
# No Python-side progress and flat, saturated memory for this long means the
# Metal allocator is stuck. Kill the process so the worker can fail the job.
MEMORY_STALL_SECS = 90

_progress_lock = threading.Lock()
_progress = {
    "phase": "idle",
    "done": 0,
    "total": 0,
    "sampled": 0,
    "tick": 0,
    "active": 0,
}

def log_mlx(message: str) -> None:
    sys.stderr.write(f"mlx: {message}\n")
    sys.stderr.flush()

def is_memory_error(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(
        needle in text
        for needle in (
            "out of memory",
            "unable to allocate",
            "metal::malloc",
            "memory limit",
            "cannot allocate",
            "mmap failed",
        )
    )

def note_progress(
    phase: str,
    done: int = 0,
    total: int = 0,
    sampled: int = 0,
) -> None:
    active, _, _ = memory_bytes()
    with _progress_lock:
        _progress["phase"] = phase
        _progress["done"] = int(done)
        _progress["total"] = int(total)
        _progress["sampled"] = int(sampled)
        _progress["tick"] = int(_progress["tick"]) + 1
        _progress["active"] = active

def memory_bytes() -> tuple[int, int, int]:
    try:
        import mlx.core as mx

        active = int(mx.get_active_memory())
        peak = int(mx.get_peak_memory())
        info = mx.metal.device_info()
        recommended = int(info.get("max_recommended_working_set_size") or 0)
        return active, peak, recommended
    except Exception:
        return 0, 0, 0

def format_gb(nbytes: int) -> str:
    return f"{nbytes / 1e9:.1f}GB"

def clear_metal_cache() -> None:
    try:
        import mlx.core as mx

        mx.metal.clear_cache()
    except Exception:
        pass

def progress_line(snap: dict, active: int, peak: int) -> str:
    phase = str(snap.get("phase") or "working")
    if phase == "prefill" and int(snap.get("total") or 0) > 0:
        detail = f"prefill {int(snap['done'])}/{int(snap['total'])}"
    elif phase == "decode":
        detail = f"decode {int(snap.get('sampled') or 0)} tokens"
    else:
        detail = phase
    return f"{detail} active {format_gb(active)} peak {format_gb(peak)}"

def memory_watchdog() -> None:
    last_tick = -1
    last_active = 0
    last_change = time.monotonic()
    while True:
        time.sleep(PROGRESS_LOG_SECS)
        busy = ENGINE.generating or ENGINE.has_batch_jobs()
        with _progress_lock:
            snap = dict(_progress)
        if not busy:
            last_tick = int(snap["tick"])
            last_active = int(snap["active"])
            last_change = time.monotonic()
            continue
        active, peak, recommended = memory_bytes()
        log_mlx(progress_line(snap, active, peak))
        moved = int(snap["tick"]) != last_tick or abs(active - last_active) > (64 << 20)
        last_tick = int(snap["tick"])
        last_active = active
        if moved:
            last_change = time.monotonic()
            continue
        saturated = recommended > 0 and active >= int(recommended * 0.90)
        if saturated and time.monotonic() - last_change >= MEMORY_STALL_SECS:
            log_mlx(
                "out of memory at "
                f"{format_gb(active)} with no progress for {MEMORY_STALL_SECS}s; "
                "stopping generation"
            )
            os.kill(os.getpid(), signal.SIGKILL)

def _shard_tokenizer_config(config: dict, role: str) -> dict | None:
    """Tokenizer kwargs for a layer-slice package whose layer_types still list every layer of the full model:
    an in-memory config with layer_types cut to the shard (transformers rejects the mismatch). None otherwise."""
    if role == "full":
        return None
    start = int(config.get("aqd_layer_start") or 0)
    sliced, changed = json.loads(json.dumps(config)), False
    for section in [sliced] + [v for v in sliced.values() if isinstance(v, dict)]:
        types, n = section.get("layer_types"), section.get("num_hidden_layers")
        if isinstance(types, list) and isinstance(n, int) and len(types) != n and len(types) >= start + n:
            section["layer_types"] = types[start : start + n]
            changed = True
    if not changed:
        return None
    try:
        from transformers import AutoConfig

        model_type = sliced.pop("model_type")
        return {"config": AutoConfig.for_model(model_type, **sliced)}
    except Exception as exc:
        log_mlx(f"shard tokenizer config: {exc}")
        return None


def split_job_key(job_id: str | None) -> str:
    key = (job_id or "").strip()
    return key if key else "_default"

def is_new_split_prefill(flags: int, chunk_start: int, has_cache: bool) -> bool:
    if flags & FLAG_DECODE_BOUNDARY:
        return False
    return (not has_cache) or int(chunk_start) == 0

def f32_to_f16_le(values: np.ndarray) -> bytes:
    return np.asarray(values, dtype=np.float32).astype(np.float16).tobytes()

def mx_to_numpy_f32(arr) -> np.ndarray:
    """Copy an MLX tensor to numpy float32.

    NumPy has no PEP 3118 mapping for bfloat16, so ``np.array(bf16_mx)``
    raises. Cast on the MLX side first.
    """
    import mlx.core as mx

    f32 = arr.astype(mx.float32)
    mx.eval(f32)
    return np.array(f32, copy=True)

def split_wire_bf16() -> bool:
    """Stage hiddens travel in their own dtype, raw bf16 (wire dtype 2) or f32 (dtype 0), unless AQD_SPLIT_WIRE=f16 (the
    old lossy wire, for peers that predate them). Either way the hop is exact: split output == single node."""
    return _setting("AQD_SPLIT_WIRE").strip().lower() != "f16"


def mx_to_wire(arr) -> np.ndarray:
    """Hiddens for encode_handoff: raw bf16 bits (uint16) when the tensor is bf16 and the bf16 wire is on, else f32."""
    import mlx.core as mx

    if arr.dtype == mx.bfloat16 and split_wire_bf16():
        bits = arr.view(mx.uint16)
        mx.eval(bits)
        return np.array(bits, copy=True)
    return mx_to_numpy_f32(arr)


def handoff_to_mx(handoff: dict, width: int):
    """[1, rows, width] activations from a decoded handoff: bf16 bits as bf16 (exact), others as f32."""
    import mlx.core as mx

    hiddens = handoff["hiddens"]
    if handoff.get("bf16"):
        return mx.array(hiddens).view(mx.bfloat16).reshape(1, -1, width)
    return mx.array(hiddens.reshape(-1, width))[None]


def encode_handoff(
    *,
    flags: int,
    seq_len: int,
    hidden_dim: int,
    chunk_start: int,
    chunk_len: int,
    hiddens: np.ndarray,
    prompt_tokens: list[int] | None = None,
) -> bytes:
    bf16 = isinstance(hiddens, np.ndarray) and hiddens.dtype == np.uint16
    flat = np.ascontiguousarray(hiddens).reshape(-1) if bf16 else np.asarray(hiddens, dtype=np.float32).reshape(-1)
    # f32 activations (Inkling's residual bank accumulates in f32) travel as f32 (wire dtype 0), so the hop stays exact;
    # f16 only for peers that predate the exact wire (AQD_SPLIT_WIRE=f16).
    f32 = not bf16 and split_wire_bf16()
    body = bytearray()
    body += HANDOFF_MAGIC
    body += struct.pack("<I", HANDOFF_VERSION)
    body += struct.pack("<I", flags)
    body += struct.pack("<I", seq_len)
    body += struct.pack("<I", hidden_dim)
    body += struct.pack("<I", chunk_start)
    body += struct.pack("<I", chunk_len)
    body += struct.pack("<I", 2 if bf16 else 0 if f32 else 1)  # bf16 bits | f32 | f16
    body += struct.pack("<I", int(flat.size))
    if bf16:
        body += flat.astype("<u2").tobytes()
    elif f32:
        body += flat.astype("<f4").tobytes()
    else:
        body += f32_to_f16_le(flat)
    body += struct.pack("<I", 0)  # no llama KV
    tokens = prompt_tokens or []
    body += struct.pack("<I", len(tokens))
    for token in tokens:
        body += struct.pack("<I", int(token))
    return bytes(body)

def decode_handoff(payload: bytes) -> dict:
    if payload[:4] != HANDOFF_MAGIC:
        raise ValueError("not an AQD1 payload")
    version = struct.unpack_from("<I", payload, 4)[0]
    if version != HANDOFF_VERSION:
        raise ValueError(f"unsupported handoff version {version}")
    offset = 8
    flags, seq_len, hidden_dim, chunk_start, chunk_len, dtype_tag = struct.unpack_from(
        "<IIIIII", payload, offset
    )
    offset += 24
    count = struct.unpack_from("<I", payload, offset)[0]
    offset += 4
    width = 2 if dtype_tag in (1, 2) else 4
    raw = payload[offset : offset + count * width]
    offset += count * width
    if dtype_tag == 2:
        hiddens = np.frombuffer(raw, dtype="<u2")
    elif dtype_tag == 1:
        hiddens = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    else:
        hiddens = np.frombuffer(raw, dtype="<f4")
    kv_len = struct.unpack_from("<I", payload, offset)[0]
    offset += 4 + kv_len
    n_tok = struct.unpack_from("<I", payload, offset)[0] if offset + 4 <= len(payload) else 0
    offset += 4
    prompt_tokens = []
    for _ in range(n_tok):
        prompt_tokens.append(struct.unpack_from("<I", payload, offset)[0])
        offset += 4
    return {
        "flags": flags,
        "seq_len": seq_len,
        "hidden_dim": hidden_dim,
        "chunk_start": chunk_start,
        "chunk_len": chunk_len,
        "hiddens": hiddens,
        "bf16": dtype_tag == 2,
        "prompt_tokens": prompt_tokens,
    }

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
GEMMA_THOUGHT_OPEN = "<|channel>thought"
GEMMA_THOUGHT_CLOSE = "<channel|>"
INKLING_THINK_OPEN = "<|content_thinking|>"
INKLING_TEXT_OPEN = "<|content_text|>"
_REPLY_OPENS = (
    (INKLING_THINK_OPEN, "inkling"),
    (THINK_OPEN, "think"),
    (GEMMA_THOUGHT_OPEN, "gemma"),
)
_REPLY_CLOSES = {
    "inkling": INKLING_TEXT_OPEN,
    "think": THINK_CLOSE,
    "gemma": GEMMA_THOUGHT_CLOSE,
}
# Role headers and end markers are control tokens, not reply text.
_CONTROL_TOKENS = (
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)
NESTED_CONFIG_KEYS = ("text_config", "llm_config", "language_config", "decoder_config")

def prompt_has_open_think(prompt: str) -> bool:
    """True when the generation prompt already opened a think block.

    Qwen templates prefill ``<think>\\n`` so the model continues inside the
    block. The open tag is not in generated text, so a splitter that only
    watches the stream would treat the trace as the answer.
    """
    last_open = prompt.rfind(THINK_OPEN)
    last_close = prompt.rfind(THINK_CLOSE)
    if last_open >= 0 and last_open > last_close:
        return True
    last_gemma = prompt.rfind(GEMMA_THOUGHT_OPEN)
    last_gemma_close = prompt.rfind(GEMMA_THOUGHT_CLOSE)
    return last_gemma >= 0 and last_gemma > last_gemma_close

def prompt_has_open_inkling(prompt: str) -> bool:
    """True when the prompt already opened `<|content_thinking|>` and has not reached text."""
    last_open = prompt.rfind(INKLING_THINK_OPEN)
    last_text = prompt.rfind(INKLING_TEXT_OPEN)
    return last_open >= 0 and last_open > last_text

def _pack_bank(hidden, block_states):
    """Pack the current hidden with the residual block bank on the feature axis."""
    import mlx.core as mx

    parts = [hidden.astype(mx.float32)]
    if block_states is not None and int(block_states.shape[0]) > 0:
        for index in range(int(block_states.shape[0])):
            parts.append(block_states[index].astype(mx.float32))
    return mx.concatenate(parts, axis=-1)


def _unpack_bank(packed, hidden_size: int):
    import mlx.core as mx

    width = int(packed.shape[-1])
    if hidden_size <= 0 or width == hidden_size:
        return packed, None
    if width % hidden_size != 0:
        raise RuntimeError(f"inkling handoff width {width} is not a multiple of {hidden_size}")
    n_blocks = width // hidden_size - 1
    hidden = packed[..., :hidden_size]
    blocks = [packed[..., (index + 1) * hidden_size : (index + 2) * hidden_size] for index in range(n_blocks)]
    return hidden, mx.stack(blocks, axis=0) if blocks else None


def _think_boundaries(mode: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Tags that end a think block, and tags dropped from the reasoning text.

    Inkling closes the scratchpad with `<|end_message|>` and then opens the
    answer with `<|message_model|><|content_text|>`. Either marker ends the
    reasoning channel. Role tokens in between are not part of the trace.
    """
    if mode == "inkling":
        return (INKLING_TEXT_OPEN, "<|end_message|>"), _CONTROL_TOKENS
    return (_REPLY_CLOSES[mode],), ()


def _partial_tag_hold(buf: str, tags: tuple[str, ...]) -> int:
    hold = 0
    for tag in tags:
        limit = min(len(tag) - 1, len(buf))
        for size in range(1, limit + 1):
            if tag.startswith(buf[-size:]):
                hold = max(hold, size)
    return hold

class ThinkSplit:
    """Split think markup into reasoning vs content, including tags split across tokens.

    Recognizes Qwen `<think>`, Gemma thought channels, and Inkling
    `<|content_thinking|>` … `<|end_message|>` / `<|content_text|>`.
    """

    def __init__(self, in_think: bool = False, mode: str | None = None) -> None:
        self.buf = ""
        self.in_think = in_think
        self.mode = mode if in_think else None

    @classmethod
    def from_prompt(cls, prompt: str | None) -> "ThinkSplit":
        text = prompt or ""
        if prompt_has_open_inkling(text):
            return cls(in_think=True, mode="inkling")
        if prompt_has_open_think(text):
            if text.rfind(GEMMA_THOUGHT_OPEN) > text.rfind(THINK_OPEN):
                return cls(in_think=True, mode="gemma")
            return cls(in_think=True, mode="think")
        return cls(in_think=False)

    def feed(self, text: str) -> list[tuple[str, str]]:
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            if self.in_think and self.mode:
                closes, drops = _think_boundaries(self.mode)
                boundary_at = -1
                boundary_tag = ""
                boundary_closes = False
                for tag in closes:
                    at = self.buf.find(tag)
                    if at >= 0 and (boundary_at < 0 or at < boundary_at):
                        boundary_at, boundary_tag, boundary_closes = at, tag, True
                for tag in drops:
                    if tag in closes:
                        continue
                    at = self.buf.find(tag)
                    if at >= 0 and (boundary_at < 0 or at < boundary_at):
                        boundary_at, boundary_tag, boundary_closes = at, tag, False
                if boundary_at < 0:
                    hold = _partial_tag_hold(self.buf, closes + drops)
                    piece = self.buf[:-hold] if hold else self.buf
                    if piece:
                        out.append(("reasoning", piece))
                    self.buf = self.buf[-hold:] if hold else ""
                    break
                if boundary_at:
                    out.append(("reasoning", self.buf[:boundary_at]))
                self.buf = self.buf[boundary_at + len(boundary_tag) :]
                if boundary_closes:
                    self.in_think = False
                    self.mode = None
                continue
            earliest: tuple[int, str, str] | None = None
            for tag, mode in _REPLY_OPENS:
                at = self.buf.find(tag)
                if at >= 0 and (earliest is None or at < earliest[0]):
                    earliest = (at, tag, mode)
            stray_at = -1
            stray_tag = ""
            for tag in (THINK_CLOSE, INKLING_TEXT_OPEN, *_CONTROL_TOKENS):
                at = self.buf.find(tag)
                if at >= 0 and (stray_at < 0 or at < stray_at):
                    stray_at = at
                    stray_tag = tag
            if stray_at >= 0 and (earliest is None or stray_at < earliest[0]):
                if stray_at:
                    out.append(("content", self.buf[:stray_at]))
                self.buf = self.buf[stray_at + len(stray_tag) :]
                continue
            if earliest is None:
                hold = _partial_tag_hold(
                    self.buf,
                    tuple(tag for tag, _mode in _REPLY_OPENS) + _CONTROL_TOKENS,
                )
                piece = self.buf[:-hold] if hold else self.buf
                if piece:
                    out.append(("content", piece))
                self.buf = self.buf[-hold:] if hold else ""
                break
            start, tag, mode = earliest
            if start:
                out.append(("content", self.buf[:start]))
            self.buf = self.buf[start + len(tag) :]
            self.in_think = True
            self.mode = mode
        return out

    def flush(self) -> list[tuple[str, str]]:
        if not self.buf:
            return []
        kind = "reasoning" if self.in_think else "content"
        piece = self.buf
        self.buf = ""
        return [(kind, piece)] if piece else []

# llama.cpp LLM_CHAT_TEMPLATE_CHATML / CHATML_TEMPLATE_SRC. Used when the
# package has no chat template, same as GGUF with a missing template.
CHATML_TEMPLATE = (
    "{%- for message in messages -%}\n"
    "  {{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' -}}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "  {{- '<|im_start|>assistant\\n' -}}\n"
    "{%- endif -%}"
)
CHATML_STOP = "<|im_end|>"

def _load_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}

def _as_int_ids(value) -> list[int]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value] if value >= 0 else []
    if isinstance(value, (list, tuple, set)):
        out: list[int] = []
        for item in value:
            out.extend(_as_int_ids(item))
        return out
    return []

def unique_ids(values: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for value in values:
        if value < 0 or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out

def unique_stop_sequences(sequences: list[list[int]]) -> list[list[int]]:
    seen: set[tuple[int, ...]] = set()
    out: list[list[int]] = []
    for seq in sequences:
        if not seq:
            continue
        key = tuple(int(t) for t in seq)
        if key in seen:
            continue
        seen.add(key)
        out.append(list(key))
    return out

def chat_template_from_config(config: dict) -> str | None:
    tmpl = config.get("chat_template")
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
            if isinstance(item, dict) and isinstance(item.get("template"), str):
                body = item["template"]
                if body.strip():
                    return body
    return None

def package_chat_template(model_dir: Path, tokenizer=None) -> str | None:
    for obj in (tokenizer, getattr(tokenizer, "_tokenizer", None)):
        tmpl = getattr(obj, "chat_template", None) if obj is not None else None
        if isinstance(tmpl, str) and tmpl.strip():
            return tmpl
    jinja = model_dir / "chat_template.jinja"
    if jinja.is_file():
        text = jinja.read_text(encoding="utf-8")
        if text.strip():
            return text
    return chat_template_from_config(_load_json(model_dir / "tokenizer_config.json"))

def render_chatml(messages: list[dict], add_generation_prompt: bool = True) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role") or "user")
        content = str(message.get("content") or "")
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)

def _flatten_message_content(content) -> str:
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    if content is None:
        return ""
    return str(content)

def _normalize_tool_calls_for_template(tool_calls):
    """Copy tool_calls and parse function.arguments JSON strings → objects.

    Matches mlx_lm.server.process_message_content so Jinja templates that
    expect dict arguments (Qwen/Hermes) render correctly.
    """
    if not isinstance(tool_calls, list):
        return tool_calls
    out = []
    for call in tool_calls:
        if not isinstance(call, dict):
            out.append(call)
            continue
        entry = dict(call)
        func = entry.get("function")
        if isinstance(func, dict):
            func = dict(func)
            args = func.get("arguments")
            if isinstance(args, str):
                try:
                    func["arguments"] = json.loads(args)
                except json.JSONDecodeError:
                    pass
            entry["function"] = func
        out.append(entry)
    return out

def normalize_messages(messages: list[dict]) -> list[dict]:
    """Flatten content parts and preserve tool-calling message fields."""
    normalized = []
    for message in messages:
        entry: dict = {
            "role": message.get("role", "user"),
            "content": _flatten_message_content(message.get("content")),
        }
        if tool_calls := message.get("tool_calls"):
            entry["tool_calls"] = _normalize_tool_calls_for_template(tool_calls)
        if tool_call_id := message.get("tool_call_id"):
            entry["tool_call_id"] = tool_call_id
        if name := message.get("name"):
            entry["name"] = name
        normalized.append(entry)
    return normalized

def tools_are_active(tools, tool_choice=None) -> bool:
    try:
        active, _choice, _guidance = resolve_tools_for_choice(tools, tool_choice)
    except ToolChoiceError:
        return False
    return bool(active)

class ToolChoiceError(ValueError):
    """Invalid OpenAI-style tool_choice for the provided tools list."""

def tool_function_name(tool) -> str | None:
    if not isinstance(tool, dict):
        return None
    func = tool.get("function")
    if isinstance(func, dict) and func.get("name"):
        return str(func["name"])
    if tool.get("name"):
        return str(tool["name"])
    return None

def _tool_choice_mode(tool_choice) -> tuple[str, str | None]:
    """Return (mode, forced_name). mode is none|auto|required|named."""
    if tool_choice is None or tool_choice == "":
        return "auto", None
    if tool_choice == "none":
        return "none", None
    if tool_choice == "auto":
        return "auto", None
    if tool_choice == "required":
        return "required", None
    if isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind == "none":
            return "none", None
        if kind == "auto":
            return "auto", None
        if kind == "required":
            return "required", None
        if kind == "function":
            func = tool_choice.get("function") or {}
            name = func.get("name") if isinstance(func, dict) else None
            if not name:
                raise ToolChoiceError(
                    "tool_choice function requires function.name"
                )
            return "named", str(name)
    raise ToolChoiceError(f"unsupported tool_choice: {tool_choice!r}")

def resolve_tools_for_choice(tools, tool_choice=None):
    """Resolve OpenAI tools + tool_choice into (tools, choice_wire, guidance).

    - ``none``: omit tools and disable parsing
    - ``auto``: pass tools unchanged
    - ``required``: pass tools + template choice + prompt nudge
    - named function: expose only that tool + choice + nudge
    """
    mode, forced = _tool_choice_mode(tool_choice)
    if mode == "none":
        return None, "none", None
    if not tools:
        if mode in ("required", "named"):
            raise ToolChoiceError(
                f"tool_choice={mode!r} requires a non-empty tools list"
            )
        return None, None, None
    if not isinstance(tools, list):
        raise ToolChoiceError("tools must be a list")

    if mode == "auto":
        return list(tools), "auto", None

    if mode == "required":
        return (
            list(tools),
            "required",
            "You must call at least one tool using the model's tool-call format. "
            "Do not respond with plain text.",
        )

    # named
    assert forced is not None
    matched = [t for t in tools if tool_function_name(t) == forced]
    if not matched:
        names = sorted(
            {n for n in (tool_function_name(t) for t in tools) if n}
        )
        raise ToolChoiceError(
            f"tool_choice function {forced!r} is not in tools"
            + (f" (available: {', '.join(names)})" if names else "")
        )
    return (
        matched,
        {"type": "function", "function": {"name": forced}},
        f"You must call the `{forced}` tool using the model's tool-call format. "
        "Do not respond with plain text.",
    )

def apply_tool_choice_guidance(messages: list[dict], guidance: str | None) -> list[dict]:
    """Merge tool_choice enforcement text into messages (system nudge)."""
    if not guidance:
        return messages
    out = [dict(m) for m in messages]
    for message in out:
        if message.get("role") == "system":
            content = message.get("content")
            if content is None or content == "":
                message["content"] = guidance
            else:
                message["content"] = f"{content}\n\n{guidance}"
            return out
    out.insert(0, {"role": "system", "content": guidance})
    return out

def prepare_tools_request(messages: list[dict], tools=None, tool_choice=None):
    """Validate tool_choice and return (messages, active_tools, choice_wire)."""
    active, choice_wire, guidance = resolve_tools_for_choice(tools, tool_choice)
    return apply_tool_choice_guidance(messages, guidance), active, choice_wire

def build_sampler_and_processors(sampling: dict | None):
    """Build mlx-lm sampler + logits processors from OpenAI/llama SamplingParams."""
    sampling = sampling or {}
    sampler = None
    processors = None
    try:
        from mlx_lm.sample_utils import make_logits_processors, make_sampler

        temp = float(sampling.get("temperature") if sampling.get("temperature") is not None else 0.0)
        top_p = float(sampling.get("top_p") if sampling.get("top_p") is not None else 1.0)
        top_k = int(sampling.get("top_k") if sampling.get("top_k") is not None else 0)
        min_p = float(sampling.get("min_p") if sampling.get("min_p") is not None else 0.0)
        sampler = make_sampler(temp=temp, top_p=top_p, min_p=min_p, top_k=top_k)
        if temp > 0:
            try:
                # temperature + top-p / min-p / top-k (mlx-lm's chain): drafts can be verified by p/q ratio against
                # exactly the distribution this sampler draws from (_sample_filter applies the same chain)
                sampler._aqd_temp = temp
                sampler._aqd_filt = (top_p, min_p, top_k)
            except AttributeError:
                pass

        repeat = sampling.get("repeat_penalty")
        presence = sampling.get("presence_penalty")
        frequency = sampling.get("frequency_penalty")
        kwargs: dict = {}
        if repeat is not None and float(repeat) != 1.0:
            kwargs["repetition_penalty"] = float(repeat)
        if presence is not None and float(presence) != 0.0:
            kwargs["presence_penalty"] = float(presence)
        if frequency is not None and float(frequency) != 0.0:
            kwargs["frequency_penalty"] = float(frequency)
        if kwargs:
            processors = make_logits_processors(**kwargs)
    except Exception:
        sampler = None
        processors = None
    return sampler, processors

def _sample_filter(sampler, logits, temp: float):
    """Log-probabilities a request's mlx-lm sampler draws from, for rows of `logits` (last axis = vocab): normalize,
    then mlx-lm's own top-p, min-p, top-k filters in make_sampler's order, then the temperature."""
    import mlx.core as mx
    from mlx_lm.sample_utils import apply_min_p, apply_top_k, apply_top_p

    lp = logits.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    top_p, min_p, top_k = getattr(sampler, "_aqd_filt", (1.0, 0.0, 0))
    if 0 < top_p < 1.0:
        lp = apply_top_p(lp, top_p)
    if min_p != 0.0:
        lp = apply_min_p(lp, min_p, 1)
    if top_k > 0 and top_k < lp.shape[-1]:
        lp = apply_top_k(lp, top_k)
    lp = lp * (1.0 / temp)
    return lp - mx.logsumexp(lp, axis=-1, keepdims=True)


def apply_sampling_seed(sampling: dict | None) -> None:
    seed = (sampling or {}).get("seed")
    if seed is None:
        return
    try:
        import mlx.core as mx

        mx.random.seed(int(seed))
    except Exception:
        pass

def cache_to_b64(cache) -> str | None:
    if cache is None:
        return None
    import tempfile
    from pathlib import Path

    try:
        from mlx_lm.models.cache import save_prompt_cache
    except ImportError:
        return None
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as handle:
            path = handle.name
        save_prompt_cache(path, cache, metadata={"backend": "mlx"})
        return _b64(Path(path).read_bytes())
    except Exception:
        return None
    finally:
        if path:
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass

def cache_from_b64(payload: str | None, kv_bits: int | None = None):
    if not payload:
        return None
    import tempfile
    from pathlib import Path

    try:
        from mlx_lm.models.cache import load_prompt_cache
    except ImportError:
        return None
    path = None
    try:
        raw = _unb64(payload)
        with tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False) as handle:
            handle.write(raw)
            path = handle.name
        return load_prompt_cache(path)
    except Exception:
        return None
    finally:
        if path:
            try:
                Path(path).unlink(missing_ok=True)
            except Exception:
                pass

def _cache_list_parts(layer):
    """Sub-caches of an mlx-lm CacheList layer (Inkling 2: attention KV + conv-state ArraysCache), else None."""
    if type(layer).__name__ != "CacheList":
        return None
    return list(getattr(layer, "caches", ()) or ())


def prompt_cache_sizes(cache) -> list[int]:
    """Token counts of the KV layers. Recurrent layers (ArraysCache: gated DeltaNet / SSM) have
    no token count (their size() is 0), so they are skipped; an empty recurrent layer makes
    the whole cache count as empty."""
    sizes = []
    for layer in cache or []:
        parts = _cache_list_parts(layer)
        if parts is not None:
            for part in parts:
                if type(part).__name__ == "ArraysCache":
                    if any(a is None for a in getattr(part, "cache", [None])):
                        return []
                    continue
                offset = getattr(part, "offset", None)
                if getattr(part, "keys", None) is None or not isinstance(offset, int):
                    return []
                sizes.append(int(offset))
            continue
        if type(layer).__name__ == "ArraysCache":
            if any(a is None for a in getattr(layer, "cache", [None])):
                return []
            continue
        size = getattr(layer, "size", None)
        if size is None:
            return []
        try:
            sizes.append(int(size()))
        except Exception:
            return []
    return sizes


def cache_holds(cache, n_tokens: int) -> bool:
    """True when `cache` really contains `n_tokens` tokens of state. Reusing a cache whose
    token list claims more than it holds silently drops that context from the prompt."""
    sizes = prompt_cache_sizes(cache)
    if not sizes or min(sizes) < n_tokens:
        return False
    # Recurrent state exists only for the exact length it was built at.
    return not is_hybrid_cache(cache) or min(sizes) == n_tokens

def reusable_token_prefix(cached: list[int] | None, new: list[int] | None) -> int:
    """Leading tokens whose KV is still valid for `new`.

    The first mismatch invalidates every later slot. An unchanged prompt leaves
    one token so the next sample still has logits. A longer prompt keeps the
    whole cached head.
    """
    cached = cached or []
    new = new or []
    n = 0
    limit = min(len(cached), len(new))
    while n < limit and int(cached[n]) == int(new[n]):
        n += 1
    if n > 0 and n == len(new):
        n -= 1
    return n

def cache_is_ready(cache) -> bool:
    sizes = prompt_cache_sizes(cache)
    return bool(sizes) and min(sizes) > 0

def realize_prompt_cache(cache) -> None:
    """Materialize KV arrays so a later batch clear cannot drop them."""
    if not cache:
        return
    try:
        import mlx.core as mx
    except ImportError:
        return
    leaves = []
    flat = []
    for layer in cache:
        parts = _cache_list_parts(layer)
        flat.extend(parts if parts is not None else [layer])
    for layer in flat:
        try:
            state = layer.state
        except Exception:
            continue
        if isinstance(state, tuple):
            leaves.extend(item for item in state if item is not None)
        elif state is not None:
            leaves.append(state)
    if leaves:
        mx.eval(*leaves)

def clone_cache_prefix(cache, keep: int):
    """New cache objects holding the first `keep` positions of `cache`.

    MLX `x[...] = y` writes into the same array object, so two caches must
    never share array objects. Slices are new objects over the same buffer:
    the clone costs nothing until it grows, and growing (concatenate) or
    writing into a shared buffer copies instead of touching the original.
    Returns None for cache types this cannot cut (quantized, rotating, SSM).
    """
    if not cache or keep <= 0:
        return None
    try:
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache
    except ImportError:
        return None
    hybrid = is_hybrid_cache(cache)
    if hybrid and keep != cache_kv_length(cache):
        # Recurrent state (gated DeltaNet / SSM) exists only for the full length: it cannot
        # be cut back to an earlier token, so a hybrid cache is reusable only whole.
        return None
    def clone_layer(layer):
        if type(layer) is ArraysCache:
            if any(a is None for a in layer.cache):
                return None
            fresh = ArraysCache(len(layer.cache))
            # mlx-lm replaces these arrays on update (never writes into them): sharing is safe.
            fresh.cache = list(layer.cache)
            return fresh
        if type(layer) is RotatingKVCache:
            # a sliding window holds the last max_size positions, so it is reusable only at its own length
            if layer.keys is None or layer.offset != keep:
                return None
            fresh = RotatingKVCache(max_size=layer.max_size, keep=layer.keep)
            n = layer.keys.shape[2]
            if layer._idx == n and n > layer.max_size and not layer.keep:
                # after a multi-token update the window is in temporal order with up to max_size - 1 + chunk
                # keys; later steps need only the last max_size (the next multi-token update keeps max_size - 1)
                fresh.keys = layer.keys[..., n - layer.max_size :, :]
                fresh.values = layer.values[..., n - layer.max_size :, :]
            else:
                fresh.keys = layer.keys[...]
                fresh.values = layer.values[...]
            fresh.offset = layer.offset
            fresh._idx = fresh.keys.shape[2] if layer._idx == n else layer._idx
            return fresh
        if type(layer) is not KVCache or layer.keys is None or layer.offset < keep:
            return None
        fresh = KVCache()
        fresh.keys = layer.keys[..., :keep, :]
        fresh.values = layer.values[..., :keep, :]
        fresh.offset = keep
        return fresh

    out = []
    for layer in cache:
        parts = _cache_list_parts(layer)
        if parts is not None:
            cloned = [clone_layer(part) for part in parts]
            if any(c is None for c in cloned):
                return None
            out.append(CacheList(*cloned))
            continue
        fresh = clone_layer(layer) if type(layer) is not RotatingKVCache else None
        if fresh is None:
            return None
        out.append(fresh)
    return out


def cache_kv_length(cache) -> int:
    """Token count held by the KV layers (hybrid models: their recurrent layers match it)."""
    flat = []
    for layer in cache or []:
        parts = _cache_list_parts(layer)
        flat.extend(parts if parts is not None else [layer])
    sizes = [int(layer.offset) for layer in flat if hasattr(layer, "keys") and layer.keys is not None]
    return min(sizes) if sizes else 0


def is_hybrid_cache(cache) -> bool:
    try:
        from mlx_lm.models.cache import ArraysCache
    except ImportError:
        return False
    return any(
        type(layer) is ArraysCache or any(type(part) is ArraysCache for part in (_cache_list_parts(layer) or ()))
        for layer in cache or []
    )

def cache_nbytes(cache) -> int:
    total = 0
    flat = []
    for layer in cache or []:
        parts = _cache_list_parts(layer)
        flat.extend(parts if parts is not None else [layer])
    for layer in flat:
        arrays = [getattr(layer, "keys", None), getattr(layer, "values", None)]
        arrays += list(getattr(layer, "cache", None) or [])
        for arr in arrays:
            if arr is not None and hasattr(arr, "nbytes"):
                total += int(arr.nbytes)
    return total

class PrefixPool:
    """Automatic prefix cache: no session id needed.

    Finished requests leave their KV here, keyed by token ids. A new request
    starts from the longest stored token prefix and prefills only the rest.
    Agent loops resend system prompt + tools + history every turn, so nearly
    all of each prompt is a hit. Memory is LRU-bounded; evicted entries spill
    to an SSD directory (when set) and survive restarts.

    Env: AQD_PREFIX_CACHE_GB (RAM budget, default 12, 0 disables),
         AQD_PREFIX_MIN_TOKENS (shortest prefix worth reusing, default 256),
         AQD_PREFIX_DISK_DIR (spill directory, unset disables),
         AQD_PREFIX_DISK_GB (disk budget, default 64),
         AQD_PREFIX_DISK_MIN_TOKENS (shortest entry written to disk, default 1024).
    Entries are written to disk after ~2 s of idle, so they also survive restarts.
    """

    def __init__(self, model_key: str = "") -> None:
        import os
        from collections import OrderedDict

        self.budget = int(float(_setting("AQD_PREFIX_CACHE_GB")) * (1 << 30))
        self.min_tokens = int(_setting("AQD_PREFIX_MIN_TOKENS"))
        self.entries: "OrderedDict[int, dict]" = OrderedDict()
        self.used = 0
        self._next = 0
        self.disk_dir = None
        self.disk_budget = int(float(_setting("AQD_PREFIX_DISK_GB")) * (1 << 30))
        self.disk: list[dict] = []
        self.disk_min = int(_setting("AQD_PREFIX_DISK_MIN_TOKENS"))
        root = os.environ.get("AQD_PREFIX_DISK_DIR")
        if root and self.budget > 0:
            import hashlib

            tag = hashlib.sha1(model_key.encode()).hexdigest()[:12] if model_key else "default"
            self.disk_dir = Path(root).expanduser() / tag
            self.disk_dir.mkdir(parents=True, exist_ok=True)
            self._scan_disk()

    @property
    def enabled(self) -> bool:
        return self.budget > 0

    # ---- lookup -------------------------------------------------------
    def lookup(self, tokens: list[int]):
        """(cache clone, keep) for the longest stored prefix, or (None, 0)."""
        if not self.enabled or len(tokens) < self.min_tokens:
            return None, 0
        best_key, best_keep = None, 0
        for key, entry in self.entries.items():
            keep = reusable_token_prefix(entry["tokens"], tokens)
            if entry.get("hybrid") and keep != len(entry["tokens"]):
                continue
            if keep > best_keep:
                best_key, best_keep = key, keep
        disk_hit, disk_keep = None, 0
        for item in self.disk:
            keep = reusable_token_prefix(item["tokens"], tokens)
            if item.get("hybrid") and keep != len(item["tokens"]):
                continue
            if keep > disk_keep:
                disk_hit, disk_keep = item, keep
        # Prefer RAM unless the disk entry saves meaningfully more prefill.
        if (
            disk_hit is not None
            and disk_keep >= self.min_tokens
            and disk_keep - best_keep >= min(512, max(1, disk_keep // 8))
        ):
            loaded = self._load_disk(disk_hit)
            if loaded is not None:
                clone = clone_cache_prefix(loaded, disk_keep)
                if clone is not None:
                    log_mlx(f"prefix pool disk hit {disk_keep}/{len(tokens)}")
                    return clone, disk_keep
        if best_key is None or best_keep < self.min_tokens:
            if self.entries:
                log_mlx(f"prefix pool miss: best shared prefix {best_keep}/{len(tokens)}")
            return None, 0
        entry = self.entries[best_key]
        self.entries.move_to_end(best_key)
        clone = clone_cache_prefix(entry["cache"], best_keep)
        if clone is None:
            return None, 0
        return clone, best_keep

    # ---- store --------------------------------------------------------
    def store(self, tokens: list[int], cache, anchor: bool = False, group=None) -> None:
        """Keep `cache` for `tokens`. anchor=True marks a prompt-end snapshot of a hybrid
        model; anchors and finished entries do not replace each other, because the next turn
        usually extends the prompt but re-renders the reply differently."""
        if not self.enabled or len(tokens) < self.min_tokens:
            return
        hybrid = is_hybrid_cache(cache)
        n = cache_kv_length(cache) if hybrid else 0
        if not hybrid:
            sizes = prompt_cache_sizes(cache)
            if not sizes:
                return
            n = min(sizes)
        if hybrid and n > len(tokens):
            return
        n = min(n, len(tokens))
        if n < self.min_tokens:
            return
        frozen = clone_cache_prefix(cache, n)
        if frozen is None:
            return
        tokens = [int(t) for t in tokens[:n]]
        # A longer entry that extends an older one of the same kind replaces it, except anchors taken from the
        # same request (assistant-header and prompt-end snapshots): a hybrid entry serves only its exact length,
        # and the next turn needs the shorter one.
        for key in list(self.entries):
            entry = self.entries[key]
            if bool(entry.get("anchor")) != bool(anchor):
                continue
            if group is not None and entry.get("group") == group:
                continue
            old = entry["tokens"]
            if len(old) <= n and tokens[: len(old)] == old:
                self._drop(key)
            elif len(old) > n and old[:n] == tokens and not entry.get("hybrid"):
                self.entries.move_to_end(key)
                return
        nbytes = cache_nbytes(frozen)
        if nbytes > self.budget:
            return
        self.entries[self._next] = {
            "tokens": tokens, "cache": frozen, "nbytes": nbytes, "disk": False,
            "hybrid": hybrid, "anchor": bool(anchor), "group": group,
        }
        self._next += 1
        self.used += nbytes
        while self.used > self.budget and len(self.entries) > 1:
            key, entry = next(iter(self.entries.items()))
            self._spill(entry)
            self._drop(key)

    def has_unflushed(self) -> bool:
        return self.disk_dir is not None and any(
            not e["disk"] and len(e["tokens"]) >= self.disk_min for e in self.entries.values()
        )

    def flush_one(self) -> bool:
        """Write the newest RAM-only entry to disk. Called when the engine is idle."""
        if self.disk_dir is None:
            return False
        for entry in reversed(self.entries.values()):
            if not entry["disk"] and len(entry["tokens"]) >= self.disk_min:
                self._spill(entry)
                entry["disk"] = True
                return True
        return False

    def _drop(self, key: int) -> None:
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.used -= entry["nbytes"]

    def clear(self) -> None:
        self.entries.clear()
        self.used = 0

    # ---- disk tier ----------------------------------------------------
    def _scan_disk(self) -> None:
        import numpy as _np

        for meta in sorted(self.disk_dir.glob("*.tokens.npy")):
            kv = meta.with_name(meta.name.replace(".tokens.npy", ".safetensors"))
            if not kv.exists():
                continue
            try:
                toks = _np.load(meta).astype(_np.int64).tolist()
            except Exception:
                continue
            hybrid = meta.with_name(meta.name.replace(".tokens.npy", ".hybrid")).exists()
            self.disk.append({"tokens": toks, "path": kv, "meta": meta, "nbytes": kv.stat().st_size,
                              "hybrid": hybrid})
        if self.disk:
            log_mlx(f"prefix pool: {len(self.disk)} entries on disk at {self.disk_dir}")

    def _spill(self, entry: dict) -> None:
        if self.disk_dir is None or entry.get("disk"):
            return
        import time as _time
        import numpy as _np

        tokens = entry["tokens"]
        hybrid = bool(entry.get("hybrid"))
        for item in list(self.disk):
            old = item["tokens"]
            if len(old) <= len(tokens) and tokens[: len(old)] == old:
                if not hybrid or item.get("hybrid"):
                    self._unlink(item)
            elif len(old) > len(tokens) and old[: len(tokens)] == tokens and not hybrid:
                return
        stem = f"{_time.time_ns()}"
        kv = self.disk_dir / f"{stem}.safetensors"
        meta = self.disk_dir / f"{stem}.tokens.npy"
        try:
            from mlx_lm.models.cache import save_prompt_cache

            save_prompt_cache(str(kv), entry["cache"], metadata={"backend": "mlx"})
            _np.save(meta, _np.asarray(tokens, dtype=_np.int32))
            if hybrid:
                (self.disk_dir / f"{stem}.hybrid").touch()
        except Exception as exc:
            log_mlx(f"prefix pool spill failed: {exc}")
            return
        self.disk.append({"tokens": tokens, "path": kv, "meta": meta, "nbytes": kv.stat().st_size,
                          "hybrid": hybrid})
        used = sum(i["nbytes"] for i in self.disk)
        while used > self.disk_budget and len(self.disk) > 1:
            victim = min(self.disk, key=lambda i: i["path"].stat().st_atime_ns)
            used -= victim["nbytes"]
            self._unlink(victim)

    def _unlink(self, item: dict) -> None:
        try:
            self.disk.remove(item)
        except ValueError:
            pass
        marker = item["meta"].with_name(item["meta"].name.replace(".tokens.npy", ".hybrid"))
        for p in (item["path"], item["meta"], marker):
            try:
                p.unlink()
            except OSError:
                pass

    def _load_disk(self, item: dict):
        try:
            import os
            from mlx_lm.models.cache import load_prompt_cache

            cache = load_prompt_cache(str(item["path"]))
            os.utime(item["path"])
            return cache
        except Exception as exc:
            log_mlx(f"prefix pool disk load failed: {exc}")
            self._unlink(item)
            return None

def unpacked_prompt_cache(item):
    """`BatchGenerator.extract_cache` returns `(cache, tokens)` or a bare cache."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], list):
        cache, tokens = item
        if not isinstance(tokens, list):
            tokens = None
        return cache, tokens
    if isinstance(item, list):
        return item, None
    return None, None

def resolve_tool_bounds(tokenizer, tools_active: bool):
    """Start/end markers + optional mlx-lm tool_parser for structured calls."""
    if not tools_active:
        return None, None, None
    start = getattr(tokenizer, "tool_call_start", None) or "<tool_call>"
    end = getattr(tokenizer, "tool_call_end", None) or "</tool_call>"
    parser = getattr(tokenizer, "tool_parser", None)
    return start, end, parser

def _prefix_hold_len(buf: str, marker: str) -> int:
    if not marker or not buf:
        return 0
    hold = 0
    max_hold = min(len(marker) - 1, len(buf))
    for i in range(1, max_hold + 1):
        if marker.startswith(buf[-i:]):
            hold = i
    return hold

def _tool_args_from_item(item: dict):
    args = item.get("arguments")
    if args is None:
        args = item.get("parameters")
    func = item.get("function")
    if isinstance(func, dict):
        if args is None:
            args = func.get("arguments")
        if args is None:
            args = func.get("parameters")
    return args

def _tool_name_from_item(item: dict) -> str | None:
    """Resolve tool name from Hermes/OpenAI-ish dict shapes."""
    name = item.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    func = item.get("function")
    if isinstance(func, dict):
        nested = func.get("name")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None

def _is_tool_call_dict(item: dict) -> bool:
    """Hermes/OpenAI use {name, arguments}; some templates use parameters."""
    if not isinstance(item, dict):
        return False
    if not _tool_name_from_item(item):
        return False
    if "arguments" in item or "parameters" in item:
        return True
    func = item.get("function")
    return isinstance(func, dict) and (
        "arguments" in func or "parameters" in func
    )

def parse_tool_call_payload(text: str, parser=None, tools=None) -> list[dict]:
    """Parse one tool-call body into OpenAI-style function dicts (name/arguments)."""
    payload = (text or "").strip()
    if not payload:
        return []
    # Strip a leftover `>` / newlines if the start marker was matched as `<tool_call`.
    if payload.startswith(">"):
        payload = payload[1:].lstrip()
    parsed = None
    if callable(parser):
        try:
            parsed = parser(payload, tools)
        except TypeError:
            try:
                parsed = parser(payload)
            except Exception:
                parsed = None
        except Exception:
            parsed = None
    if parsed is None:
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            # Tolerate a trailing end tag merged into the capture.
            end = payload.rfind("}")
            if end >= 0:
                try:
                    parsed = json.loads(payload[: end + 1])
                except json.JSONDecodeError:
                    return []
            else:
                return []
    if isinstance(parsed, dict):
        if not _is_tool_call_dict(parsed):
            return []
        items = [parsed]
    elif isinstance(parsed, list):
        items = [p for p in parsed if isinstance(p, dict) and _is_tool_call_dict(p)]
    else:
        return []
    out: list[dict] = []
    for item in items:
        name = _tool_name_from_item(item)
        args = _tool_args_from_item(item)
        if not name:
            continue
        if isinstance(args, (dict, list)):
            args_str = json.dumps(args, ensure_ascii=False)
        elif args is None:
            args_str = "{}"
        else:
            args_str = str(args)
        out.append({"name": str(name), "arguments": args_str})
    return out

def format_openai_tool_call(name: str, arguments: str, index: int) -> dict:
    return {
        "id": f"call_{index}_{name}",
        "type": "function",
        "index": index,
        "function": {"name": name, "arguments": arguments},
    }

class ToolCallSplit:
    """Split Hermes/mlx-lm `<tool_call>…</tool_call>` markup out of assistant content."""

    def __init__(
        self,
        start: str | None,
        end: str | None,
        parser=None,
        tools=None,
        enabled: bool = False,
    ) -> None:
        self.start = start or "<tool_call>"
        self.end = end or "</tool_call>"
        self.parser = parser
        self.tools = tools
        self.enabled = bool(enabled)
        self.buf = ""
        self.in_tool = False
        self.index = 0
        self.calls: list[dict] = []

    def _emit_parsed_calls(self, body: str) -> list[tuple[str, object]]:
        out: list[tuple[str, object]] = []
        for parsed in parse_tool_call_payload(body, self.parser, self.tools):
            call = format_openai_tool_call(
                parsed["name"], parsed["arguments"], self.index
            )
            self.index += 1
            self.calls.append(call)
            out.append(("tool_call", call))
        return out

    def feed(self, text: str) -> list[tuple[str, object]]:
        if not self.enabled:
            return [("content", text)] if text else []
        self.buf += text
        out: list[tuple[str, object]] = []
        while self.buf:
            if self.in_tool:
                end = self.buf.find(self.end)
                if end < 0:
                    # Keep buffering until the end marker arrives.
                    break
                body = self.buf[:end]
                self.buf = self.buf[end + len(self.end) :]
                self.in_tool = False
                out.extend(self._emit_parsed_calls(body))
                continue
            start = self.buf.find(self.start) if self.start else -1
            if start < 0:
                # Also accept the stable `<tool_call` prefix (drop volatile `>`).
                alt = (
                    "<tool_call"
                    if self.start and self.start.startswith("<tool_call")
                    else None
                )
                if alt and alt != self.start:
                    start = self.buf.find(alt)
                    if start >= 0:
                        # Consume through optional `>` after `<tool_call`.
                        after = start + len(alt)
                        if after < len(self.buf) and self.buf[after] == ">":
                            after += 1
                        if start:
                            out.append(("content", self.buf[:start]))
                        self.buf = self.buf[after:]
                        self.in_tool = True
                        continue
                hold = _prefix_hold_len(self.buf, self.start) if self.start else 0
                if alt:
                    hold = max(hold, _prefix_hold_len(self.buf, alt))
                piece = self.buf[:-hold] if hold else self.buf
                if piece:
                    out.append(("content", piece))
                self.buf = self.buf[-hold:] if hold else ""
                break
            if start:
                out.append(("content", self.buf[:start]))
            self.buf = self.buf[start + len(self.start) :]
            self.in_tool = True
        return out

    def flush(self) -> list[tuple[str, object]]:
        if not self.buf and not self.in_tool:
            return []
        if self.in_tool:
            # Incomplete tool call — surface as content so nothing is lost.
            piece = (self.start or "") + self.buf
            self.buf = ""
            self.in_tool = False
            return [("content", piece)] if piece else []
        piece = self.buf
        self.buf = ""
        return [("content", piece)] if piece else []

def package_eos_token_ids(model_dir: Path, tokenizer=None) -> list[int]:
    ids: list[int] = []
    ids.extend(_as_int_ids(_load_json(model_dir / "generation_config.json").get("eos_token_id")))
    ids.extend(_as_int_ids(_load_json(model_dir / "config.json").get("eos_token_id")))
    if tokenizer is not None:
        ids.extend(_as_int_ids(getattr(tokenizer, "eos_token_ids", None)))
        ids.extend(_as_int_ids(getattr(tokenizer, "eos_token_id", None)))
        inner = getattr(tokenizer, "_tokenizer", None)
        if inner is not None:
            ids.extend(_as_int_ids(getattr(inner, "eos_token_id", None)))
    return unique_ids(ids)

def unique_stop_strings(values: list[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return tuple(out)

def eos_stop_strings(tokenizer, ids: list[int]) -> tuple[str, ...]:
    """Surface forms of package EOG ids (`<|eot_id|>`, `</s>`, …)."""
    convert = getattr(tokenizer, "convert_ids_to_tokens", None)
    decode = getattr(tokenizer, "decode", None)
    inner = getattr(tokenizer, "_tokenizer", None)
    if not callable(convert) and inner is not None:
        convert = getattr(inner, "convert_ids_to_tokens", None)
    if not callable(decode) and inner is not None:
        decode = getattr(inner, "decode", None)
    pieces: list[str] = []
    for tid in ids:
        piece = ""
        if callable(convert):
            try:
                converted = convert(int(tid))
            except Exception:
                converted = None
            if isinstance(converted, str):
                piece = converted
        if not piece and callable(decode):
            try:
                decoded = decode([int(tid)], skip_special_tokens=False)
            except TypeError:
                try:
                    decoded = decode([int(tid)])
                except Exception:
                    decoded = ""
            except Exception:
                decoded = ""
            if isinstance(decoded, str):
                piece = decoded
        piece = piece.strip()
        if piece:
            pieces.append(piece)
    return unique_stop_strings(pieces)

def encode_stop_text(tokenizer, text: str) -> list[int]:
    encode = getattr(tokenizer, "encode", None)
    if encode is None or not text:
        return []
    try:
        encoded = encode(text, add_special_tokens=False)
    except TypeError:
        encoded = encode(text)
    if hasattr(encoded, "ids"):
        encoded = encoded.ids
    try:
        ids = [int(t) for t in encoded]
    except (TypeError, ValueError):
        return []
    return ids

def strip_stop_text(text: str, stops: tuple[str, ...]) -> tuple[str, bool]:
    cut = len(text)
    hit = False
    for stop in stops:
        if not stop:
            continue
        idx = text.find(stop)
        if idx >= 0 and idx < cut:
            cut = idx
            hit = True
    return (text[:cut], hit)

def clip_stop_stream(text: str, pending: str, stops: tuple[str, ...]) -> tuple[str, str, bool]:
    if not stops:
        return text, "", False
    buf = pending + (text or "")
    clipped, hit = strip_stop_text(buf, stops)
    if hit:
        return clipped, "", True
    hold = 0
    for stop in stops:
        for i in range(1, len(stop)):
            if buf.endswith(stop[:i]):
                hold = max(hold, i)
    if hold:
        return buf[:-hold], buf[-hold:], False
    return buf, "", False

def _config_positive_int(config: dict, *keys: str) -> int:
    sections: list[dict] = []
    for nest in NESTED_CONFIG_KEYS:
        nested = config.get(nest)
        if isinstance(nested, dict):
            sections.append(nested)
    sections.append(config)
    for section in sections:
        for key in keys:
            value = section.get(key)
            if isinstance(value, int) and value > 0:
                return value
    return 0

def _hidden_dim_from_args(args: object | None) -> int:
    """Qwen3.5 wrapper ModelArgs has text_config, not hidden_size."""
    if args is None:
        return 0
    value = getattr(args, "hidden_size", None)
    if isinstance(value, int) and value > 0:
        return value
    text = getattr(args, "text_config", None)
    if isinstance(text, dict):
        nested = text.get("hidden_size")
        if isinstance(nested, int) and nested > 0:
            return nested
    return 0

def _copy_missing_attrs(dest: object, source: object) -> None:
    fields = getattr(source, "__dataclass_fields__", None)
    names = (
        list(fields)
        if isinstance(fields, dict) and fields
        else [name for name in dir(source) if not name.startswith("_")]
    )
    for name in names:
        if hasattr(dest, name):
            continue
        try:
            setattr(dest, name, getattr(source, name))
        except Exception:
            pass

def _promote_nested_args(model) -> None:
    """Copy trunk dims onto wrapper ModelArgs so ``args.hidden_size`` works.

    qwen3_5's top-level ModelArgs is ``{model_type, text_config}`` only.
    """
    args = getattr(model, "args", None)
    if args is None:
        return
    existing = getattr(args, "hidden_size", None)
    if isinstance(existing, int) and existing > 0:
        return
    inner = getattr(model, "language_model", None) or getattr(model, "llm", None)
    source = getattr(inner, "args", None) if inner is not None else None
    if source is not None:
        _copy_missing_attrs(args, source)
        return
    text = getattr(args, "text_config", None)
    if isinstance(text, dict):
        for key, value in text.items():
            if hasattr(args, key):
                continue
            try:
                setattr(args, key, value)
            except Exception:
                pass

def _transformer_trunk(model):
    """Walk language_model / model wrappers to the module that owns `.layers`.

    Qwen3.5's top-level Model exposes ``.layers`` as a property but keeps
    ``args`` as a wrapper without ``hidden_size``. Prefer the nested trunk.
    Gemma 4 nests it one level deeper: Model.model (no ``.layers``) holds
    ``language_model``, the module with ``embed_tokens`` and the layers.
    """
    current = model
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        nxt = None
        for attr in ("language_model", "llm"):
            candidate = getattr(current, attr, None)
            if candidate is not None and candidate is not current:
                nxt = candidate
                break
        if nxt is None:
            candidate = getattr(current, "model", None)
            if (
                candidate is not None
                and candidate is not current
                and (
                    getattr(candidate, "layers", None) is not None
                    or getattr(candidate, "language_model", None) is not None
                )
            ):
                nxt = candidate
        if nxt is not None:
            current = nxt
            continue
        return current
    return model

def _resolve_hidden_dim(config: dict, model, inner) -> int:
    dim = _config_positive_int(config, "hidden_size", "dim", "n_embd")
    if dim <= 0:
        dim = _hidden_dim_from_args(getattr(model, "args", None))
    if dim <= 0:
        dim = _hidden_dim_from_args(getattr(inner, "args", None))
    if dim <= 0:
        embed = getattr(inner, "embed_tokens", None)
        weight = getattr(embed, "weight", None)
        if weight is not None:
            dim = int(weight.shape[-1])
    return dim

def _install_batch_kv_extend_dtype_fix() -> None:
    """mlx-lm BatchKVCache.extend pads an empty side with ``mx.array([])``,
    which is float32. Extending a bf16 cache with a just-inserted row then
    promotes the whole batch KV (and every attention output after it) to
    float32, roughly halving batched decode speed. Build the empty side in
    the populated side's dtype instead."""
    import mlx.core as mx
    from mlx_lm.models import cache as cache_mod

    cls = getattr(cache_mod, "BatchKVCache", None)
    if cls is None or getattr(cls.extend, "_aqd_dtype_fix", False):
        return
    original = cls.extend

    def extend(self, other):
        mine, theirs = self.keys, other.keys
        if (mine is None) != (theirs is None):
            ref_k = mine if mine is not None else theirs
            ref_v = self.values if mine is not None else other.values
            empty = self if mine is None else other
            bc = empty.offset.shape[0]
            empty.keys = mx.zeros((bc, ref_k.shape[1], 0, ref_k.shape[3]), dtype=ref_k.dtype)
            empty.values = mx.zeros((bc, ref_v.shape[1], 0, ref_v.shape[3]), dtype=ref_v.dtype)
        return original(self, other)

    extend._aqd_dtype_fix = True
    cls.extend = extend

def _is_glm(model) -> bool:
    """GLM-4.7-Flash (glm4_moe_lite). mlx-lm's models are packages (glm4_moe_lite/model.py, layers.py) since #2082, so
    compare the module prefix: the old `type(model).__module__ == G.__name__` test turned every GLM path off."""
    return type(model).__module__.startswith("mlx_lm.models.glm4_moe_lite")


def _install_glm4_moe_lite_decode_compile(model) -> bool:
    """mx.compile the fixed-shape decode sections of GLM-4.7-Flash (glm4_moe_lite):
    router (gate matmul + expert selection), MoE combine + shared expert, and the attention input side
    (projections, norms, rope, embed_q). Bit-identical logits; fewer kernels and less graph-building."""
    import mlx.core as mx

    try:
        import mlx_lm.models.glm4_moe_lite.layers as G
        scaled_dot_product_attention = _lm_sym("scaled_dot_product_attention")
    except ImportError:
        return False
    if not _is_glm(model) or getattr(G, "_aqd_decode_compiled", False):
        return False
    orig_gate, orig_moe, orig_attn = G.MoEGate.__call__, G.Glm4MoeLiteMoE.__call__, G.Glm4MoeLiteAttention.__call__
    gate_fns: dict = {}

    def gate_call(self, x):
        if x.shape[1] != 1:
            return orig_gate(self, x)
        key = (self.top_k, self.n_group, self.topk_group, self.routed_scaling_factor, self.norm_topk_prob)
        fn = gate_fns.get(key)
        if fn is None:
            def select(x, w, bias, _k=key):
                return G.group_expert_select(x @ w.T, bias, *_k)
            fn = gate_fns[key] = mx.compile(select)
        return fn(x, self.weight, self.e_score_correction_bias)

    @mx.compile
    def combine(y, scores, shared):
        return (y * scores[..., None]).sum(axis=-2).astype(y.dtype) + shared

    def moe_call(self, x):
        if x.shape[1] != 1 or self.config.n_shared_experts is None or self.sharding_group is not None:
            return orig_moe(self, x)
        inds, scores = self.gate(x)
        return combine(self.switch_mlp(x, inds), scores, self.shared_experts(x))

    def attn_call(self, x, mask=None, cache=None):
        if x.shape[1] != 1 or cache is None or self.q_lora_rank is None or not hasattr(cache, "update_and_fetch"):
            return orig_attn(self, x, mask, cache)
        fn = getattr(self, "_aqd_pre", None)
        if fn is None:
            def pre(x, offset):
                B = x.shape[0]
                q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
                q = q.reshape(B, 1, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
                q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
                ckv = self.kv_a_proj_with_mqa(x)
                ckv, k_pe = mx.split(ckv, [self.kv_lora_rank], axis=-1)
                k_pe = k_pe.reshape(B, 1, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
                kv_latent = mx.expand_dims(self.kv_a_layernorm(ckv), axis=1)
                q_pe = self.rope(q_pe, offset) * self.scale
                k_pe = self.rope(k_pe, offset)
                return self.embed_q(q_nope), q_pe, kv_latent, k_pe
            fn = self._aqd_pre = mx.compile(pre)
        offset = cache.offset if isinstance(cache.offset, mx.array) else mx.array(cache.offset)
        q_nope, q_pe, kv_latent, k_pe = fn(x, offset)
        kv_latent, k_pe = cache.update_and_fetch(kv_latent, k_pe)
        pe_scores = q_pe @ k_pe.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(mask, pe_scores, mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype))
        out = scaled_dot_product_attention(q_nope, kv_latent, kv_latent, cache=cache, scale=self.scale, mask=pe_scores)
        out = self.unembed_out(out).transpose(0, 2, 1, 3).reshape(x.shape[0], 1, -1)
        return self.o_proj(out)

    G.MoEGate.__call__, G.Glm4MoeLiteMoE.__call__, G.Glm4MoeLiteAttention.__call__ = gate_call, moe_call, attn_call
    G._aqd_decode_compiled = True
    return True

def _fast_prefill_enabled() -> bool:
    return os.environ.get("AQD_FAST_PREFILL", "1") not in ("0", "false", "no")

def _batch_has_no_padding(cache, batch: int) -> bool:
    """True when this cache's explicit causal mask equals plain bottom-right causal."""
    if batch != 1:
        return False
    pad = getattr(cache, "left_padding", None)
    if pad is None:
        return True
    import mlx.core as mx

    return int(mx.max(pad).item()) == 0

_SSM_MASK_DROPS = [0]


def _install_ssm_mask_drop() -> bool:
    """Recurrent-layer masks that are all true, dropped. The batch path's ArraysCache masks with
    (pos >= left_padding) & (pos < lengths); left_padding only ever decreases (advance), so a cache built with no
    padding stays all-valid, and checking that on the host per step would stall decode pipelining. Track it in
    Python instead (merge / extend keep it only if every part had it) and return None while it holds: the
    recurrence then takes its unmasked kernels (prefill: mlx-lm's packed kernel, ~1.4x the masked generic one,
    bitwise identical; decode: the fused single-token path) and mx.where(mask, qkv, 0) is skipped."""
    try:
        from mlx_lm.models.cache import ArraysCache
    except ImportError:
        return False
    if getattr(ArraysCache, "_aqd_mask_drop", False):
        return True
    import mlx.core as mx

    o_init, o_extend, o_make = ArraysCache.__init__, ArraysCache.extend, ArraysCache.make_mask
    o_merge = ArraysCache.__dict__.get("merge")

    def __init__(self, size, left_padding=None, *args, **kwargs):
        o_init(self, size, left_padding, *args, **kwargs)
        self._aqd_valid = not left_padding or not any(int(p) for p in left_padding)

    def extend(self, other):
        valid = getattr(self, "_aqd_valid", False) and getattr(other, "_aqd_valid", False)
        o_extend(self, other)
        self._aqd_valid = valid

    def make_mask(self, N: int, *args, **kwargs):
        if getattr(self, "_aqd_valid", False) and (
            self.lengths is None or (N > 1 and int(mx.min(self.lengths).item()) >= N)
        ):
            _SSM_MASK_DROPS[0] += 1
            return None
        return o_make(self, N, *args, **kwargs)

    ArraysCache.__init__, ArraysCache.extend, ArraysCache.make_mask = __init__, extend, make_mask
    if isinstance(o_merge, classmethod):
        merge_fn = o_merge.__func__

        def merge(cls, caches):
            out = merge_fn(cls, caches)
            out._aqd_valid = all(getattr(c, "_aqd_valid", False) for c in caches)
            return out

        ArraysCache.merge = classmethod(merge)
    ArraysCache._aqd_mask_drop = True
    return True


def _install_causal_string_mask() -> bool:
    """Model-agnostic prefill fix: BatchKVCache.make_mask always builds an explicit boolean
    mask, which sends mx.fast.scaled_dot_product_attention to its masked kernel (~30% slower
    at depth). With one row and no left padding that mask is exactly "causal" (bottom-right
    aligned), so return the string. Callers that ask for an array (return_array=True) or a
    window still get one."""
    try:
        from mlx_lm.models.cache import BatchKVCache
    except ImportError:
        return False
    if getattr(BatchKVCache, "_aqd_causal_string", False):
        return True
    orig = BatchKVCache.make_mask

    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        if (
            N > 1
            and not return_array
            and kwargs.get("window_size") is None
            and self.keys is not None
            and _batch_has_no_padding(self, int(self.keys.shape[0]))
        ):
            return "causal"
        return orig(self, N, return_array=return_array, **kwargs)

    BatchKVCache.make_mask = make_mask
    BatchKVCache._aqd_causal_string = True
    return True

def _install_mla_fast_prefill(model) -> bool:
    """Prefill (L > 1) path for GLM-4.7-Flash MLA attention. Decode is unchanged.

    - One fused SDPA over q=[q_nope|q_pe], k=[k_nope|k_pe] (head dim 256) instead of the
      materialised q_pe·k_peᵀ additive mask plus masked SDPA.
    - bf16 copies of the per-head K/V decompression weights (embed_q, unembed_out), ~9 MB per
      layer: the batched 4-bit matmul runs at ~7 TFLOPS for K=512, bf16 at ~25.
    - "causal" instead of the explicit mask when the batch has no left padding.
    Not bit-identical to the old path; against an fp32 attention reference both sit in the
    same bf16 noise band (KL ~1e-2, top-1 97–100%). 1.4x prefill at 0 depth, 1.8x at 24K.
    """
    import mlx.core as mx

    try:
        import mlx_lm.models.glm4_moe_lite.layers as G
    except ImportError:
        return False
    if not _is_glm(model) or getattr(G, "_aqd_fast_prefill", False):
        return False
    inner = G.Glm4MoeLiteAttention.__call__

    def dequantized(ml):
        if hasattr(ml, "scales"):
            return mx.dequantize(
                ml.weight, ml.scales, getattr(ml, "biases", None), ml.group_size, ml.bits,
                mode=getattr(ml, "mode", "affine"),
            ).astype(mx.bfloat16)
        return ml.weight

    def call(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        if L == 1 or cache is None or self.q_lora_rank is None:
            return inner(self, x, mask, cache)
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        ckv = self.kv_a_proj_with_mqa(x)
        ckv, k_pe = mx.split(ckv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        kv_latent = mx.expand_dims(self.kv_a_layernorm(ckv), axis=1)
        q_pe = self.rope(q_pe, cache.offset)
        k_pe = self.rope(k_pe, cache.offset)
        kv_latent, k_pe = cache.update_and_fetch(kv_latent, k_pe)
        weights = self.__dict__.get("_aqd_kv_weights")
        if weights is None:
            weights = (dequantized(self.embed_q), dequantized(self.unembed_out))
            mx.eval(*weights)
            object.__setattr__(self, "_aqd_kv_weights", weights)
        k_nope = kv_latent @ weights[0]
        v = kv_latent @ weights[1].swapaxes(-1, -2)
        T = k_nope.shape[2]
        k = mx.concatenate(
            [k_nope, mx.broadcast_to(k_pe, (B, self.num_heads, T, self.qk_rope_head_dim))], axis=-1
        )
        q = mx.concatenate([q_nope, q_pe], axis=-1)
        if mask is not None and not isinstance(mask, str) and _batch_has_no_padding(cache, B):
            mask = "causal"
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))

    G.Glm4MoeLiteAttention.__call__ = call
    G._aqd_fast_prefill = True
    return True

MTP_FILE = "mtp.safetensors"
# aqd-mtp-v2 (written by mlx_mtp.py): keys in the published layout, `mtp.` + the head's names with its
# one layer as `mtp.layers.0.*`, readable by other MLX engines (mlx-serve, oMLX). aqd-mtp-v1 files used the head
# module's own names (`fc.*`, `layer.*`, ...); both load.
MTP_FORMAT = "aqd-mtp-v2"


def mtp_export_names(params: dict) -> dict:
    """Head-module parameter names -> the published `mtp.*` layout (aqd-mtp-v2)."""
    out = {}
    for k, v in params.items():
        out["mtp.layers.0." + k[len("layer."):] if k.startswith("layer.") else "mtp." + k] = v
    return out


def mtp_module_names(weights: dict) -> dict:
    """An MTP file's tensors -> the head module's parameter names: v2 (`mtp.*`) is mapped back, v1 passes through."""
    if not any(k.startswith("mtp.") for k in weights):
        return weights
    out = {}
    for k, v in weights.items():
        if not k.startswith("mtp."):
            raise ValueError(f"mixed MTP key layouts: {k!r}")
        k = k[len("mtp."):]
        out["layer." + k[len("layers.0."):] if k.startswith("layers.0.") else k] = v
    return out


def glm_mtp_head(model):
    """Empty MTP head (GLM-4.x / DeepSeek-V3 style, depth 1) shaped for `model`:
    enorm(embed(x_{t+1})) ++ hnorm(h_t) -> eh_proj -> one decoder layer -> head_norm -> shared lm_head."""
    import mlx.nn as nn
    import mlx_lm.models.glm4_moe_lite.layers as G

    args = model.args
    hidden, eps = args.hidden_size, args.rms_norm_eps

    class MtpHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = G.Glm4MoeLiteDecoderLayer(args, args.num_hidden_layers)
            self.eh_proj = nn.Linear(2 * hidden, hidden, bias=False)
            self.enorm = nn.RMSNorm(hidden, eps=eps)
            self.hnorm = nn.RMSNorm(hidden, eps=eps)
            self.head_norm = nn.RMSNorm(hidden, eps=eps)

        def advance(self, h_prev, next_ids, cache):
            """Run the MTP layer over pairs (h_i, x_{i+1}); returns its hidden states."""
            create_attention_mask = _lm_sym("create_attention_mask")

            import mlx.core as mx

            e = self.enorm(model.model.embed_tokens(next_ids))
            u = self.eh_proj(mx.concatenate([e, self.hnorm(h_prev)], axis=-1))
            mask = create_attention_mask(u, cache, return_array=True)
            return self.layer(u, mask, cache)

        def __call__(self, h_prev, next_ids, cache):
            u = self.advance(h_prev, next_ids, cache)
            return model.lm_head(self.head_norm(u[:, -1:, :]))[:, -1, :]

    return MtpHead()

def _install_mla_small_l() -> bool:
    """L in 2..4 (MTP verify) on GLM MLA: attend over the latent cache like decode does.
    The prefill path would decompress K/V for the whole context on every 2-token step."""
    import mlx.core as mx

    try:
        import mlx_lm.models.glm4_moe_lite.layers as G
        scaled_dot_product_attention = _lm_sym("scaled_dot_product_attention")
    except ImportError:
        return False
    if getattr(G, "_aqd_small_l", False):
        return True
    inner = G.Glm4MoeLiteAttention.__call__

    def call(self, x, mask=None, cache=None):
        B, L, _ = x.shape
        if L == 1 or L > 4 or cache is None or self.q_lora_rank is None:
            return inner(self, x, mask, cache)
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.reshape(B, L, self.num_heads, self.q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)
        ckv = self.kv_a_proj_with_mqa(x)
        ckv, k_pe = mx.split(ckv, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(B, L, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)
        latent = mx.expand_dims(self.kv_a_layernorm(ckv), axis=1)
        q_pe = self.rope(q_pe, cache.offset)
        k_pe = self.rope(k_pe, cache.offset)
        latent, k_pe = cache.update_and_fetch(latent, k_pe)
        pe = (q_pe * self.scale) @ k_pe.swapaxes(-1, -2)
        T = latent.shape[2]
        if mask is None or isinstance(mask, str):
            mask = mx.arange(T)[None, :] <= (mx.arange(L)[:, None] + T - L)
        pe = mx.where(mask, pe, mx.array(mx.finfo(pe.dtype).min, pe.dtype))
        out = scaled_dot_product_attention(
            self.embed_q(q_nope), latent, latent, cache=cache, scale=self.scale, mask=pe
        )
        out = self.unembed_out(out).transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(out)

    G.Glm4MoeLiteAttention.__call__ = call
    G._aqd_small_l = True
    return True

def qwen_mtp_head(model):
    """Empty MTP head for qwen3_5 (Qwen3.8 / Qwen3-Next style, depth 1):
    fc([pre_fc_norm_embedding(embed(x_{t+1})), pre_fc_norm_hidden(h_t)]) -> one full-attention
    decoder layer -> norm -> shared lm_head. h_t is the trunk's post-norm hidden state."""
    import mlx.core as mx
    import mlx.nn as nn
    create_attention_mask = _lm_sym("create_attention_mask")

    trunk, lm_fn, args, _ = _q35_parts(model)
    QL = _q35().QL
    hidden, eps = args.hidden_size, args.rms_norm_eps

    class MtpHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(2 * hidden, hidden, bias=False)
            self.pre_fc_norm_embedding = nn.RMSNorm(hidden, eps=eps)
            self.pre_fc_norm_hidden = nn.RMSNorm(hidden, eps=eps)
            self.layer = QL.DecoderLayer(args, args.full_attention_interval - 1)  # full attention
            self.norm = nn.RMSNorm(hidden, eps=eps)

        def advance(self, h_prev, next_ids, cache):
            e = self.pre_fc_norm_embedding(trunk.embed_tokens(next_ids))
            u = self.fc(mx.concatenate([e, self.pre_fc_norm_hidden(h_prev)], axis=-1))
            return self.layer(u, create_attention_mask(u, cache), cache)

        def __call__(self, h_prev, next_ids, cache):
            u = self.advance(h_prev, next_ids, cache)
            return lm_fn(self.norm(u[:, -1:, :]))[:, -1, :]

    return MtpHead()


def quantize_qwen4_mtp_head(head, group_size: int, bits: int) -> None:
    """Quantize a qwen4_exp MTP head like mlx_lm.convert quantizes the trunk: every linear and embedding whose input
    width the group size divides, except the MoE router (`mlp.gate`, kept bf16)."""
    import mlx.nn as nn

    def pred(path, m):
        return (hasattr(m, "to_quantized") and not path.endswith("mlp.gate")
                and m.weight.shape[-1] % group_size == 0)

    nn.quantize(head, group_size=group_size, bits=bits, class_predicate=pred)


def quantize_mtp_head(head, group_size: int, bits: int, router_bits: int = 8) -> None:
    """Quantize an MTP head like the MLX trunk: MoE router gates (gate, shared_expert_gate) at
    router_bits, everything else at bits. Used by the extractor and by load_mtp, so they agree."""
    import mlx.nn as nn

    def pred(path, module):
        if not hasattr(module, "to_quantized"):
            return False
        if path.endswith(("mlp.gate", "shared_expert_gate")):
            return {"group_size": group_size, "bits": router_bits}
        return {"group_size": group_size, "bits": bits}

    nn.quantize(head, group_size=group_size, bits=bits, class_predicate=pred)


def _prefix_rows_head(model, k: int):
    """Output head restricted to token ids [0, k) (BPE ids are roughly frequency ordered), for
    drafting: a draft only decides what is tried, the verifier's own sample decides what is kept."""
    import mlx.core as mx
    import mlx.nn as nn

    lm = getattr(model, "language_model", model)
    head = getattr(lm, "lm_head", None) or getattr(model, "lm_head", None)
    if head is None or not isinstance(head, nn.QuantizedLinear) or k >= head.weight.shape[0]:
        return None
    f = nn.QuantizedLinear(head.group_size, 1, bias=False, group_size=head.group_size, bits=head.bits)
    f.weight = mx.contiguous(head.weight[:k])
    f.scales = mx.contiguous(head.scales[:k])
    if getattr(head, "biases", None) is not None:
        f.biases = mx.contiguous(head.biases[:k])
    else:
        f.pop("biases", None)
    mx.eval(f.parameters())
    return f


def _lm_logits(lm, h):
    if getattr(getattr(lm, "args", None), "tie_word_embeddings", False):
        return lm.model.embed_tokens.as_linear(h)
    return lm.lm_head(h)


_SPEC_VERIFY = [False]
# Most rows one gated-DeltaNet verify call snapshots (sampled token + drafts). Single-node MTP drafts at most 3;
# split MTP raises it to its draft depth + 1 (deeper drafts pay off when a network round trip dominates).
_VERIFY_MAX_ROWS = [4]
_SPEC_TRACE = os.environ.get("AQD_SPEC_TRACE") == "1"
_EARLY_FIRST = [os.environ.get("AQD_EARLY_FIRST", "1") not in ("0", "false", "no")]
_MTP_ADAPT = [_setting("AQD_MTP_ADAPT").strip().lower() not in ("0", "false", "no", "off")]
_MTP_STOCH = [_setting("AQD_MTP_STOCH") not in ("0", "false", "no")]
# Overlap host graph building with GPU work inside a (synchronous) MTP step: drafts are submitted before the
# verify graph is built, and the verify submits its hidden state every _SPEC_PIPELINE[0] layers. Same ops, same
# results; 0 disables.
_SPEC_PIPELINE = [int(_setting("AQD_SPEC_PIPELINE"))]
# DSpark gating (see MlxEngine._dspark_verify): running accepted-per-step floor, and tokens decoded plainly before
# speculation is tried again.
_DSPARK_MIN_ACC = [float(_setting("AQD_DSPARK_MIN_ACC"))]
_DSPARK_COOL = [int(_setting("AQD_DSPARK_COOL"))]


def _fuse_qlinear(mods):
    """One QuantizedLinear whose output rows are `mods`' rows stacked (same bits, group, mode, no
    bias). Each output row is the same dot product as before, so results only change where MLX
    picks a different kernel for the new row count (see callers)."""
    import mlx.core as mx
    import mlx.nn as nn

    m0 = mods[0]
    for m in mods:
        if (
            not isinstance(m, nn.QuantizedLinear) or "bias" in m or m.bits != m0.bits
            or m.group_size != m0.group_size or getattr(m, "mode", "affine") != getattr(m0, "mode", "affine")
        ):
            return None
    f = nn.QuantizedLinear(m0.group_size, 1, bias=False, group_size=m0.group_size, bits=m0.bits)
    f.weight = mx.concatenate([m.weight for m in mods], 0)
    f.scales = mx.concatenate([m.scales for m in mods], 0)
    if getattr(m0, "biases", None) is not None:
        f.biases = mx.concatenate([m.biases for m in mods], 0)
    else:
        f.pop("biases", None)
    return f


# Decode-only paths (stacked b/a and router projections, fused MoE glue) are used for steps of up to this
# many tokens per row: one decode token or an MTP verify (2-4). Bit-identical there (matrix-vector kernels).
_DECODE_ROWS = 4
_F32_ROWS_MAX = 8


def _f32_rows(x, wT):
    """f32 x @ wT where each row is MLX's one-row matrix-vector product. MLX runs an f32 matmul of 2+ rows as a
    TF32 GEMM on GPUs with neural accelerators (M5): ~1e-3 relative off the one-row result, so a draft-verify row
    would not equal the decode step it stands for (router logits shift, an expert pick can flip). Rows past
    _F32_ROWS_MAX (prefill) keep the GEMM. AQD_F32_ROWS=0 restores the plain matmul."""
    import mlx.core as mx

    rows = x.size // x.shape[-1]
    if rows == 1 or rows > _F32_ROWS_MAX or x.dtype != mx.float32 or not _F32_ROWS_ON[0]:
        return x @ wT
    x2 = x.reshape(rows, x.shape[-1])
    return mx.concatenate([x2[i:i + 1] @ wT for i in range(rows)]).reshape(*x.shape[:-1], wT.shape[-1])


_MOE_HEADER = """
constant float AQD_FP4[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
inline float aqd_e4m3(uint b) {
  uint v = b & 127;
  ushort u = ushort((v << 7) | (((v + 1) >> 7) << 14) | (((b >> 7) & 1) << 15));
  return float(as_type<half>(u)) * 256.0f;
}
inline float aqd_fp4(uint b) {  // e2m1 nibble -> float (as mlx: half bits << 9, * 2^14)
  const float v = float(as_type<half>(ushort((b & 7u) << 9))) * 16384.0f;
  return (b & 8u) ? -v : v;
}
inline float aqd_e8m0(uint b) { return as_type<float>(b == 0 ? 0x400000u : (b << 23)); }
inline float aqd_e4m3_val(uint b) {  // fp8 e4m3 element
  return aqd_e4m3(b);
}
// picks of expert e = idx[p], served by the threadgroup of its first pick p; returns n (0: not the first)
template <int ROWS, int P>
inline int aqd_tile(const device uint* idx, uint p, thread uint* picks) {
  const uint e = idx[p];
  for (uint q = 0; q < p; q++) if (idx[q] == e) return 0;
  int n = 0;
  for (uint q = p; q < P && n < ROWS; q++) if (idx[q] == e) picks[n++] = q;
  for (int j = n; j < ROWS; j++) picks[j] = picks[0];
  return n;
}
"""

# tiles: one per distinct expert, in first-pick order: texp[t] (0xffffffff past the last), tpick[t * ROWS + j]
_MOE_GROUP_SRC = """
    const uint p = thread_position_in_grid.x;
    if (p >= P) return;
    const uint e = idx[p];
    bool first = true;
    uint slot = 0;
    for (uint q = 0; q < p; q++) {
      if (idx[q] == e) first = false;
      bool fq = true;
      for (uint r = 0; r < q; r++) if (idx[r] == idx[q]) { fq = false; break; }
      if (fq) slot++;
    }
    if (!first) { return; }
    texp[slot] = e;
    int n = 0;
    for (uint q = p; q < P && n < ROWS; q++) if (idx[q] == e) tpick[slot * ROWS + n++] = q;
    for (int j = n; j < ROWS; j++) tpick[slot * ROWS + j] = 0xffffffffu;
"""

# gate_up: w (E, 2I, K) rows alternate gate / up. out h (P, I) = swiglu(gate, up) per pick, bf16.
# grid (32, SGS * NTG, P), threadgroup (32, SGS, 1); half-SIMD h of simdgroup s owns intermediate row i.
_MOE_UP_SRC = """
    const uint tt = threadgroup_position_in_grid.z;
    const uint e = texp[tt];
    if (e == 0xffffffffu) return;
    uint picks[ROWS];
    int n = 0;
    for (int j = 0; j < ROWS; j++) { const uint q = tpick[tt * ROWS + j]; picks[j] = q == 0xffffffffu ? picks[0] : q; n += q != 0xffffffffu; }
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane & 15u;
    const uint i = (threadgroup_position_in_grid.y * SGS + simdgroup_index_in_threadgroup) * 2 + (lane >> 4);
    constexpr int VPL = 16;                  // values a lane a sweep
    constexpr int SW = 16 * VPL;             // values a sweep (one half-SIMD)
    constexpr int NSW = K / SW;
    constexpr int WPR = FMT == 0 ? K / 8 : K / 4;     // uint32 per weight row
    constexpr int SPR = K / GS;                       // scales per row
    const size_t rg = size_t(e) * (2 * I) + 2 * i;    // gate row, up row = rg + 1
    const device uint* wg = w + rg * WPR;
    const device uint* wu = wg + WPR;
    const device uchar* sg = scales + rg * SPR;
    const device uchar* su = sg + SPR;
    float ag[ROWS], au[ROWS];
    for (int j = 0; j < ROWS; j++) { ag[j] = 0.0f; au[j] = 0.0f; }
    for (int s = 0; s < NSW; s++) {
      const int k0 = s * SW + int(sub) * VPL;
      float qg[VPL], qu[VPL];
      float scg, scu;
      if (FMT == 0) {
        const uint2 g2 = *(const device uint2*)(wg + k0 / 8);
        const uint2 u2 = *(const device uint2*)(wu + k0 / 8);
        scg = aqd_e4m3(sg[k0 / 16]); scu = aqd_e4m3(su[k0 / 16]);
        for (int t = 0; t < 8; t++) {
          qg[t] = aqd_fp4(g2.x >> (4 * t)); qg[8 + t] = aqd_fp4(g2.y >> (4 * t));
          qu[t] = aqd_fp4(u2.x >> (4 * t)); qu[8 + t] = aqd_fp4(u2.y >> (4 * t));
        }
      } else {
        const uint4 g4 = *(const device uint4*)(wg + k0 / 4);
        const uint4 u4 = *(const device uint4*)(wu + k0 / 4);
        scg = aqd_e8m0(sg[k0 / 32]); scu = aqd_e8m0(su[k0 / 32]);
        const uint gw[4] = {g4.x, g4.y, g4.z, g4.w}, uw[4] = {u4.x, u4.y, u4.z, u4.w};
        for (int c = 0; c < 4; c++) for (int t = 0; t < 4; t++) {
          qg[4 * c + t] = aqd_e4m3_val((gw[c] >> (8 * t)) & 255u);
          qu[4 * c + t] = aqd_e4m3_val((uw[c] >> (8 * t)) & 255u);
        }
      }
      for (int j = 0; j < ROWS; j++) {
        if (j < n) {
          const device bfloat4* xp = (const device bfloat4*)(x + size_t(picks[j] / KSEL) * K + k0);
          float dg = 0.0f, du = 0.0f;
          for (int c = 0; c < VPL / 4; c++) {
            const float4 xv = float4(xp[c]);
            dg += xv.x * qg[4 * c] + xv.y * qg[4 * c + 1] + xv.z * qg[4 * c + 2] + xv.w * qg[4 * c + 3];
            du += xv.x * qu[4 * c] + xv.y * qu[4 * c + 1] + xv.z * qu[4 * c + 2] + xv.w * qu[4 * c + 3];
          }
          ag[j] += scg * dg;
          au[j] += scu * du;
        }
      }
    }
    const float inv = HGS ? gscale[e] / (448.0f * 6.0f) : 1.0f;
    for (int j = 0; j < ROWS; j++) {
      float g = ag[j], u = au[j];
      g += simd_shuffle_xor(g, 8); g += simd_shuffle_xor(g, 4); g += simd_shuffle_xor(g, 2); g += simd_shuffle_xor(g, 1);
      u += simd_shuffle_xor(u, 8); u += simd_shuffle_xor(u, 4); u += simd_shuffle_xor(u, 2); u += simd_shuffle_xor(u, 1);
      if (sub == 0 && j < n) {
        // gate_up output rounds to bf16 (as the stock projection), then the soft-capped SwiGLU in f32
        const float gb = float(bfloat(g * inv)), ub = float(bfloat(u * inv));
        const float gc = metal::precise::tanh(gb / float(GCAP)) * float(GCAP);
        const float uc = metal::precise::tanh(ub / float(UCAP)) * float(UCAP);
        const float sig = 1.0f / (1.0f + metal::precise::exp(-gb));
        h[size_t(picks[j]) * I + i] = bfloat(gc * sig * uc);
      }
    }
"""

# down: w (E, D, I). in h (P, I), out y (P, D) bf16. half-SIMD owns output row d. 8 values a lane a sweep.
_MOE_DOWN_SRC = """
    const uint tt = threadgroup_position_in_grid.z;
    const uint e = texp[tt];
    if (e == 0xffffffffu) return;
    uint picks[ROWS];
    int n = 0;
    for (int j = 0; j < ROWS; j++) { const uint q = tpick[tt * ROWS + j]; picks[j] = q == 0xffffffffu ? picks[0] : q; n += q != 0xffffffffu; }
    const uint lane = thread_index_in_simdgroup;
    const uint sub = lane & 15u;
    const uint d = (threadgroup_position_in_grid.y * SGS + simdgroup_index_in_threadgroup) * 2 + (lane >> 4);
    constexpr int VPL = 8;
    constexpr int SW = 16 * VPL;
    constexpr int NSW = I / SW;
    constexpr int WPR = FMT == 0 ? I / 8 : I / 4;
    constexpr int SPR = I / GS;
    const size_t rr = size_t(e) * D + d;
    const device uint* wr = w + rr * WPR;
    const device uchar* sr = scales + rr * SPR;
    float acc[ROWS];
    for (int j = 0; j < ROWS; j++) acc[j] = 0.0f;
    for (int s = 0; s < NSW; s++) {
      const int k0 = s * SW + int(sub) * VPL;
      float q[VPL];
      float sc;
      if (FMT == 0) {
        const uint w1 = wr[k0 / 8];
        sc = aqd_e4m3(sr[k0 / 16]);
        for (int t = 0; t < 8; t++) q[t] = aqd_fp4(w1 >> (4 * t));
      } else {
        const uint2 w2 = *(const device uint2*)(wr + k0 / 4);
        sc = aqd_e8m0(sr[k0 / 32]);
        for (int t = 0; t < 4; t++) { q[t] = aqd_e4m3_val((w2.x >> (8 * t)) & 255u); q[4 + t] = aqd_e4m3_val((w2.y >> (8 * t)) & 255u); }
      }
      for (int j = 0; j < ROWS; j++) {
        if (j < n) {
          const device bfloat4* xp = (const device bfloat4*)(h + size_t(picks[j]) * I + k0);
          const float4 a = float4(xp[0]), b = float4(xp[1]);
          const float dd = a.x * q[0] + a.y * q[1] + a.z * q[2] + a.w * q[3] + b.x * q[4] + b.y * q[5] + b.z * q[6] + b.w * q[7];
          acc[j] += sc * dd;
        }
      }
    }
    const float inv = HGS ? gscale[e] / (448.0f * 6.0f) : 1.0f;
    for (int j = 0; j < ROWS; j++) {
      float v = acc[j];
      v += simd_shuffle_xor(v, 8); v += simd_shuffle_xor(v, 4); v += simd_shuffle_xor(v, 2); v += simd_shuffle_xor(v, 1);
      if (sub == 0 && j < n) y[size_t(picks[j]) * D + d] = bfloat(v * inv);
    }
"""

_MOE_K = {}
# Simdgroups per threadgroup of the fast MoE kernels (AQD_INKLING_MOE_SGS). Each output row is one half-simdgroup's
# whatever the count, so the value changes speed only; a count that does not divide the rows falls back to 4.
_MOE_SGS = int(_setting("AQD_INKLING_MOE_SGS"))


def _moe_kern(name, src, inputs, out):
    import mlx.core as mx

    if name not in _MOE_K:
        _MOE_K[name] = mx.fast.metal_kernel(name=name, input_names=inputs, output_names=[out], source=src, header=_MOE_HEADER,
                                        ensure_row_contiguous=True)
    return _MOE_K[name]


def _moe_fast_fits(ex):
    if float(ex.act_fn.gate_softcap) != int(ex.act_fn.gate_softcap) or float(ex.act_fn.up_softcap) != int(ex.act_fn.up_softcap):
        return False
    for lin in (ex.gate_up_proj, ex.down_proj):
        mode = getattr(lin, "mode", "affine")
        if not ((mode == "nvfp4" and lin.bits == 4 and lin.group_size == 16) or (mode == "mxfp8" and lin.bits == 8 and lin.group_size == 32)):
            return False
    return True


def _moe_fast_rows(ex, x2, idx):
    """Fast Inkling experts for 1..8 rows (decode + draft verify): x2 (R, D) bf16, idx (R, k) -> (R, k, D) bf16.
    Each expert read once for all its picks (tiles from one small group kernel), half-SIMD per weight row with wide
    loads, gate+up + soft-capped SwiGLU fused; a pick's result does not depend on the picks sharing its tile.
    Rounding-level vs stock mlx-lm (own arithmetic; approved for Inkling decode/verify, KL-checked)."""
    import mlx.core as mx

    R, k = idx.shape
    P = R * k
    gu, dn = ex.gate_up_proj, ex.down_proj
    D = x2.shape[-1]
    I = dn["weight"].shape[-1] * 32 // dn.bits
    fmt = 0 if gu.mode == "nvfp4" else 2
    hgs = int("global_scale" in gu)
    z = mx.zeros((1,), mx.float32)
    fi = idx.reshape(-1).astype(mx.uint32)
    sgs = _MOE_SGS if I % (2 * _MOE_SGS) == 0 and D % (2 * _MOE_SGS) == 0 else 4
    if "g" not in _MOE_K:
        _MOE_K["g"] = mx.fast.metal_kernel(name="aqd_ink_moe_group", input_names=["idx"], output_names=["texp", "tpick"], source=_MOE_GROUP_SRC,
                                       ensure_row_contiguous=True)
    texp, tpick = _MOE_K["g"](inputs=[fi], template=[("P", P), ("ROWS", R)], grid=(P, 1, 1), threadgroup=(P, 1, 1),
                          output_shapes=[(P,), (P * R,)], output_dtypes=[mx.uint32, mx.uint32], init_value=4294967295.0)
    h = _moe_kern("aqd_ink_moe_up", _MOE_UP_SRC, ["w", "scales", "gscale", "x", "texp", "tpick"], "h")(
        inputs=[gu["weight"], gu["scales"], gu["global_scale"] if hgs else z, x2, texp, tpick],
        template=[("K", D), ("I", I), ("P", P), ("ROWS", R), ("KSEL", k), ("FMT", fmt), ("GS", gu.group_size), ("HGS", hgs),
                  ("SGS", sgs), ("GCAP", int(ex.act_fn.gate_softcap)), ("UCAP", int(ex.act_fn.up_softcap))],
        grid=(32, sgs * (I // (2 * sgs)), P), threadgroup=(32, sgs, 1), output_shapes=[(P, I)], output_dtypes=[mx.bfloat16])[0]
    hgs = int("global_scale" in dn)
    y = _moe_kern("aqd_ink_moe_down", _MOE_DOWN_SRC, ["w", "scales", "gscale", "h", "texp", "tpick"], "y")(
        inputs=[dn["weight"], dn["scales"], dn["global_scale"] if hgs else z, h, texp, tpick],
        template=[("D", D), ("I", I), ("P", P), ("ROWS", R), ("FMT", fmt), ("GS", dn.group_size), ("HGS", hgs), ("SGS", sgs)],
        grid=(32, sgs * (D // (2 * sgs)), P), threadgroup=(32, sgs, 1), output_shapes=[(P, D)], output_dtypes=[mx.bfloat16])[0]
    return y.reshape(R, k, D)


_MG_FUSED_ON = [_setting("AQD_INKLING_MG_FUSED") not in ("0", "false", "no")]

_SCONV_VERIFY_ON = [_setting("AQD_INKLING_SCONV_VERIFY") not in ("0", "false", "no")]

_ROUTER_ROWS_ON = [_setting("AQD_INKLING_ROUTER_ROWS") not in ("0", "false", "no")]

_DSPARK_ADAPT = [_setting("AQD_DSPARK_ADAPT") not in ("0", "false", "no")]
_DSPARK_STOCH = [_setting("AQD_DSPARK_STOCH") not in ("0", "false", "no")]

# stacked attention projections up to this many rows (verify rows up to 8; rounding-level past one row,
# approved for Inkling decode/verify). AQD_INKLING_STACK_ROWS=4 restores the bit-exact limit.
_STACK_ROWS = [int(_setting("AQD_INKLING_STACK_ROWS"))]

# draft cost relative to a one-row verify step: base + per drafted token (M5 Pro: 3.5 ms + 0.45 ms / 28 ms)
_DSPARK_DRAFT_COST = [float(x) for x in _setting("AQD_DSPARK_DRAFT_COST").split(",")]

_MGB_ON = [_setting("AQD_INKLING_MGB") not in ("0", "false", "no")]
_MGB_FN = [None]

_DCONV_ON = [_setting("AQD_INKLING_DCONV") not in ("0", "false", "no")]


_RING_ON = [_setting("AQD_INKLING_LINEAR_RING") not in ("0", "false", "no")]
_RING_HEAD = 256  # headroom rows: one compaction (copy of a window) per ~256 tokens


def _ring_normalize(kv) -> None:
    """Linear (temporal-order, headroom) sliding-window cache -> mlx-lm's RotatingKVCache layout (newest
    min(n, max_size) keys in temporal order, _idx at the end), before anything outside DSpark rounds reads it."""
    if not getattr(kv, "_aqd_lin", False):
        return
    n = kv._aqd_n
    keep = min(n, kv.max_size)
    kv.keys = kv.keys[..., n - keep:n, :]
    kv.values = kv.values[..., n - keep:n, :]
    kv._idx = keep
    kv._aqd_lin = False


def _install_linear_ring() -> bool:
    """During DSpark rounds (taps on), sliding-window caches keep their keys in temporal order in a buffer with
    headroom: a 1..8-row update writes in place and returns the newest max_size - 1 + L keys (what mlx-lm's
    concatenating multi-token update returns, without copying the window every step); rollback just shortens it.
    Normalized back to mlx-lm's layout for any other use (state, trim, masks, other updates)."""
    try:
        import mlx.core as mx
        from mlx_lm.models.cache import RotatingKVCache
    except ImportError:
        return False
    if getattr(RotatingKVCache, "_aqd_ring", False):
        return True
    orig_update = RotatingKVCache.update_and_fetch
    orig_state = RotatingKVCache.state
    orig_trim = RotatingKVCache.trim
    orig_mask = RotatingKVCache.make_mask

    def update(self, keys, values):
        L = keys.shape[2]
        if not (_RING_ON[0] and _DSPARK_TAP["on"]) or self.keep or L > 8 or self.keys is None:
            _ring_normalize(self)
            return orig_update(self, keys, values)
        B, H, _, D = keys.shape
        if not getattr(self, "_aqd_lin", False):
            k, v = self._temporal_order(self.keys), self._temporal_order(self.values)
            n = k.shape[2]
            cap = n + L + _RING_HEAD
            bk = mx.zeros((B, H, cap, D), keys.dtype); bv = mx.zeros((B, H, cap, values.shape[3]), values.dtype)
            bk[..., :n, :] = k
            bv[..., :n, :] = v
            self.keys, self.values, self._aqd_n, self._aqd_lin = bk, bv, n, True
        n = self._aqd_n
        if n + L > self.keys.shape[2]:
            keep = min(n, self.max_size - 1)
            cap = keep + L + _RING_HEAD
            bk = mx.zeros((B, H, cap, D), keys.dtype); bv = mx.zeros((B, H, cap, values.shape[3]), values.dtype)
            bk[..., :keep, :] = self.keys[..., n - keep:n, :]
            bv[..., :keep, :] = self.values[..., n - keep:n, :]
            self.keys, self.values, n = bk, bv, keep
        self.keys[..., n:n + L, :] = keys
        self.values[..., n:n + L, :] = values
        n += L
        self._aqd_n = n
        self.offset += L
        self._idx = n
        lo = max(n - (self.max_size - 1 + L), 0)
        return self.keys[..., lo:n, :], self.values[..., lo:n, :]

    def state_get(self):
        _ring_normalize(self)
        return orig_state.fget(self)

    def trim(self, n):
        _ring_normalize(self)
        return orig_trim(self, n)

    def make_mask(self, *a, **k):
        _ring_normalize(self)
        return orig_mask(self, *a, **k)

    RotatingKVCache.update_and_fetch = update
    RotatingKVCache.state = property(state_get, orig_state.fset)
    RotatingKVCache.trim = trim
    RotatingKVCache.make_mask = make_mask
    RotatingKVCache._aqd_ring = True
    return True


_SPLITK_ON = [_setting("AQD_INKLING_SPLITK_ATTN") not in ("0", "false", "no")]

_F32_ROWS_ON = [_setting("AQD_F32_ROWS") not in ("0", "false", "no")]


def _gdn_project(self, inputs):
    """GatedDeltaNet input projections -> qkv, z (B, S, Hv, Dv), b, a; fused where installed."""
    import mlx.core as mx

    B, S, _ = inputs.shape
    if "_aqd_qkvz" in self:
        qkv, z = mx.split(self._aqd_qkvz(inputs), [self.conv_dim], axis=-1)
    else:
        qkv, z = self.in_proj_qkv(inputs), self.in_proj_z(inputs)
    if S <= _DECODE_ROWS and "_aqd_ba" in self:  # matrix-vector path only: bit-identical there
        b, a = mx.split(self._aqd_ba(inputs), 2, axis=-1)
    else:
        b, a = self.in_proj_b(inputs), self.in_proj_a(inputs)
    return qkv, z.reshape(B, S, self.num_v_heads, self.head_v_dim), b, a


_GDN_ROWS_SRC = """
    auto n = thread_position_in_grid.z;
    auto b_idx = n / Hv;
    auto hv_idx = n % Hv;
    auto hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = Dk / 32;
    auto q_ = q + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto k_ = k + b_idx * T * Hk * Dk + hk_idx * Dk;
    auto v_ = v + b_idx * T * Hv * Dv + hv_idx * Dv;
    y += b_idx * T * Hv * Dv + hv_idx * Dv;
    auto dk_idx = thread_position_in_threadgroup.x;
    auto dv0 = thread_position_in_grid.y * R;
    auto i_state = state_in + (n * Dv + dv0) * Dk;
    auto o_state = state_out + (n * Dv + dv0) * Dk;
    float state[R][n_per_t];
    for (int r = 0; r < R; ++r)
      for (int i = 0; i < n_per_t; ++i) state[r][i] = static_cast<float>(i_state[r * Dk + n_per_t * dk_idx + i]);
    auto g_ = g + b_idx * T * Hv;
    auto beta_ = beta + b_idx * T * Hv;
    for (int t = 0; t < T; ++t) {
      if (MASKED && !mask[b_idx * T + t]) {
        if (thread_index_in_simdgroup == 0)
          for (int r = 0; r < R; ++r) y[dv0 + r] = static_cast<InT>(0);
        q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
        continue;
      }
      float kk[n_per_t], qq[n_per_t];
      for (int i = 0; i < n_per_t; ++i) { kk[i] = k_[n_per_t * dk_idx + i]; qq[i] = q_[n_per_t * dk_idx + i]; }
      float gg = g_[hv_idx];
      float kv[R];
      for (int r = 0; r < R; ++r) {
        kv[r] = 0.0f;
        for (int i = 0; i < n_per_t; ++i) { state[r][i] = state[r][i] * gg; kv[r] += state[r][i] * kk[i]; }
      }
      for (int r = 0; r < R; ++r) kv[r] = simd_sum(kv[r]);
      float out[R];
      for (int r = 0; r < R; ++r) {
        auto delta = (v_[dv0 + r] - kv[r]) * beta_[hv_idx];
        out[r] = 0.0f;
        for (int i = 0; i < n_per_t; ++i) { state[r][i] = state[r][i] + kk[i] * delta; out[r] += state[r][i] * qq[i]; }
      }
      for (int r = 0; r < R; ++r) out[r] = simd_sum(out[r]);
      if (thread_index_in_simdgroup == 0)
        for (int r = 0; r < R; ++r) y[dv0 + r] = static_cast<InT>(out[r]);
      SNAPSHOT
      q_ += Hk * Dk; k_ += Hk * Dk; v_ += Hv * Dv; y += Hv * Dv; g_ += Hv; beta_ += Hv;
    }
    for (int r = 0; r < R; ++r)
      for (int i = 0; i < n_per_t; ++i) o_state[r * Dk + n_per_t * dk_idx + i] = static_cast<StT>(state[r][i]);
"""


_GDN_SNAPSHOT = [None]  # set by _install_gdn_rows_kernel: one-launch recurrence with per-token states
# Packaged mlx-lm ships its own packed kernel for unmasked steps (bitwise identical to the generic one, which
# the rows kernel matches): use it there and keep the rows kernel for masked (batch prefill) steps.
_GDN_ROWS_UNMASKED = [None]


def _install_gdn_rows_kernel() -> bool:
    """Gated-delta recurrence with 4 state rows per simdgroup instead of 1: same per-row arithmetic
    and reduction order as mlx-lm's kernel (bit-identical), but 4x fewer simdgroups walk the
    sequential T loop and q/k/g/beta are loaded once per 4 rows. 1.45x at 2K tokens, 1.55x at 8K.
    Scalar g (with or without a step mask); vectorized g keeps the stock kernel."""
    import mlx.core as mx

    try:
        GD = _q35().R  # module whose global gated_delta_kernel gated_delta_update calls
    except ImportError:
        return False
    if getattr(GD, "_aqd_rows", False):
        return True
    if not mx.metal.is_available():
        return False
    src = _GDN_ROWS_SRC.replace("SNAPSHOT", "")
    kernel = mx.fast.metal_kernel(
        name="aqd_gated_delta_rows", input_names=["q", "k", "v", "g", "beta", "state_in", "T"],
        output_names=["y", "state_out"], source=src.replace("MASKED && !mask[b_idx * T + t]", "false"),
    )
    kernel_masked = mx.fast.metal_kernel(
        name="aqd_gated_delta_rows_mask", input_names=["q", "k", "v", "g", "beta", "state_in", "T", "mask"],
        output_names=["y", "state_out"], source=src.replace("MASKED && ", ""),
    )
    snap_src = """if (t < T - 1)
        for (int r = 0; r < R; ++r)
          for (int i = 0; i < n_per_t; ++i)
            snaps[(t * (B * Hv) + n) * Dv * Dk + (dv0 + r) * Dk + n_per_t * dk_idx + i] = static_cast<StT>(state[r][i]);"""
    snap_kernel = mx.fast.metal_kernel(
        name="aqd_gated_delta_rows_snap", input_names=["q", "k", "v", "g", "beta", "state_in", "T", "B"],
        output_names=["y", "state_out", "snaps"], source=_GDN_ROWS_SRC.replace("SNAPSHOT", snap_src).replace("MASKED && !mask[b_idx * T + t]", "false"),
    )

    def with_snapshots(q, k, v, g, beta, state):
        """(y, final state, states after each of the first T-1 tokens [T-1, B, Hv, Dv, Dk])."""
        B, T, Hk, Dk = k.shape
        Hv, Dv = v.shape[2:]
        return snap_kernel(
            inputs=[q, k, v, g, beta, state, T, B],
            template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("R", 4)],
            grid=(32, Dv // 4, B * Hv), threadgroup=(32, 4, 1),
            output_shapes=[(B, T, Hv, Dv), state.shape, (max(T - 1, 1),) + tuple(state.shape)],
            output_dtypes=[q.dtype, state.dtype, state.dtype],
        )

    _GDN_SNAPSHOT[0] = with_snapshots
    orig = GD.gated_delta_kernel

    def gated_delta_kernel(q, k, v, g, beta, state, mask=None):
        B, T, Hk, Dk = k.shape
        Hv, Dv = v.shape[2:]
        if g.ndim != 3 or Dk % 32 or Dv % 4 or (mask is None and _GDN_ROWS_UNMASKED[0] is False):
            return orig(q, k, v, g, beta, state, mask)
        # The batch prefill path always passes a (pos < length) mask: masked steps write y = 0
        # and leave the state untouched, exactly as the stock masked kernel does.
        return (kernel_masked if mask is not None else kernel)(
            inputs=[q, k, v, g, beta, state, T] + ([mask] if mask is not None else []),
            template=[("InT", q.dtype), ("StT", state.dtype), ("Dk", Dk), ("Dv", Dv), ("Hk", Hk), ("Hv", Hv), ("R", 4)],
            grid=(32, Dv // 4, B * Hv), threadgroup=(32, 4, 1),
            output_shapes=[(B, T, Hv, Dv), state.shape], output_dtypes=[q.dtype, state.dtype],
        )

    if _GDN_ROWS_UNMASKED[0] is None:
        _GDN_ROWS_UNMASKED[0] = not _q35().packaged
    GD.gated_delta_kernel = gated_delta_kernel
    GD._aqd_rows = True
    return True


_MOE_GLUE = [None]  # (scores, combine) kernels while active
_NO_SORT = [False]  # stacked split rows: keep the unsorted gather (one matrix-vector per row and expert, as alone)
_MULTI_ROWS = [False]  # stacked split rows: QuantizedLinear goes through _rows_qmm (bit-identical to one job alone)
_ROWS = {}  # _rows_selftest result: kernel ok, mlx exact row cap, kernel


_QMV_ROWS_SRC = """
    // mlx affine_qmv_wide (k_lanes 8, 4-bit) with every input vector in one tile: mlx caps a tile at 5 vectors and
    // re-reads the weights per tile; each vector's arithmetic (lane-strided groups, 8-value sub-chunks, shuffle
    // ladder) does not depend on the tile, so the outputs are bit-identical while the weights are read once.
    constexpr int k_lanes = 8;
    constexpr int rps = 32 / k_lanes;
    constexpr int sub = 8;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const short k_lane = simd_lid % k_lanes;
    const short sg_row = simd_lid / k_lanes;
    const int out_row = threadgroup_position_in_grid.y * (rps * 2) + rps * simd_gid + sg_row;
    const int row = min(out_row, N - 1);
    const int in_g = K / GS;
    const device uint32_t* wrow = (const device uint32_t*)w + row * (K / 8);
    const device T* srow = scales + row * in_g;
    const device T* brow = biases + row * in_g;
    float result[V];
    for (int v = 0; v < V; v++) result[v] = 0;
    for (int g = k_lane; g < in_g; g += k_lanes) {
      const float s = float(srow[g]);
      const float b = float(brow[g]);
      const float s16 = s / 16.0f;
      for (int sc = 0; sc < GS / sub; sc++) {
        const int k0 = g * GS + sc * sub;
        const uint32_t q = wrow[k0 / 8];
        float w_dq[sub];
        for (int i = 0; i < 4; i++) {
          const uint8_t byte = (q >> (8 * i)) & 0xff;
          w_dq[2 * i] = s * (byte & 0x0f) + b;
          w_dq[2 * i + 1] = s16 * (byte & 0xf0) + b;
        }
#pragma unroll
        for (int v = 0; v < V; v++) {
          const device bfloat4* xc = (const device bfloat4*)(x + v * K + k0);
          const float4 x0 = float4(xc[0]);
          const float4 x1 = float4(xc[1]);
          float acc = 0;
          acc += x0[0] * w_dq[0]; acc += x0[1] * w_dq[1]; acc += x0[2] * w_dq[2]; acc += x0[3] * w_dq[3];
          acc += x1[0] * w_dq[4]; acc += x1[1] * w_dq[5]; acc += x1[2] * w_dq[6]; acc += x1[3] * w_dq[7];
          result[v] += acc;
        }
      }
    }
    for (int v = 0; v < V; v++) {
      result[v] += simd_shuffle_down(result[v], 4);
      result[v] += simd_shuffle_down(result[v], 2);
      result[v] += simd_shuffle_down(result[v], 1);
    }
    if (k_lane == 0 && out_row < N) {
      for (int v = 0; v < V; v++) y[v * N + out_row] = static_cast<T>(result[v]);
    }
"""
_ROWS_MAX = 16

_GATHER_ROWS_SRC = """
    // mlx affine_gather_qmv_fast (qmv_fast_impl, 4-bit, group 64) for all pairs that picked the same expert in one
    // threadgroup (pairs sorted by expert; seg_start marks where a threadgroup begins, at most PMAX pairs each):
    // each pair's arithmetic is mlx's, the expert's weights are read once for all of them.
    constexpr int vpt = 16;
    constexpr int block = 512;
    constexpr int sstep = GS / vpt;
    const uint t = threadgroup_position_in_grid.z;
    if (!seg_start[t]) return;
    const uint e = sorted_e[t];
    int n = 1;
    while (n < PMAX && t + n < P && sorted_e[t + n] == e) n++;
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int out_row = threadgroup_position_in_grid.y * 8 + simd_gid * 4;
    const int in_w = K * 4 / 8;
    const int in_g = K / GS;
    const device uint8_t* ws = (const device uint8_t*)w + (long)e * N * in_w + (long)out_row * in_w + simd_lid * 8;
    const device T* sc = scales + (long)e * N * in_g + (long)out_row * in_g + simd_lid / sstep;
    const device T* bi = biases + (long)e * N * in_g + (long)out_row * in_g + simd_lid / sstep;
    float result[PMAX][4];
    for (int j = 0; j < PMAX; j++) for (int r = 0; r < 4; r++) result[j][r] = 0;
    for (int k = 0; k < K; k += block) {
#pragma unroll
      for (int j = 0; j < PMAX; j++) {
        if (j < n) {
          const device T* xj = x + (long)sorted_x[t + j] * K + k + simd_lid * vpt;
          float x_thread[vpt];
          float sum = 0;
          for (int i = 0; i < vpt; i += 4) {
            sum += float(xj[i]) + float(xj[i + 1]) + float(xj[i + 2]) + float(xj[i + 3]);
            x_thread[i] = xj[i];
            x_thread[i + 1] = xj[i + 1] / 16.0f;
            x_thread[i + 2] = xj[i + 2] / 256.0f;
            x_thread[i + 3] = xj[i + 3] / 4096.0f;
          }
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const device uint16_t* wl = (const device uint16_t*)(ws + r * in_w);
            const float s = sc[r * in_g];
            const float b = bi[r * in_g];
            float accum = 0;
            for (int i = 0; i < vpt / 4; i++) {
              accum += (x_thread[4 * i] * (wl[i] & 0x000f) + x_thread[4 * i + 1] * (wl[i] & 0x00f0) +
                        x_thread[4 * i + 2] * (wl[i] & 0x0f00) + x_thread[4 * i + 3] * (wl[i] & 0xf000));
            }
            result[j][r] += s * accum + sum * b;
          }
        }
      }
      ws += block * 4 / 8;
      sc += block / GS;
      bi += block / GS;
    }
#pragma unroll
    for (int j = 0; j < PMAX; j++) {
      if (j < n) {
        for (int r = 0; r < 4; r++) {
          const float v = simd_sum(result[j][r]);
          if (simd_lid == 0) y[(long)order[t + j] * N + out_row + r] = static_cast<T>(v);
        }
      }
    }
"""
_GATHER_PMAX = 8
_GATHER_MIN_PAIRS = 64  # below this the sort costs more than the shared expert reads save (and mlx does not sort)


def _gather_prep(ei):
    """Pairs sorted by expert: (order, sorted experts, threadgroup starts) for _gather_rows; one per MoE layer."""
    import mlx.core as mx

    P = ei.size
    order = mx.argsort(ei).astype(mx.uint32)
    se = ei[order].astype(mx.uint32)
    ar = mx.arange(P)
    start = mx.concatenate([mx.array([True]), se[1:] != se[:-1]])
    seg = ((ar - mx.cummax(mx.where(start, ar, 0))) % _GATHER_PMAX == 0).astype(mx.uint8)
    return order, se, seg


def _gather_rows(lin, x2, xi, prep):
    """QuantizedSwitchLinear over (pair -> x row xi, expert): (P, N), bit-identical to its unsorted gather_qmm."""
    import mlx.core as mx

    order, se, seg = prep
    P, K = se.size, x2.shape[-1]
    N = lin["weight"].shape[1]
    return _ROWS["gather"](inputs=[lin["weight"], lin["scales"], lin["biases"], x2, se, xi[order].astype(mx.uint32), order, seg],
                           template=[("T", x2.dtype), ("K", K), ("N", N), ("P", P), ("PMAX", _GATHER_PMAX), ("GS", 64)],
                           grid=(32, 2 * (N // 8), P), threadgroup=(32, 2, 1), output_shapes=[(P, N)],
                           output_dtypes=[x2.dtype])[0]


def _gather_rows_fits(lin, K: int) -> bool:
    return (_ROWS.get("gather_ok", False) and lin.bits == 4 and lin.group_size == 64
            and getattr(lin, "mode", "affine") == "affine" and lin.get("biases") is not None and "bias" not in lin
            and K % 512 == 0 and lin["weight"].shape[1] % 8 == 0)


def _switch_rows(sw, x, indices):
    """SwitchGLU (fused gate+up) for stacked split rows: each expert read once for every pair that picked it."""
    import mlx.core as mx

    k, P, D = indices.shape[-1], indices.size, x.shape[-1]
    M = P // k
    prep = _gather_prep(indices.reshape(-1))
    gu = _gather_rows(sw._aqd_gu, x.reshape(M, D), mx.repeat(mx.arange(M), k), prep)
    g, u = mx.split(gu, 2, axis=-1)
    h = sw.activation(u, g)
    return _gather_rows(sw.down_proj, h, mx.arange(P), prep).reshape(*indices.shape, -1)


def _rows_selftest() -> dict:
    """Once per process: is _QMV_ROWS_SRC bit-identical to mlx's own several-row matrix-vector product here (mlx
    version and GPU generation decide the kernel), and up to how many rows does mlx alone stay on that per-row path?
    Random weights; reference = the same rows two at a time."""
    if _ROWS:
        return _ROWS
    import mlx.core as mx

    kernel = mx.fast.metal_kernel(name="aqd_qmv_rows", input_names=["w", "scales", "biases", "x"],
                                  output_names=["y"], source=_QMV_ROWS_SRC)
    key = mx.random.key(7)
    kernel_ok, cap = True, _ROWS_MAX
    for K, N, bits in ((2048, 8200, 4), (4096, 2048, 4), (2048, 1024, 4), (2048, 264, 8)):
        k1, k2, key = mx.random.split(key, 3)
        wq, sc, bi = mx.quantize(mx.random.normal((N, K), key=k1).astype(mx.bfloat16), group_size=64, bits=bits)
        x = mx.random.normal((_ROWS_MAX, K), key=k2).astype(mx.bfloat16)
        qm = lambda a: mx.quantized_matmul(a, wq, sc, bi, transpose=True, group_size=64, bits=bits)
        ref = mx.concatenate([qm(x[i : i + 2]) for i in range(0, _ROWS_MAX, 2)])
        if bits == 4:
            got = kernel(inputs=[wq, sc, bi, x], template=[("T", mx.bfloat16), ("V", _ROWS_MAX), ("K", K), ("N", N),
                         ("GS", 64)], grid=(32, 2 * ((N + 7) // 8), 1), threadgroup=(32, 2, 1),
                         output_shapes=[(_ROWS_MAX, N)], output_dtypes=[mx.bfloat16])[0]
            kernel_ok = kernel_ok and bool(mx.array_equal(got, ref).item())
        m = 2
        while m < cap and bool(mx.array_equal(qm(x[: m + 1]), ref[: m + 1]).item()):
            m += 1
        cap = m
    gather = mx.fast.metal_kernel(name="aqd_gather_rows", input_names=["w", "scales", "biases", "x", "sorted_e",
                                  "sorted_x", "order", "seg_start"], output_names=["y"], source=_GATHER_ROWS_SRC)
    _ROWS.update(kernel_ok=kernel_ok, cap=cap, kernel=kernel, gather=gather, gather_ok=True)
    gather_ok = True
    for N, K in ((1024, 2048), (2048, 512)):
        k1, k2, k3, key = mx.random.split(key, 4)
        wq, sc, bi = mx.quantize(mx.random.normal((40, N, K), key=k1).astype(mx.bfloat16) * 0.05, group_size=64, bits=4)
        idx = mx.random.randint(0, 12, (_ROWS_MAX, 8), key=k2).astype(mx.uint32)  # repeats: shared experts
        x = mx.random.normal((_ROWS_MAX, 8, K), key=k3).astype(mx.bfloat16)
        ref = mx.gather_qmm(x.reshape(_ROWS_MAX, 8, 1, K), wq, sc, bi, rhs_indices=idx, transpose=True, group_size=64,
                            bits=4).reshape(-1, N)
        lin = {"weight": wq, "scales": sc, "biases": bi}
        got = _gather_rows(lin, x.reshape(-1, K), mx.arange(idx.size), _gather_prep(idx.reshape(-1)))
        gather_ok = gather_ok and bool(mx.array_equal(got, ref).item())
    _ROWS["gather_ok"] = gather_ok
    # Split stacked passes use the kernels only on request (AQD_SPLIT_ROWS_KERNEL=1: measured -6% .. +2.5% end to
    # end there); MTP verify of 6+ rows on dense trunks uses the matrix kernel whenever it passed the self-test.
    _ROWS["split_ok"] = kernel_ok and _setting("AQD_SPLIT_ROWS_KERNEL") in ("1", "true", "yes")
    log_mlx(f"multi-row kernel self-test: {'bit-identical' if kernel_ok else 'mismatch (mlx kept)'}"
            f"{', used by split stacked passes' if _ROWS['split_ok'] else ''}; mlx exact up to {cap} rows")
    return _ROWS


def _rows_qmm(self, x, orig):
    """QuantizedLinear while _MULTI_ROWS is set: the rows of several jobs, bit-identical to each job's own call.
    4-bit affine group-64 bf16 -> the multi-row kernel; anything else -> mlx in chunks it keeps on its per-row path."""
    import mlx.core as mx

    K = x.shape[-1]
    M = x.size // K
    t = _ROWS
    if M < 2:
        return orig(self, x)
    if (t["kernel_ok"] and M <= _ROWS_MAX and self.bits == 4 and self.group_size == 64 and K % 64 == 0
            and getattr(self, "mode", "affine") == "affine" and x.dtype == mx.bfloat16 and self.get("biases") is not None):
        w = self["weight"]
        N = w.shape[0]
        y = t["kernel"](inputs=[w, self["scales"], self["biases"], x.reshape(M, K)],
                        template=[("T", x.dtype), ("V", M), ("K", K), ("N", N), ("GS", 64)],
                        grid=(32, 2 * ((N + 7) // 8), 1), threadgroup=(32, 2, 1),
                        output_shapes=[(M, N)], output_dtypes=[x.dtype])[0].reshape(*x.shape[:-1], N)
        return y + self["bias"] if "bias" in self else y
    if M <= t["cap"]:
        return orig(self, x)
    flat = x.reshape(M, K)
    return mx.concatenate([orig(self, flat[i : i + t["cap"]]) for i in range(0, M, t["cap"])]).reshape(
        *x.shape[:-1], -1)


def _install_rows_qmm() -> None:
    import mlx.nn as nn

    QL = nn.QuantizedLinear
    if getattr(QL, "_aqd_rows", False):
        return
    orig = QL.__call__

    def call(self, x):
        if _MULTI_ROWS[0]:
            return _rows_qmm(self, x, orig)
        return orig(self, x)

    QL.__call__ = call
    QL._aqd_rows = True


def _moe_glue_kernels():
    """Decode-step MoE glue as two Metal kernels, bit-identical to the mlx op sequence they replace
    (checked on 300 random cases and teacher-forced logits): mlx sums bf16 sequentially in bf16, its
    bf16 Sigmoid uses the precise exp, and every step here rounds to bf16 explicitly so no FMA
    contraction skips a rounding point.
      scores(gates, inds)            = take_along_axis(gates, inds) / its sum          (3 kernels -> 1)
      combine(y, scores, shared, sg) = (y * scores).sum(-2) + sigmoid(sg) * shared      (5 kernels -> 1)"""
    import mlx.core as mx

    if not mx.metal.is_available():
        return None
    scores_k = mx.fast.metal_kernel(name="aqd_moe_scores", input_names=["gates", "inds"], output_names=["scores"], source="""
        uint row = thread_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        T acc = T(0);
        T v[K];
        for (int e = 0; e < K; ++e) { v[e] = gates[row * E + inds[row * K + e]]; acc = acc + v[e]; }
        if (lane < K) scores[row * K + lane] = v[lane] / acc;
    """)
    combine_k = mx.fast.metal_kernel(name="aqd_moe_combine", input_names=["y", "scores", "shared", "sg"], output_names=["out"], source="""
        uint d = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        if (d >= D) return;
        T acc = T(0);
        for (int e = 0; e < K; ++e) {
          T p = static_cast<T>(static_cast<float>(y[(row * K + e) * D + d]) * static_cast<float>(scores[row * K + e]));
          acc = static_cast<T>(static_cast<float>(acc) + static_cast<float>(p));
        }
        T x = sg[row];
        T yy = T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(x)))));
        T sig = (x < T(0)) ? yy : T(1) - yy;
        T t = static_cast<T>(static_cast<float>(sig) * static_cast<float>(shared[row * D + d]));
        out[row * D + d] = static_cast<T>(static_cast<float>(acc) + static_cast<float>(t));
    """)

    topk_k = mx.fast.metal_kernel(name="aqd_moe_topk", input_names=["gates"], output_names=["inds", "scores"], source="""
        // Top-K of one row (E values) as mlx argpartition(kth=-K)[..., -K:] returns it (a stable ascending
        // sort: equal values keep index order), then scores = vals / sequential bf16 sum. Slot K of inds
        // is the shared expert (index E), served by the same gather matmuls.
        uint row = thread_position_in_grid.y;
        uint lane = thread_index_in_simdgroup;
        constexpr int PER = E / 32;
        float v[PER];
        bool taken[PER];
        for (int i = 0; i < PER; ++i) { v[i] = static_cast<float>(gates[row * E + lane * PER + i]); taken[i] = false; }
        int sel[K];
        for (int r = 0; r < K; ++r) {
          float bv = -1.0f; int bi = -1;
          for (int i = 0; i < PER; ++i) {
            int id = lane * PER + i;
            if (!taken[i] && (v[i] > bv || (v[i] == bv && id > bi))) { bv = v[i]; bi = id; }
          }
          float mv = simd_max(bv);
          int mi = simd_max(bv == mv ? bi : -1);
          sel[r] = mi;
          if (mi >= 0 && uint(mi) / PER == lane) taken[mi % PER] = true;
        }
        if (lane == 0) {
          T vals[K];
          T acc = T(0);
          for (int p = 0; p < K; ++p) {
            int id = sel[K - 1 - p];
            inds[row * (K + 1) + p] = id;
            vals[p] = gates[row * E + id];
            acc = acc + vals[p];
          }
          inds[row * (K + 1) + K] = E;
          for (int p = 0; p < K; ++p) scores[row * K + p] = vals[p] / acc;
        }
    """)
    combine9_k = mx.fast.metal_kernel(name="aqd_moe_combine_shared", input_names=["y", "scores", "sg"], output_names=["out"], source="""
        uint d = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        if (d >= D) return;
        T acc = T(0);
        for (int e = 0; e < K; ++e) {
          T p = static_cast<T>(static_cast<float>(y[(row * (K + 1) + e) * D + d]) * static_cast<float>(scores[row * K + e]));
          acc = static_cast<T>(static_cast<float>(acc) + static_cast<float>(p));
        }
        T x = sg[row];
        T yy = T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(x)))));
        T sig = (x < T(0)) ? yy : T(1) - yy;
        T t = static_cast<T>(static_cast<float>(sig) * static_cast<float>(y[(row * (K + 1) + K) * D + d]));
        out[row * D + d] = static_cast<T>(static_cast<float>(acc) + static_cast<float>(t));
    """)

    route_k = mx.fast.metal_kernel(name="aqd_moe_route", input_names=["logits"], output_names=["inds", "scores"], source="""
    // E == 256: mlx softmax_single_row runs 64 threads x 4 reads; thread t holds [4t, 4t+4). Lane l here plays
    // threads l (values 4l..) and l+32 (values 128+4l..), so both simd_sums see the same lanes and order.
    uint row = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    const device T* lg = logits + row * STRIDE;
    float a[4], b[4];
    for (int i = 0; i < 4; ++i) { a[i] = static_cast<float>(lg[4 * lane + i]); b[i] = static_cast<float>(lg[128 + 4 * lane + i]); }
    float ma = Limits<float>::finite_min, mb = Limits<float>::finite_min;
    for (int i = 0; i < 4; ++i) { ma = (ma < a[i]) ? a[i] : ma; mb = (mb < b[i]) ? b[i] : mb; }
    float m = metal::max(simd_max(ma), simd_max(mb));
    float sa = 0, sb = 0;
    for (int i = 0; i < 4; ++i) { a[i] = metal::fast::exp(a[i] - m); sa += a[i]; }
    for (int i = 0; i < 4; ++i) { b[i] = metal::fast::exp(b[i] - m); sb += b[i]; }
    float S0 = simd_sum(sa), S1 = simd_sum(sb);
    float total = simd_sum(lane == 0 ? S0 : (lane == 1 ? S1 : 0.0f));
    float inv = 1 / total;
    float v[8];
    for (int i = 0; i < 4; ++i) { v[i] = static_cast<float>(static_cast<T>(a[i] * inv)); v[4 + i] = static_cast<float>(static_cast<T>(b[i] * inv)); }
    bool taken[8] = {false, false, false, false, false, false, false, false};
    int sel[K]; float selv[K];
    for (int r = 0; r < K; ++r) {
      float bv = -1.0f; int bi = -1;
      for (int i = 0; i < 8; ++i) {
        int id = (i < 4) ? 4 * int(lane) + i : 128 + 4 * int(lane) + (i - 4);
        if (!taken[i] && (v[i] > bv || (v[i] == bv && id > bi))) { bv = v[i]; bi = id; }
      }
      float mv = simd_max(bv);
      int mi = simd_max(bv == mv ? bi : -1);
      sel[r] = mi; selv[r] = mv;
      int ol = (mi < 128) ? mi / 4 : (mi - 128) / 4;
      int os = (mi < 128) ? mi % 4 : 4 + mi % 4;
      if (uint(ol) == lane) taken[os] = true;
    }
    if (lane == 0) {
      T vals[K]; T acc = T(0);
      for (int p = 0; p < K; ++p) { int id = sel[K - 1 - p]; inds[row * (K + SLOT) + p] = id; vals[p] = static_cast<T>(selv[K - 1 - p]); acc = acc + vals[p]; }
      if (SLOT) inds[row * (K + SLOT) + K] = 256;  // shared expert slot
      for (int p = 0; p < K; ++p) scores[row * K + p] = vals[p] / acc;
    }
""")
    combine_sg_k = mx.fast.metal_kernel(name="aqd_moe_combine_sg", input_names=["y", "scores", "logits"], output_names=["out"], source="""
        uint d = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        if (d >= D) return;
        T acc = T(0);
        for (int e = 0; e < K; ++e) {
          T p = static_cast<T>(static_cast<float>(y[(row * (K + 1) + e) * D + d]) * static_cast<float>(scores[row * K + e]));
          acc = static_cast<T>(static_cast<float>(acc) + static_cast<float>(p));
        }
        T x = logits[row * STRIDE + STRIDE - 1];  // shared_expert_gate logit, last column of the stacked router
        T yy = T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(x)))));
        T sig = (x < T(0)) ? yy : T(1) - yy;
        T t = static_cast<T>(static_cast<float>(sig) * static_cast<float>(y[(row * (K + 1) + K) * D + d]));
        out[row * D + d] = static_cast<T>(static_cast<float>(acc) + static_cast<float>(t));
    """)

    def route(logits, k, slot=True):
        """[.., 257] stacked router logits -> (inds [.., k (+1 shared slot)], scores [.., k])."""
        lead = logits.shape[:-1]
        n = logits.size // logits.shape[-1]
        return route_k(inputs=[logits], template=[("T", logits.dtype), ("STRIDE", logits.shape[-1]), ("K", k), ("SLOT", int(slot))],
                       grid=(32, n, 1), threadgroup=(32, 1, 1), output_shapes=[lead + (k + int(slot),), lead + (k,)],
                       output_dtypes=[mx.uint32, logits.dtype])

    def combine_dense(y, scores, shared, logits):
        d, k = y.shape[-1], scores.shape[-1]
        n = scores.size // k
        return combine_dense_k(inputs=[y, scores, shared, logits], template=[("T", y.dtype), ("D", d), ("K", k), ("STRIDE", logits.shape[-1])],
                               grid=(d, n, 1), threadgroup=(256, 1, 1), output_shapes=[shared.shape], output_dtypes=[y.dtype])[0]

    combine_dense_k = mx.fast.metal_kernel(name="aqd_moe_combine_dense", input_names=["y", "scores", "shared", "logits"], output_names=["out"], source="""
        uint d = thread_position_in_grid.x;
        uint row = thread_position_in_grid.y;
        if (d >= D) return;
        T acc = T(0);
        for (int e = 0; e < K; ++e) {
          T p = static_cast<T>(static_cast<float>(y[(row * K + e) * D + d]) * static_cast<float>(scores[row * K + e]));
          acc = static_cast<T>(static_cast<float>(acc) + static_cast<float>(p));
        }
        T x = logits[row * STRIDE + STRIDE - 1];
        T yy = T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(x)))));
        T sig = (x < T(0)) ? yy : T(1) - yy;
        T t = static_cast<T>(static_cast<float>(sig) * static_cast<float>(shared[row * D + d]));
        out[row * D + d] = static_cast<T>(static_cast<float>(acc) + static_cast<float>(t));
    """)

    def combine_sg(y, scores, logits):
        d, k = y.shape[-1], scores.shape[-1]
        n = scores.size // k
        return combine_sg_k(inputs=[y, scores, logits], template=[("T", y.dtype), ("D", d), ("K", k), ("STRIDE", logits.shape[-1])],
                            grid=(d, n, 1), threadgroup=(256, 1, 1), output_shapes=[y.shape[:-2] + (d,)], output_dtypes=[y.dtype])[0]

    def topk(gates, k):
        e = gates.shape[-1]
        n = gates.size // e
        lead = gates.shape[:-1]
        return topk_k(inputs=[gates], template=[("T", gates.dtype), ("E", e), ("K", k)], grid=(32, n, 1), threadgroup=(32, 1, 1),
                      output_shapes=[lead + (k + 1,), lead + (k,)], output_dtypes=[mx.uint32, gates.dtype])

    def combine_shared(y, scores, sg):
        d, k = y.shape[-1], scores.shape[-1]
        n = scores.size // k
        return combine9_k(inputs=[y, scores, sg], template=[("T", y.dtype), ("D", d), ("K", k)],
                          grid=(d, n, 1), threadgroup=(256, 1, 1), output_shapes=[y.shape[:-2] + (d,)], output_dtypes=[y.dtype])[0]

    def scores(gates, inds):
        n = gates.size // gates.shape[-1]
        return scores_k(inputs=[gates, inds], template=[("T", gates.dtype), ("E", gates.shape[-1]), ("K", inds.shape[-1])],
                        grid=(32, n, 1), threadgroup=(32, 1, 1), output_shapes=[inds.shape], output_dtypes=[gates.dtype])[0]

    def combine(y, scores, shared, sg):
        d, k = y.shape[-1], scores.shape[-1]
        n = scores.size // k
        return combine_k(inputs=[y, scores, shared, sg], template=[("T", y.dtype), ("D", d), ("K", k)],
                         grid=(d, n, 1), threadgroup=(256, 1, 1), output_shapes=[shared.shape], output_dtypes=[y.dtype])[0]

    return scores, combine, topk, combine_shared, route, combine_sg, combine_dense


def _append_shared_expert(moe, sw) -> bool:
    """Store the shared expert as expert index E (= num_experts) in the stacked routed-expert weights, so a
    decode step runs routed + shared experts in the same two gather matmuls (gather_qmv on that slot is
    bit-identical to the dense qmv). The dense shared expert stays for prefill. ~2 MB per layer."""
    import mlx.core as mx

    sh = moe.shared_expert
    gp, up, dp = sh.gate_proj, sh.up_proj, sh.down_proj
    gu, dn = sw._aqd_gu, sw.down_proj
    if not all(getattr(q, "bits", None) == gu.bits and getattr(q, "group_size", None) == gu.group_size for q in (gp, up, dp, dn)):
        return False
    if gp.weight.shape[0] * 2 != gu.weight.shape[1] or dp.weight.shape != dn.weight.shape[1:] or dn.weight.shape[0] != moe.num_experts:
        return False
    for name, rows in (("weight", None), ("scales", None), ("biases", None)):
        a, b = getattr(gp, name, None), getattr(up, name, None)
        if a is None:
            continue
        setattr(gu, name, mx.concatenate([getattr(gu, name), mx.concatenate([a, b], 0)[None]], 0))
        setattr(dn, name, mx.concatenate([getattr(dn, name), getattr(dp, name)[None]], 0))
    object.__setattr__(moe, "_aqd_shared_slot", True)
    return True


_GDN_DECODE = [None]


def _gdn_pre_src(qk_eps: str, beta_expr: str, silu_sig: str, src: str) -> str:
    return src.replace("QK_EPS", qk_eps).replace("BETA_EXPR", beta_expr).replace("SILU_SIG", silu_sig)


def _gdn_decode_kernels():
    """GatedDeltaNet single-token glue as two kernels around the recurrence, bit-identical to mlx-lm's op sequence
    (checked on all 30 layers): pre = conv window update + depthwise conv + silu + per-head rms_norm(q, k) * scale +
    sigmoid(b) + g; post = gated RMSNorm. Matching notes: nn.silu and compute_g are mx.compile'd, so their
    Sigmoid / LogAddExp use metal::exp as JIT code builds it (fast exp), while uncompiled mx.sigmoid gets the
    precompiled precise exp; mlx's Exp struct is always precise; log1p is mlx's bf16 overload."""
    import mlx.core as mx

    if not mx.metal.is_available():
        return None
    # q/k RMS eps and beta's sigmoid follow the installed mlx-lm (see _q35): flat layout uses eps 1e-6 and the
    # precompiled (precise exp) sigmoid; packaged layout uses eps 1e-6/Dk and a compiled (fast exp) sigmoid.
    ns = _q35()
    qk_eps = "%.17gf" % ns.qk_eps(128 ** -0.5)
    if ns.beta_fast_exp:
        beta_expr = "((bb) < T(0) ? (T(1) / (T(1) + metal::exp(metal::abs(bb)))) : (T(1) - T(1) / (T(1) + metal::exp(metal::abs(bb)))))"
    else:
        beta_expr = ("((bb) < T(0) ? (T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(bb)))))) : "
                     "(T(1) - T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(bb)))))))")
    fast = "((X) < T(0) ? (T(1) / (T(1) + metal::exp(metal::abs(X)))) : (T(1) - T(1) / (T(1) + metal::exp(metal::abs(X)))))"
    precise = ("((X) < T(0) ? (T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(X)))))) : "
               "(T(1) - T(1) / (T(1) + T(metal::precise::exp(float(metal::abs(X)))))))")
    silu_sig = (precise if _jit_sigmoid_precise() else fast).replace("X", "cv")  # nn.silu is mx.compile'd
    pre_k = mx.fast.metal_kernel(name="aqd_gdn_pre_%d%d" % (int(ns.beta_fast_exp), int(_jit_sigmoid_precise())), input_names=["qkvz", "ba", "conv_state", "cw", "A_log", "dt_bias"],
                                 output_names=["q", "k", "v", "g", "beta", "window"], source=_gdn_pre_src(qk_eps, beta_expr, silu_sig, r"""
    // grid: x = 32 lanes, y = channel group of 128 (q HK heads | k HK heads | v HV heads), z = token (row * S + t).
    // window = [conv_state (3 rows); the S new qkv rows]: token t convolves window rows t..t+3.
    uint lane = thread_index_in_simdgroup;
    uint grp = threadgroup_position_in_grid.y;
    uint tok = threadgroup_position_in_grid.z;
    uint row = tok / S, t = tok % S;
    const device T* st = conv_state + row * 3 * C;
    device T* win = window + row * (3 + S) * C;
    float vals[4];
    float ss = 0.0f;
    for (int i = 0; i < 4; ++i) {
      int c = grp * 128 + 4 * lane + i;
      T xw[4];
      for (int j = 0; j < 4; ++j) {
        int r = int(t) + j;
        xw[j] = r < 3 ? st[r * C + c] : qkvz[(row * S + r - 3) * QKVZ_STRIDE + c];
      }
      if (t == 0)
        for (int r = 0; r < 3 + S; ++r) win[r * C + c] = r < 3 ? st[r * C + c] : qkvz[(row * S + r - 3) * QKVZ_STRIDE + c];
      float acc = static_cast<float>(xw[0]) * static_cast<float>(cw[c * 4 + 0]);
      acc += static_cast<float>(xw[1]) * static_cast<float>(cw[c * 4 + 1]);
      acc += static_cast<float>(xw[2]) * static_cast<float>(cw[c * 4 + 2]);
      acc += static_cast<float>(xw[3]) * static_cast<float>(cw[c * 4 + 3]);
      T cv = static_cast<T>(acc);
      T sg = SILU_SIG;
      T sl = static_cast<T>(static_cast<float>(cv) * static_cast<float>(sg));
      vals[i] = static_cast<float>(sl);
      ss += vals[i] * vals[i];
    }
    if (grp < 2 * HK) {  // q heads (groups 0..HK-1) and k heads: per-head rms_norm then scale
      ss = simd_sum(ss);
      float inv = metal::precise::rsqrt(ss / 128 + QK_EPS);
      T scale = grp < HK ? T(0.0078125f) : T(0.088388347648318447f);
      device T* dst = grp < HK ? (q + (tok * HK + grp) * 128) : (k + (tok * HK + grp - HK) * 128);
      for (int i = 0; i < 4; ++i) {
        T n = static_cast<T>(vals[i] * inv);
        dst[4 * lane + i] = static_cast<T>(static_cast<float>(scale) * static_cast<float>(n));
      }
    } else {
      device T* dst = v + (tok * HV + grp - 2 * HK) * 128;
      for (int i = 0; i < 4; ++i) dst[4 * lane + i] = static_cast<T>(vals[i]);
    }
    if (grp == 0) for (uint h = lane; h < HV; h += 32) {  // per value head (any count): beta = sigmoid(b), g = exp(-exp(A_log) * softplus(a + dt_bias))
      T bb = ba[tok * BA_STRIDE + h];
      beta[tok * HV + h] = BETA_EXPR;
      T s = static_cast<T>(static_cast<float>(ba[tok * BA_STRIDE + HV + h]) + static_cast<float>(dt_bias[h]));
      T zero = T(0);
      T mx_ = metal::max(s, zero), mn_ = metal::min(s, zero);
      // compute_g is compiled: LogAddExp in T (metal::exp -> JIT fast exp, mlx's bf16 log1p), Exp = precise exp
      T sp = (mn_ == -metal::numeric_limits<T>::infinity() || mx_ == metal::numeric_limits<T>::infinity()) ? mx_
           : static_cast<T>(mx_ + log1p(metal::exp(mn_ - mx_)));
      float e = metal::precise::exp(static_cast<float>(A_log[h]));
      g[tok * HV + h] = metal::precise::exp(-e * static_cast<float>(sp));
    }
"""))
    post_exp = "metal::precise::exp" if _jit_sigmoid_precise() else "metal::exp"  # precise_swiglu's compiled silu
    post_k = mx.fast.metal_kernel(name="aqd_gdn_post_%d" % int(_jit_sigmoid_precise()), input_names=["out", "qkvz", "w"], output_names=["res"], source=(r"""
    uint lane = thread_index_in_simdgroup;
    uint h = threadgroup_position_in_grid.y;
    uint row = threadgroup_position_in_grid.z;
    const device T* o = out + (row * HV + h) * 128;
    const device T* zz = qkvz + row * QKVZ_STRIDE + C + h * 128;
    float xs[4]; float ss = 0.0f;
    for (int i = 0; i < 4; ++i) { xs[i] = static_cast<float>(o[4 * lane + i]); ss += xs[i] * xs[i]; }
    ss = simd_sum(ss);
    float inv = metal::precise::rsqrt(ss / 128 + 9.9999999999999995e-07f);
    for (int i = 0; i < 4; ++i) {
      int d = 4 * lane + i;
      T xn = w[d] * static_cast<T>(xs[i] * inv);
      float zf = static_cast<float>(zz[d]);
      float yy = 1.0f / (1.0f + POST_EXP(metal::abs(zf)));
      float sg = (zf < 0) ? yy : 1.0f - yy;
      float gate = zf * sg;
      res[(row * HV + h) * 128 + d] = static_cast<T>(gate * static_cast<float>(xn));
    }
""").replace("POST_EXP", post_exp))

    def supports(la) -> bool:
        return (
            la.head_k_dim == 128 and la.head_v_dim == 128 and la.conv_kernel_size == 4
            and la.conv_dim == 2 * la.key_dim + la.value_dim and abs(la.norm.eps - 1e-6) < 1e-12
            and "_aqd_qkvz" in la and "_aqd_ba" in la and la.conv1d.weight.shape == (la.conv_dim, 4, 1)
        )

    def pre(la, qkvz, ba, conv_state):
        """-> q, k, v, g, beta for each of the S tokens, and the conv window [B, 3 + S, C]."""
        b, sl, c = qkvz.shape[0], qkvz.shape[1], la.conv_dim
        hk, hv = la.num_k_heads, la.num_v_heads
        return pre_k(inputs=[qkvz, ba, conv_state, la.conv1d.weight, la.A_log, la.dt_bias],
                     template=[("T", qkvz.dtype), ("C", c), ("HK", hk), ("HV", hv), ("S", sl),
                               ("QKVZ_STRIDE", qkvz.shape[-1]), ("BA_STRIDE", ba.shape[-1])],
                     grid=(32, c // 128, b * sl), threadgroup=(32, 1, 1),
                     output_shapes=[(b, sl, hk, 128), (b, sl, hk, 128), (b, sl, hv, 128), (b, sl, hv), (b, sl, hv), (b, 3 + sl, c)],
                     output_dtypes=[qkvz.dtype] * 3 + [mx.float32, qkvz.dtype, qkvz.dtype])

    def post(la, out, qkvz):
        b, sl, hv = qkvz.shape[0], qkvz.shape[1], la.num_v_heads
        return post_k(inputs=[out, qkvz, la.norm.weight], template=[("T", out.dtype), ("C", la.conv_dim), ("HV", hv), ("QKVZ_STRIDE", qkvz.shape[-1])],
                      grid=(32, hv, b * sl), threadgroup=(32, 1, 1), output_shapes=[(b, sl, hv, 128)], output_dtypes=[out.dtype])[0]

    return supports, pre, post


def _fuse_qwen35_layer(L, shared_slot: bool) -> int:
    """Stack one qwen3_5 / qwen3_5_moe decoder layer's projections (see _install_qwen35_fusions). Also used for
    the MTP head's layer, whose drafts otherwise run every small op unfused."""
    import mlx.core as mx

    N, SL = _q35().N, _q35().SL
    n = 0
    sa = getattr(L, "self_attn", None)
    if sa is not None and "q_proj" in sa and _setting("AQD_ATTN_QKV") not in ("0", "false", "no"):
        f = _fuse_qlinear([sa.q_proj, sa.k_proj, sa.v_proj])
        if f is not None:
            sa._aqd_qkv = f
            object.__setattr__(sa, "_aqd_qkv_split", [sa.q_proj.weight.shape[0], sa.q_proj.weight.shape[0] + sa.k_proj.weight.shape[0]])
            sa.pop("q_proj")
            sa.pop("k_proj")
            sa.pop("v_proj")
            n += 1
    la = getattr(L, "linear_attn", None)
    if la is not None and "in_proj_qkv" in la:
        f = _fuse_qlinear([la.in_proj_qkv, la.in_proj_z])
        if f is not None:
            la._aqd_qkvz = f
            la.pop("in_proj_qkv")
            la.pop("in_proj_z")
            n += 1
        f = _fuse_qlinear([la.in_proj_b, la.in_proj_a])
        if f is not None:
            la._aqd_ba = f
            n += 1
    m = getattr(L, "mlp", None)
    if isinstance(m, N.Qwen3NextSparseMoeBlock):
        f = _fuse_qlinear([m.gate, m.shared_expert_gate])
        if f is not None:
            m._aqd_gates = f
            n += 1
        sw = m.switch_mlp
        gp, up = sw.gate_proj, sw.up_proj
        if (
            isinstance(gp, SL.QuantizedSwitchLinear) and isinstance(up, SL.QuantizedSwitchLinear)
            and gp.bits == up.bits and gp.group_size == up.group_size and "bias" not in gp and "bias" not in up
        ):
            f = SL.QuantizedSwitchLinear(gp.group_size, 1, 1, bias=False, group_size=gp.group_size,
                                         bits=gp.bits, mode=getattr(gp, "mode", "affine"))
            f.weight = mx.concatenate([gp.weight, up.weight], 1)
            f.scales = mx.concatenate([gp.scales, up.scales], 1)
            if getattr(gp, "biases", None) is not None:
                f.biases = mx.concatenate([gp.biases, up.biases], 1)
            else:
                f.pop("biases", None)
            sw._aqd_gu = f
            sw.pop("gate_proj")
            sw.pop("up_proj")
            n += 1
            if shared_slot:
                _append_shared_expert(m, sw)
        m = m.shared_expert
    if isinstance(m, N.Qwen3NextMLP) and "gate_proj" in m:
        f = _fuse_qlinear([m.gate_proj, m.up_proj])
        if f is not None:
            m._aqd_gu = f
            m.pop("gate_proj")
            m.pop("up_proj")
            n += 1
    mx.eval(L.parameters())
    mx.clear_cache()
    return n


def _lm_sym(name: str):
    """A helper mlx-lm moved between layouts (models.base -> layers.attention / layers.recurrent)."""
    import importlib

    for mod in ("mlx_lm.layers.attention", "mlx_lm.layers.recurrent", "mlx_lm.models.base"):
        try:
            m = importlib.import_module(mod)
        except ImportError:
            continue
        if hasattr(m, name):
            return getattr(m, name)
    raise ImportError(f"mlx_lm has no {name}")


_Q35 = []


def _q35():
    """mlx-lm modules the qwen3.5 fast paths patch, for either layout:
    flat (<= 0.31: models/qwen3_5.py, qwen3_next.py, switch_layers.py, gated_delta.py) or packaged
    (>= 0.32.3: models/qwen3_5/{layers,model}.py, qwen3_next/layers.py, layers/moe.py, layers/recurrent.py).
    Differences that matter for bit-exactness are exposed here (q/k RMS eps, compiled beta)."""
    if _Q35:
        return _Q35[0]
    import types

    ns = types.SimpleNamespace()
    try:
        import mlx_lm.layers.moe as SL
        import mlx_lm.layers.recurrent as R
        import mlx_lm.models.qwen3_5.layers as QL
        import mlx_lm.models.qwen3_5.model as QM
        import mlx_lm.models.qwen3_next.layers as N
        from mlx_lm.layers.attention import scaled_dot_product_attention as sdpa
        from mlx_lm.layers.common import swiglu

        ns.packaged = True
        ns.QL, ns.QM, ns.N, ns.SL, ns.R, ns.swiglu, ns.sdpa = QL, QM, N, SL, R, swiglu, sdpa
        ns.text_model_cls = QM.Qwen3_5TextModel
        # normalize_qk: rms_norm eps = 1e-6 * inv_scale**2; gated_delta_update is mx.compile'd, so its
        # mx.sigmoid(beta) runs as JIT code (fast exp).
        ns.qk_eps = lambda inv_scale: 1e-6 * inv_scale**2
        ns.beta_fast_exp = not _jit_sigmoid_precise()
    except ImportError:
        import mlx_lm.models.gated_delta as R
        import mlx_lm.models.qwen3_5 as Q
        import mlx_lm.models.qwen3_next as N
        import mlx_lm.models.switch_layers as SL
        from mlx_lm.models.activations import swiglu
        sdpa = _lm_sym("scaled_dot_product_attention")

        ns.packaged = False
        ns.QL, ns.QM, ns.N, ns.SL, ns.R, ns.swiglu, ns.sdpa = Q, Q, N, SL, R, swiglu, sdpa
        ns.text_model_cls = Q.Qwen3_5TextModel
        ns.qk_eps = lambda inv_scale: 1e-6
        ns.beta_fast_exp = False
    _Q35.append(ns)
    return ns


_JIT_SIG = []


def _jit_sigmoid_precise() -> bool:
    """Whether mx.compile'd code (nn.silu, compute_g, packaged gated_delta_update) builds Sigmoid with the precise
    exp, like mlx's precompiled kernels. mlx 0.32.2: no (fast exp); 0.32.4: yes. Measured, not assumed: the fused
    kernels replicate whichever rounding the installed mlx produces."""
    if not _JIT_SIG:
        import mlx.core as mx
        import mlx.nn as nn

        # A private compiled function (never nn.silu itself: its shapeless trace would be shared with the model).
        x = mx.linspace(-12, 12, 200001).astype(mx.bfloat16)
        silu = mx.compile(lambda t: t * mx.sigmoid(t), shapeless=True)
        _JIT_SIG.append(bool(mx.array_equal(silu(x), x * mx.sigmoid(x)).item()))
    return _JIT_SIG[0]


def _is_q35(model) -> bool:
    mod = type(model).__module__
    return mod.endswith(("models.qwen3_5", "models.qwen3_5_moe")) or mod.startswith("mlx_lm.models.qwen3_5.")


def _is_gemma4(model) -> bool:
    """Gemma 4 (gemma4 / gemma4_text): embeddings scaled by sqrt(hidden), sliding and full attention layers with their
    own masks, layers that return (h, kvs, offset) so later layers can share KV, and softcapped logits."""
    return type(_transformer_trunk(model)).__module__.startswith("mlx_lm.models.gemma4_text")


def _is_qwen4_exp(model) -> bool:
    """Hyper-connection Qwen (qwen4_exp; Qwen4 MoE loads into it): hc_count residual streams instead of one."""
    return type(model).__module__.startswith("mlx_lm.models.qwen4_exp")


def _q35_parts(model):
    """(trunk returning post-norm hidden, logits fn, text args, class whose __call__ is lm_head(trunk(x)))."""
    lm = getattr(model, "language_model", None)
    if lm is not None and getattr(lm, "model", None) is not None:  # flat layout: Model.language_model = TextModel
        return lm.model, (lambda h: _lm_logits(lm, h)), lm.args, type(lm)
    trunk = model.model.language_model  # packaged layout: Model.model.language_model, Model.lm_head
    args = model.args.text
    if getattr(args, "tie_word_embeddings", False):
        return trunk, (lambda h: trunk.embed_tokens.as_linear(h)), args, type(model)
    return trunk, (lambda h: model.lm_head(h)), args, type(model)


def _q35_qk_norm(q, k, inv_scale: float):
    """GatedDeltaNet q/k normalization exactly as the installed mlx-lm does it."""
    import mlx.core as mx

    eps = _q35().qk_eps(inv_scale)
    return (inv_scale**2) * mx.fast.rms_norm(q, None, eps), inv_scale * mx.fast.rms_norm(k, None, eps)


_BETA_COMPILED = []


def _q35_beta(b):
    """sigmoid(b) as the installed gated_delta_update computes it (compiled -> fast exp in packaged mlx-lm)."""
    import mlx.core as mx

    if not _q35().beta_fast_exp:
        return mx.sigmoid(b)
    if not _BETA_COMPILED:
        _BETA_COMPILED.append(mx.compile(lambda x: mx.sigmoid(x), shapeless=True))
    return _BETA_COMPILED[0](b)


def tm_layers_for(model):
    return model.model.language_model.layers


# DSpark target features and verify bookkeeping (Inkling 2). "on": record the inputs of the layer visits in "want"
# (by visit order, one trunk call at a time); "verify": the short convolutions keep their whole input window and
# _conv_state logs (state, window) so a rejected draft can be rolled back.
_DSPARK_TAP = {"on": False, "verify": False, "visit": 0, "want": frozenset(), "rows": {}, "convlog": {}}


def _quantize_inkling_dense(model) -> str | None:
    """AQD_INKLING_Q8=1 (opt-in, lossy): affine 8-bit (group 64) attention projections and lm_head of Inkling 2, which
    ship in bf16 and are 62% of the bytes read per decode token (5.67 -> ~4.0 GB). Quality check on 32K tokens:
    mean KL 0.00306 vs a bf16 noise floor of 0.00256, top-1 agreement 95.9%, perplexity +0.14%."""
    import mlx.core as mx
    import mlx.nn as nn

    if _setting("AQD_INKLING_Q8") in ("0", "", "false", "no"):
        return None
    if not type(model).__module__.startswith("mlx_lm.models.inkling2"):
        return None
    group, bits = 64, 8
    n = 0

    def q(parent, name):
        nonlocal n
        lin = getattr(parent, name, None)
        if type(lin) is not nn.Linear or lin.weight.shape[-1] % group or lin.weight.dtype not in (mx.bfloat16, mx.float16):
            return
        ql = nn.QuantizedLinear.from_linear(lin, group_size=group, bits=bits)
        mx.eval(ql.parameters())
        setattr(parent, name, ql)
        n += 1

    for L in model.model.language_model.layers:
        a = getattr(L, "self_attn", None)
        if a is None:
            continue
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "r_proj", "sink_proj"):
            q(a, name)
    q(model, "lm_head")
    return f"8-bit attention projections + lm_head ({n} matrices, affine g{group}; AQD_INKLING_Q8)"


def _install_inkling_fast_paths(model) -> list[str]:
    """Inkling 2 (mlx_lm.models.inkling2) fast paths, each bit-identical to mlx-lm:
      - ShortConvolution as one kernel (window, depthwise conv in the weight dtype, f32 residual mix, state window)
        instead of ~6; 4 per layer visit, 48 visits per token.
      - decode steps (<= _DECODE_ROWS rows): the bf16 attention projections that read the same input stacked into
        one matmul (q, r, gate, sink; plus k, v when they share it). Exact on the matrix-vector path only.
    AQD_INKLING_FAST=0 disables."""
    import math
    import mlx.core as mx

    if not type(model).__module__.startswith("mlx_lm.models.inkling2") or os.environ.get("AQD_INKLING_FAST", "1") in ("0", "false", "no"):
        return []
    try:
        import mlx_lm.models.inkling2.layers as IL
    except ImportError:
        return []
    done = []
    if not getattr(IL.ShortConvolution, "_aqd_fused", False) and mx.metal.is_available():
        sconv_src = """
            uint c = thread_position_in_grid.x, t = thread_position_in_grid.y, b = thread_position_in_grid.z;
            const int L = lens[0];  // runtime: prefill chunk lengths vary
            if (c >= C) return;
            auto xin = [&](int r) -> T {
                return r < K - 1 ? state[(b * (K - 1) + r) * C + c] : x[(b * L + (r - (K - 1))) * C + c];
            };
            // nn.Conv1d (groups = C) in the weight dtype: f32 taps in order, rounded to W
            float acc = static_cast<float>(static_cast<W>(xin(t))) * static_cast<float>(w[c * K]);
            for (int j = 1; j < K; ++j) acc += static_cast<float>(static_cast<W>(xin(t + j))) * static_cast<float>(w[c * K + j]);
            W conv = static_cast<W>(acc);
            float o = metal::precise::divide(static_cast<float>(conv) + static_cast<float>(x[(b * L + t) * C + c]), SCALE);
            out[(b * L + t) * C + c] = static_cast<T>(o);
            if (FULLWIN) {
                // draft verify: the whole window (state rows + the chunk), as stock returns it, for rollback
                window[(b * (K - 1 + L) + K - 1 + t) * C + c] = x[(b * L + t) * C + c];
                if (t == 0)
                    for (int r = 0; r < K - 1; ++r) window[(b * (K - 1 + L) + r) * C + c] = state[(b * (K - 1) + r) * C + c];
            } else if (t == 0) {
                // The layer keeps only the last K-1 window rows as the next state (_conv_state): emit just those.
                for (int r = 0; r < K - 1; ++r) window[(b * (K - 1) + r) * C + c] = xin(L + r);
            }
        """
        kernels = {}

        def sconv_call(self, hidden_states, conv_state, conv_mask):
            K_ = self.kernel_size
            full = bool(_DSPARK_TAP["verify"])
            if (conv_mask is not None or hidden_states.ndim != 3 or self.conv1d.weight.shape[1:] != (K_, 1)
                    or (full and not _SCONV_VERIFY_ON[0])):
                return orig_sconv(self, hidden_states, conv_state, conv_mask)
            B, L, C = hidden_states.shape
            k = kernels.get(K_)
            if k is None:
                k = kernels[K_] = mx.fast.metal_kernel(
                    name=f"aqd_inkling_sconv{K_}", input_names=["x", "state", "w", "lens"], output_names=["out", "window"],
                    source=sconv_src.replace("SCALE", "%.17gf" % math.sqrt(K_ + 1)))
            if conv_state is None:
                conv_state = mx.zeros((B, K_ - 1, C), hidden_states.dtype)
            w = self.conv1d.weight
            out, window = k(
                inputs=[hidden_states, conv_state, w.reshape(C, K_), mx.array([L], mx.int32)],
                template=[("T", hidden_states.dtype), ("W", w.dtype), ("C", C), ("K", K_), ("FULLWIN", int(full))],
                grid=(C, L, B), threadgroup=(min(256, C), 1, 1),
                output_shapes=[hidden_states.shape, (B, K_ - 1 + (L if full else 0), C)], output_dtypes=[hidden_states.dtype] * 2)
            return out, window

        orig_sconv = IL.ShortConvolution.__call__
        IL.ShortConvolution.__call__ = sconv_call
        IL.ShortConvolution._aqd_fused = True
        orig_conv_state = IL._conv_state

        def conv_state(window, lengths, n):
            # A window that is already the n-row state (fused ShortConvolution) needs no gather.
            if lengths is None and window.shape[1] == n:
                return window
            return orig_conv_state(window, lengths, n)

        IL._conv_state = conv_state
        done.append("short convolution kernel")

    if not getattr(IL.DynamicShortConvolution, "_aqd_fused", False) and mx.metal.is_available():
        # DynamicShortConvolution (full-attention layers' k / v): taps = static_weight + weight_proj(dynamic input)
        # per head, depthwise over the window, residual mix / sqrt(2K+1), in one kernel instead of ~12 ops.
        # Rounding-level vs stock (own tap order; approved for Inkling decode/verify). <= 8 rows.
        dconv_src = r"""
            uint c = thread_position_in_grid.x, t = thread_position_in_grid.y, b = thread_position_in_grid.z;
            if (c >= C) return;
            const int h = c / (C / H);
            auto xin = [&](int r) -> float {
                return r < K - 1 ? float(state[(b * (K - 1) + r) * C + c]) : float(x[(b * L + (r - (K - 1))) * C + c]);
            };
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float wk = float(sw[k * C + c]) + float(dyn[(b * L + t) * (H * K) + h * K + k]);
                acc += xin(t + (K - 1) - k) * wk;
            }
            const float o = (acc + float(x[(b * L + t) * C + c])) / SCALE;
            out[(b * L + t) * C + c] = static_cast<T>(o);
            if (FULLWIN) {
                window[(b * (K - 1 + L) + K - 1 + t) * C + c] = x[(b * L + t) * C + c];
                if (t == 0) for (int r = 0; r < K - 1; ++r) window[(b * (K - 1 + L) + r) * C + c] = state[(b * (K - 1) + r) * C + c];
            } else if (t == 0) {
                for (int r = 0; r < K - 1; ++r) {
                    const int src = L + r;
                    window[(b * (K - 1) + r) * C + c] = src < K - 1 ? state[(b * (K - 1) + src) * C + c] : x[(b * L + src - (K - 1)) * C + c];
                }
            }
        """
        dconv_ks = {}
        orig_dconv = IL.DynamicShortConvolution.__call__

        def dconv_call(self, hidden_states, dynamic_input, conv_state, conv_mask):
            B, L_, C_ = hidden_states.shape
            K_, H_ = self.kernel_size, self.num_heads
            if (not _DCONV_ON[0] or conv_mask is not None or L_ > 8 or hidden_states.ndim != 3 or C_ % H_
                    or self.static_weight.shape != (K_, C_)):
                return orig_dconv(self, hidden_states, dynamic_input, conv_state, conv_mask)
            full = bool(_DSPARK_TAP["verify"])
            dyn = self.weight_proj(dynamic_input)
            if conv_state is None:
                conv_state = mx.zeros((B, K_ - 1, C_), hidden_states.dtype)
            dconv_k = dconv_ks.get(K_)
            if dconv_k is None:
                dconv_k = dconv_ks[K_] = mx.fast.metal_kernel(
                    name=f"aqd_inkling_dconv{K_}", input_names=["x", "state", "dyn", "sw"], output_names=["out", "window"],
                    source=dconv_src.replace("SCALE", repr(float(math.sqrt(2 * K_ + 1))) + "f"))
            out, window = dconv_k(
                inputs=[hidden_states, conv_state, dyn, self.static_weight],
                template=[("T", hidden_states.dtype), ("C", C_), ("K", K_), ("H", H_), ("L", L_), ("FULLWIN", int(full))],
                grid=(C_, L_, B), threadgroup=(min(256, C_), 1, 1),
                output_shapes=[hidden_states.shape, (B, K_ - 1 + (L_ if full else 0), C_)], output_dtypes=[hidden_states.dtype] * 2)
            return out, window

        IL.DynamicShortConvolution.__call__ = dconv_call
        IL.DynamicShortConvolution._aqd_fused = True
        done.append("dynamic short convolution kernel (AQD_INKLING_DCONV=0 off)")

    if not getattr(IL.Attention, "_aqd_mask_kernel", False) and mx.metal.is_available():
        mask_k = mx.fast.metal_kernel(name="aqd_inkling_decode_mask", input_names=["pb", "meta"], output_names=["mask"], source="""
            // meta = [end, rotation idx]; one query at position end - 1 against S keys (as Attention._attention, L == 1)
            // S (key count) is a runtime value: it grows every step for full-attention layers, and a template
            // parameter would recompile the kernel each token.
            int j = thread_position_in_grid.x, h = thread_position_in_grid.y;
            int end = meta[0], idx = meta[1], S = meta[2];
            if (j >= S) return;
            int k = ROT ? (((j - idx) % S) + S) % S : j;
            int kp = k + (end - S);
            int d = (end - 1) - kp;
            T bias = d < R ? pb[h * R + metal::clamp(d, 0, R - 1)] : T(0);
            bool visible = d >= 0 && kp >= 0 && (WIN == 0 || d < WIN);
            mask[h * S + j] = visible ? bias : T(-INFINITY);
        """)
        rows_mask_k = mx.fast.metal_kernel(name="aqd_inkling_rows_mask", input_names=["pb", "meta"], output_names=["mask"], source="""
            // meta = [end, S, L]; query l (of L, the last L positions) against S keys in temporal order (a multi-token
            // update concatenates). mask row (h * L + l): the query rows folded into the head axis.
            int j = thread_position_in_grid.x, h = thread_position_in_grid.y, l = thread_position_in_grid.z;
            int end = meta[0], S = meta[1], L = meta[2];
            if (j >= S) return;
            int kp = j + (end - S);
            int d = (end - L + l) - kp;
            T bias = d < R ? pb[(l * H + h) * R + metal::clamp(d, 0, R - 1)] : T(0);
            bool visible = d >= 0 && kp >= 0 && (WIN == 0 || d < WIN);
            mask[(h * L + l) * S + j] = visible ? bias : T(-INFINITY);
        """)
        orig_attention = IL.Attention._attention

        def rows_attention(self, query, key, value, position_bias, sinks, cache):
            B, H, L_, D_ = query.shape
            S = key.shape[2]
            R = position_bias.shape[-1]
            meta = mx.array([int(cache.offset), S, L_], mx.int32)
            mask = rows_mask_k(inputs=[position_bias, meta],
                               template=[("T", mx.bfloat16), ("R", R), ("H", H), ("WIN", int(self.sliding_window or 0))],
                               grid=(S, H, L_), threadgroup=(min(256, S), 1, 1), output_shapes=[(H * L_, S)],
                               output_dtypes=[mx.bfloat16])[0]
            out = mx.fast.scaled_dot_product_attention(
                query.reshape(1, H * L_, 1, D_), key, value, scale=self.scaling, mask=mask[None, :, None, :],
                sinks=sinks[0].transpose(1, 0).reshape(H * L_).astype(query.dtype))
            return out.reshape(1, H, L_, D_).transpose(0, 2, 1, 3)

        # Split-K decode / verify attention (1..8 rows): kernel A = one threadgroup per (kv head, 128-key chunk):
        # queries of the group's QPG heads x L rows in threadgroup memory, one key per thread (full dot products, no
        # per-key simd reduction), relative bias + causal / window visibility inline, chunk softmax, values with one
        # thread per head dim; kernel B combines the chunks with the sink logit. Sizes (S, chunks, end) are runtime
        # values (no recompiles). Rounding-level vs mask + sdpa (approved for Inkling decode/verify).
        attn_a = mx.fast.metal_kernel(name="aqd_inkling_attn_splitk_a", input_names=["q", "k", "v", "pb", "meta", "scl"],
                                      output_names=["pm", "pl", "po"], ensure_row_contiguous=False, source=r"""
            constexpr int QR = QPG * L;
            constexpr int C = 64;                       // keys per chunk; 128 threads: 2 per key, 1 per head dim
            const uint split = threadgroup_position_in_grid.x, g = threadgroup_position_in_grid.y;
            const uint NS = threadgroups_per_grid.x;
            const uint tid = thread_position_in_threadgroup.x;
            const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
            const int end = meta[0], S = meta[1], idx = meta[2];
            threadgroup float qs[QR][128];
            threadgroup float sc[QR][C];
            threadgroup float tm[QR], tl[QR];
            for (int e = tid; e < QR * 128; e += 128) {
                const int qr = e / 128, dd = e % 128, l = qr / QPG, h = g * QPG + qr % QPG;
                qs[qr][dd] = float(q[h * q_strides[1] + l * q_strides[2] + dd * q_strides[3]]) * scl[0];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int t = tid >> 1, hf = tid & 1;
            const int j = int(split) * C + t;
            float acc[QR];
            for (int qr = 0; qr < QR; qr++) acc[qr] = 0.0f;
            int kp = 0;
            if (j < S) {
                const int kk = ROT ? (((j - idx) % S) + S) % S : j;
                kp = kk + (end - S);
                const device bfloat4* kr = (const device bfloat4*)(k + g * k_strides[1] + j * k_strides[2]) + hf * 16;
                for (int d4 = 0; d4 < 16; d4++) {
                    const float4 kv = float4(kr[d4]);
                    const int o4 = hf * 64 + 4 * d4;
                    for (int qr = 0; qr < QR; qr++)
                        acc[qr] += kv.x * qs[qr][o4] + kv.y * qs[qr][o4 + 1] + kv.z * qs[qr][o4 + 2] + kv.w * qs[qr][o4 + 3];
                }
            }
            for (int qr = 0; qr < QR; qr++) acc[qr] += simd_shuffle_xor(acc[qr], 1);
            if (hf == 0) {
                for (int qr = 0; qr < QR; qr++) {
                    const int l = qr / QPG, h = g * QPG + qr % QPG;
                    const int d = (end - L + l) - kp;
                    const bool vis = j < S && d >= 0 && kp >= 0 && (WIN == 0 || d < WIN);
                    float sv = -INFINITY;
                    if (vis) {
                        sv = acc[qr];
                        if (d < R) sv += float(pb[l * pb_strides[1] + h * pb_strides[2] + d * pb_strides[3]]);
                    }
                    sc[qr][t] = sv;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int qr = sg; qr < QR; qr += 4) {           // chunk softmax: one simdgroup per query row
                const float a0 = sc[qr][lane], a1 = sc[qr][lane + 32];
                const float m = simd_max(metal::max(a0, a1));
                const float p0 = m == -INFINITY ? 0.0f : metal::exp(a0 - m);
                const float p1 = m == -INFINITY ? 0.0f : metal::exp(a1 - m);
                sc[qr][lane] = p0; sc[qr][lane + 32] = p1;
                const float ls = simd_sum(p0 + p1);
                if (lane == 0) { tm[qr] = m; tl[qr] = ls; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float o[QR];
            for (int qr = 0; qr < QR; qr++) o[qr] = 0.0f;
            const int jn = metal::min(C, S - int(split) * C);
            const device bfloat* vr = v + g * v_strides[1] + (int(split) * C) * v_strides[2] + tid * v_strides[3];
            for (int tt = 0; tt < jn; tt++) {
                const float vv = float(vr[tt * v_strides[2]]);
                for (int qr = 0; qr < QR; qr++) o[qr] += sc[qr][tt] * vv;
            }
            for (int qr = 0; qr < QR; qr++) {
                const int l = qr / QPG, h = g * QPG + qr % QPG;
                const uint qg = (l * H + h) * NS + split;
                po[qg * 128 + tid] = o[qr];
                if (tid == 0) { pm[qg] = tm[qr]; pl[qg] = tl[qr]; }
            }
        """)
        attn_b = mx.fast.metal_kernel(name="aqd_inkling_attn_splitk_b", input_names=["pm", "pl", "po", "sinks", "meta"],
                                      output_names=["out"], ensure_row_contiguous=False, source=r"""
            const uint d = thread_position_in_grid.x, qg = thread_position_in_grid.y;
            const int NS = meta[3];
            const int l = qg / H, h = qg % H;
            const float snk = float(sinks[l * sinks_strides[1] + h * sinks_strides[2]]);
            float M = snk;
            for (int s = 0; s < NS; s++) M = metal::max(M, pm[qg * NS + s]);
            float den = metal::exp(snk - M), acc = 0.0f;
            for (int s = 0; s < NS; s++) {
                const float m = pm[qg * NS + s];
                const float w = m == -INFINITY ? 0.0f : metal::exp(m - M);
                den += pl[qg * NS + s] * w;
                acc += po[(qg * NS + s) * 128 + d] * w;
            }
            out[qg * 128 + d] = static_cast<bfloat>(acc / den);
        """)

        def splitk_attention(self, query, key, value, position_bias, sinks, cache, end_a, idx, rot):
            B, H, L_, D_ = query.shape
            HKV, S = key.shape[1], key.shape[2]
            R = position_bias.shape[-1]
            NS = (S + 63) // 64
            meta = mx.concatenate([end_a.reshape(1).astype(mx.int32), mx.array([S, idx, NS], mx.int32)])
            pm, pl, po = attn_a(inputs=[query, key, value, position_bias, meta, mx.array([float(self.scaling)], mx.float32)],
                                template=[("QPG", H // HKV), ("L", L_), ("H", H), ("R", R), ("WIN", int(self.sliding_window or 0)), ("ROT", int(rot))],
                                grid=(128 * NS, HKV, 1), threadgroup=(128, 1, 1),
                                output_shapes=[(H * L_ * NS,), (H * L_ * NS,), (H * L_ * NS * 128,)],
                                output_dtypes=[mx.float32] * 3)
            return attn_b(inputs=[pm, pl, po, sinks, meta], template=[("H", H)], grid=(128, H * L_, 1), threadgroup=(128, 1, 1),
                          output_shapes=[(1, L_, H, D_)], output_dtypes=[mx.bfloat16])[0]

        def attention(self, query, key, value, position_bias, sinks, cache):
            B, _, L_, _ = query.shape
            S = key.shape[2]
            # 2..8 rows (draft verify): split-K; one row stays on mask + sdpa_vector (0.65 ms faster per step there)
            if (_SPLITK_ON[0] and B == 1 and 2 <= L_ <= 8 and query.shape[-1] == 128 and query.dtype == mx.bfloat16
                    and key.dtype == mx.bfloat16 and position_bias.dtype == mx.bfloat16 and position_bias.ndim == 4
                    and sinks.ndim == 3 and query.shape[1] % key.shape[1] == 0 and cache is not None):
                end = cache.offset
                if isinstance(end, int) or (isinstance(end, mx.array) and end.size == 1):
                    end_a = mx.array([int(end)], mx.int32) if isinstance(end, int) else end.reshape(1).astype(mx.int32)
                    rows_mode = L_ > 1
                    rot = (not rows_mode) and isinstance(cache, (IL.RotatingKVCache, IL.BatchRotatingKVCache)) and not getattr(cache, "_aqd_lin", False)
                    idx = int(getattr(cache, "_idx", 0) or 0) if rot else 0
                    if rows_mode and not (_DSPARK_TAP["verify"] and isinstance(end, int)):
                        pass
                    else:
                        return splitk_attention(self, query, key, value, position_bias, sinks, cache, end_a, idx, rot)
            if (_DSPARK_TAP["verify"] and 1 < L_ <= 8 and B == 1 and query.dtype == mx.bfloat16
                    and position_bias.dtype == mx.bfloat16 and cache is not None and isinstance(cache.offset, int)):
                return rows_attention(self, query, key, value, position_bias, sinks, cache)
            if L_ != 1 or B != 1 or query.dtype != mx.bfloat16 or position_bias.dtype != mx.bfloat16:
                return orig_attention(self, query, key, value, position_bias, sinks, cache)
            end = cache.offset if cache is not None else 1
            if isinstance(end, mx.array):
                if end.size != 1:
                    return orig_attention(self, query, key, value, position_bias, sinks, cache)
                end_a = end.reshape(1).astype(mx.int32)
            else:
                end_a = mx.array([int(end)], mx.int32)
            rot = isinstance(cache, (IL.RotatingKVCache, IL.BatchRotatingKVCache)) and not getattr(cache, "_aqd_lin", False)
            idx = int(getattr(cache, "_idx", 0) or 0) if rot else 0
            R = position_bias.shape[-1]
            H = position_bias.shape[2]
            mask = mask_k(inputs=[position_bias, mx.concatenate([end_a, mx.array([idx, S], mx.int32)])],
                          template=[("T", mx.bfloat16), ("R", R), ("WIN", int(self.sliding_window or 0)), ("ROT", int(rot))],
                          grid=(S, H, 1), threadgroup=(min(256, S), 1, 1), output_shapes=[(H, S)], output_dtypes=[mx.bfloat16])[0]
            attn_output = mx.fast.scaled_dot_product_attention(
                query, key, value, scale=self.scaling, mask=mask[None, :, None, :], sinks=sinks[0, 0].astype(query.dtype))
            return attn_output.transpose(0, 2, 1, 3)

        IL.Attention._attention = attention
        IL.Attention._aqd_mask_kernel = True
        done.append("decode attention mask kernel")
    if not getattr(IL.SparseMoeBlock, "_aqd_combine", False) and mx.metal.is_available():
        comb_k = mx.fast.metal_kernel(name="aqd_inkling_moe_combine", input_names=["y", "w"], output_names=["out"], source="""
            // (y.astype(f32) * w[..., None]).sum(-2).astype(T): explicit product then add (no FMA contraction)
            uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
            if (d >= D) return;
            float acc = 0.0f;
            for (int e = 0; e < K; ++e) {
                float p = static_cast<float>(y[(row * K + e) * D + d]) * w[row * K + e];
                acc = acc + p;
            }
            out[row * D + d] = static_cast<T>(acc);
        """)
        orig_moe = IL.SparseMoeBlock.__call__

        def moe_call(self, hidden_states):
            if self.sharding_group is not None:
                return orig_moe(self, hidden_states)
            selected_experts, routing_weights = self.gate(hidden_states)
            ys = self.experts(hidden_states, selected_experts)
            if routing_weights.dtype != mx.float32:
                return (ys.astype(mx.float32) * routing_weights[..., None]).sum(axis=-2).astype(hidden_states.dtype)
            Kx, D = ys.shape[-2], ys.shape[-1]
            rows = ys.size // (Kx * D)
            return comb_k(inputs=[ys, routing_weights], template=[("T", hidden_states.dtype), ("D", D), ("K", Kx)],
                          grid=(D, rows, 1), threadgroup=(min(256, D), 1, 1),
                          output_shapes=[ys.shape[:-2] + (D,)], output_dtypes=[hidden_states.dtype])[0]

        IL.SparseMoeBlock.__call__ = moe_call
        IL.SparseMoeBlock._aqd_combine = True
        done.append("MoE combine kernel")

    # Per model, not per class: the class is patched once per process, but every model loaded needs its own copies,
    # or a later load (a model switch, or a test's second engine) silently falls back to the stock gate.
    if mx.metal.is_available():
        for L in tm_layers_for(model):
            for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
                mg = getattr(L, name, None)
                if mg is None or getattr(mg.forget_gate_proj, "bias", None) is not None:
                    continue
                # The f32 states promote the bf16 weights on every call; keep the promoted copies instead (exact).
                mg._aqd_wf = mg.forget_gate_proj.weight.astype(mx.float32)
                mg._aqd_wm = mg.message_gate_proj.weight.astype(mx.float32)
                mg._aqd_wfm = mx.concatenate([mg._aqd_wf, mg._aqd_wm], 0)
                mx.eval(mg._aqd_wf, mg._aqd_wm, mg._aqd_wfm)
    # Stacked gate weights for the batched message gates (mix_messages below), likewise per model.
    n_mgb = 0
    for L in tm_layers_for(model):
        gq, gk, gv, gm = (getattr(L, nm, None) for nm in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"))
        sets = []
        if gq is not None and gk is not None and gv is not None:
            sets.append(("_aqd_mgb3", (gq, gk, gv)))
        if gm is not None:
            sets.append(("_aqd_mgb1", (gm,)))
        for attr, gs in sets:
            if any(type(g.down_proj) is not IL.nn.Linear or g.down_proj.weight.dtype != mx.bfloat16
                   or type(g.forget_gate_proj) is not IL.nn.Linear or type(g.message_gate_proj) is not IL.nn.Linear
                   or "bias" in g.down_proj or "bias" in g.forget_gate_proj or "bias" in g.message_gate_proj for g in gs):
                continue
            wd = mx.concatenate([g.down_proj.weight for g in gs], 0) if len(gs) > 1 else gs[0].down_proj.weight
            wf = mx.stack([g.forget_gate_proj.weight for g in gs])
            wm = mx.stack([g.message_gate_proj.weight for g in gs])
            mx.eval(wd, wf, wm)
            R_ = gs[0].down_proj.weight.shape[0]
            for i, g in enumerate(gs):  # the modules keep views of the stacked weights (no second copy)
                g.down_proj.weight = wd[i * R_:(i + 1) * R_]
                g.forget_gate_proj.weight = wf[i]
                g.message_gate_proj.weight = wm[i]
            object.__setattr__(L, attr, (wd, wf, wm, R_))
            n_mgb += 1
    if not getattr(IL.MessageGate, "_aqd_fused", False) and mx.metal.is_available():
        comb_src = """
            // (1 - tanh(f)) * h + tanh(g) * m in f32, each step rounded as mlx's eager ops do (Tanh = precise::tanh)
            uint d = thread_position_in_grid.x, row = thread_position_in_grid.y;
            if (d >= D) return;
            float f = metal::precise::tanh(F_AT);
            float g = metal::precise::tanh(G_AT);
            float a = 1.0f - f;
            float b = a * static_cast<float>(h[row * D + d]);
            float c = g * static_cast<float>(m[row * D + d]);
            out[row * D + d] = b + c;
        """
        comb_stacked = mx.fast.metal_kernel(name="aqd_inkling_mg_comb2", input_names=["fm", "h", "m"], output_names=["out"],
                                            source=comb_src.replace("F_AT", "fm[row * 2 * D + d]").replace("G_AT", "fm[row * 2 * D + D + d]"))
        comb_split = mx.fast.metal_kernel(name="aqd_inkling_mg_comb", input_names=["fin", "gin", "h", "m"], output_names=["out"],
                                          source=comb_src.replace("F_AT", "fin[row * D + d]").replace("G_AT", "gin[row * D + d]"))
        orig_mg = IL.MessageGate.__call__
        # concat(rms(h), rms(m)).astype(bf16) in one kernel: rms_single_row semantics per half (D/4 threads x 4
        # reads, float sum of squares, two simd_sum stages, precise rsqrt, eps 1e-6 as unweighted_rms_norm), the f32
        # product rounded once to bf16 as the cast does. m is read through its strides (a slice of [.., 4, D]).
        rms2_k = mx.fast.metal_kernel(name="aqd_inkling_mg_rms2", input_names=["h", "m", "tdim"], output_names=["out"],
                                      ensure_row_contiguous=False, source=r"""
    uint row = threadgroup_position_in_grid.y; uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sums[32]; threadgroup float inv_s[2];
    int T_ = tdim[0];
    size_t mb = size_t(row / T_) * m_strides[0] + size_t(row % T_) * m_strides[1];
    float hv[4]; float mv[4]; float ah = 0; float am = 0;
    for (int j = 0; j < 4; ++j) {
        uint i = lid * 4 + j;
        hv[j] = h[size_t(row) * D + i]; ah += hv[j] * hv[j];
        mv[j] = m[mb + i * m_strides[2]]; am += mv[j] * mv[j];
    }
    for (int pass = 0; pass < 2; ++pass) {
        float acc = simd_sum(pass == 0 ? ah : am);
        if (sg == 0) sums[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sums[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) { acc = simd_sum(sums[lane]); if (lane == 0) inv_s[pass] = metal::precise::rsqrt(acc / D + 1e-6f); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float ih = inv_s[0], im = inv_s[1];
    for (int j = 0; j < 4; ++j) {
        uint i = lid * 4 + j;
        out[size_t(row) * 2 * D + i] = static_cast<T>(hv[j] * ih);
        out[size_t(row) * 2 * D + D + i] = static_cast<T>(mv[j] * im);
    }
""")

        def rms2_cat(h, m, dtype):
            D = h.shape[-1]
            if (h.dtype != mx.float32 or m.dtype != mx.float32 or h.ndim != 3 or m.shape != h.shape or D % 4
                    or D // 4 > 1024 or dtype != mx.bfloat16):
                return None
            rows = h.size // D
            return rms2_k(inputs=[mx.contiguous(h), m, mx.array([h.shape[1]], mx.int32)], template=[("D", D), ("T", dtype)],
                          grid=(D // 4, rows, 1), threadgroup=(D // 4, 1, 1),
                          output_shapes=[h.shape[:-1] + (2 * D,)], output_dtypes=[dtype])[0]

        mg_fused_k = mx.fast.metal_kernel(name="aqd_inkling_mg_fused", input_names=["st", "wf", "wm", "h", "m"], output_names=["out"],
                                          ensure_row_contiguous=False, source="""
            // f = st . wf[d], g = st . wm[d] (rank R, f32, fixed order), out = (1 - tanh f) * h + tanh g * m; rows <= 8.
            // st: down_proj output (bf16, as stock before its f32 cast); wf / wm: the gate weights (f32 in this checkpoint).
            // h, m read through their strides (m is a slice of messages [.., 4, D]). Rounding-level vs stock's TF32
            // matmul past one row; one-row and multi-row results agree.
            uint d = thread_position_in_grid.x;
            if (d >= D) return;
            float wfv[R], wmv[R];
            for (int i = 0; i < R; i++) { wfv[i] = float(wf[d * R + i]); wmv[i] = float(wm[d * R + i]); }
            const int L = h_shape[1];
            for (int r = 0; r < ROWS; r++) {
                const int b = r / L, l = r % L;
                float f = 0.0f, g = 0.0f;
                for (int i = 0; i < R; i++) { const float sv = float(st[r * R + i]); f += sv * wfv[i]; g += sv * wmv[i]; }
                const float hv = h[b * h_strides[0] + l * h_strides[1] + d * h_strides[2]];
                const float mv = m[b * m_strides[0] + l * m_strides[1] + d * m_strides[2]];
                const float tf = metal::precise::tanh(f), tg = metal::precise::tanh(g);
                out[r * D + d] = (1.0f - tf) * hv + tg * mv;
            }
        """)

        def mg_call(self, hidden_states, message):
            if "_aqd_wfm" not in self or message.dtype != mx.float32:
                return orig_mg(self, hidden_states, message)
            wdt = self.down_proj.weight.dtype
            states = rms2_cat(hidden_states, message, wdt) if isinstance(self.down_proj, IL.nn.Linear) else None
            if states is None:
                states = mx.concatenate([IL.unweighted_rms_norm(hidden_states), IL.unweighted_rms_norm(message)], axis=-1).astype(wdt)
            rows_ = hidden_states.size // hidden_states.shape[-1]
            if (_MG_FUSED_ON[0] and rows_ <= 8 and hidden_states.ndim == 3 and message.ndim == 3 and wdt == mx.bfloat16
                    and isinstance(self.forget_gate_proj, IL.nn.Linear) and self.forget_gate_proj.weight.dtype in (mx.bfloat16, mx.float32)
                    and self.message_gate_proj.weight.dtype == self.forget_gate_proj.weight.dtype):
                st = self.down_proj(states)
                D_, R_ = hidden_states.shape[-1], st.shape[-1]
                out_shape = mx.broadcast_shapes(hidden_states.shape, message.shape)
                return mg_fused_k(inputs=[st.reshape(rows_, R_), self.forget_gate_proj.weight, self.message_gate_proj.weight, hidden_states, message],
                                  template=[("D", D_), ("R", R_), ("ROWS", rows_)], grid=(D_, 1, 1), threadgroup=(min(256, D_), 1, 1),
                                  output_shapes=[out_shape], output_dtypes=[mx.float32])[0]
            states = self.down_proj(states).astype(mx.float32)
            D = hidden_states.shape[-1]
            rows = hidden_states.size // D
            out_shape = mx.broadcast_shapes(hidden_states.shape, message.shape)
            if rows <= _DECODE_ROWS:  # stacked matrix-vector: bit-identical there
                return comb_stacked(inputs=[_f32_rows(states, self._aqd_wfm.T), hidden_states, message], template=[("D", D)],
                                    grid=(D, rows, 1), threadgroup=(min(256, D), 1, 1), output_shapes=[out_shape], output_dtypes=[mx.float32])[0]
            return comb_split(inputs=[_f32_rows(states, self._aqd_wf.T), _f32_rows(states, self._aqd_wm.T), hidden_states, message], template=[("D", D)],
                              grid=(D, rows, 1), threadgroup=(min(256, D), 1, 1), output_shapes=[out_shape], output_dtypes=[mx.float32])[0]

        IL.MessageGate.__call__ = mg_call
        IL.MessageGate._aqd_fused = True

        # Batched message gates (verify / decode, <= 8 rows): the q/k/v gates of a visit (G = 3) or the mlp gate
        # (G = 1) in three kernels for all gates (rms pair, down projection, gated combine), inputs read through their
        # strides (no copies). Rounding-level vs stock (own reduction order; approved for Inkling decode/verify).
        mgb_rms = mx.fast.metal_kernel(name="aqd_inkling_mgb_rms", input_names=["h0", "h1", "h2", "m"], output_names=["out"],
                                       ensure_row_contiguous=False, source=r"""
    uint row = threadgroup_position_in_grid.y, g = threadgroup_position_in_grid.z, lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    threadgroup float sums[32]; threadgroup float inv_s[2];
    const int L = m_shape[1];
    const size_t b = row / L, l = row % L;
    const device float* hp = g == 0 ? h0 : (g == 1 ? h1 : h2);
    const size_t hb = g == 0 ? b * h0_strides[0] + l * h0_strides[1] : (g == 1 ? b * h1_strides[0] + l * h1_strides[1] : b * h2_strides[0] + l * h2_strides[1]);
    const size_t hs = g == 0 ? h0_strides[2] : (g == 1 ? h1_strides[2] : h2_strides[2]);
    const size_t mb = b * m_strides[0] + l * m_strides[1] + (MI + g) * m_strides[2];
    float hv[4], mv[4]; float ah = 0, am = 0;
    for (int j = 0; j < 4; ++j) {
        uint i = lid * 4 + j;
        hv[j] = hp[hb + i * hs]; ah += hv[j] * hv[j];
        mv[j] = m[mb + i * m_strides[3]]; am += mv[j] * mv[j];
    }
    for (int pass = 0; pass < 2; ++pass) {
        float acc = simd_sum(pass == 0 ? ah : am);
        if (sg == 0) sums[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sums[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) { acc = simd_sum(sums[lane]); if (lane == 0) inv_s[pass] = metal::precise::rsqrt(acc / D + 1e-6f); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const size_t o = (size_t(g) * ROWS + row) * 2 * D;
    for (int j = 0; j < 4; ++j) {
        uint i = lid * 4 + j;
        out[o + i] = static_cast<bfloat>(hv[j] * inv_s[0]);
        out[o + D + i] = static_cast<bfloat>(mv[j] * inv_s[1]);
    }
""")
        mgb_down = mx.fast.metal_kernel(name="aqd_inkling_mgb_down", input_names=["st", "wd"], output_names=["out"], source=r"""
    const uint go = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    if (go >= G * R) return;
    const uint g = go / R, o = go % R;
    float acc[ROWS];
    for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
    const device bfloat* w = wd + size_t(go) * K;
    for (int k = lane * 4; k < K; k += 128) {
        const float4 wv = float4(*(const device bfloat4*)(w + k));
        for (int r = 0; r < ROWS; r++) {
            const float4 xv = float4(*(const device bfloat4*)(st + (size_t(g) * ROWS + r) * K + k));
            acc[r] += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    }
    for (int r = 0; r < ROWS; r++) {
        const float v = simd_sum(acc[r]);
        if (lane == 0) out[(size_t(g) * ROWS + r) * R + o] = static_cast<bfloat>(v);
    }
""")
        mgb_comb = mx.fast.metal_kernel(name="aqd_inkling_mgb_comb", input_names=["st", "wf", "wm", "h0", "h1", "h2", "m"], output_names=["out"],
                                        ensure_row_contiguous=False, source=r"""
    const uint d = thread_position_in_grid.x, g = thread_position_in_grid.y;
    if (d >= D) return;
    float wfv[R], wmv[R];
    for (int i = 0; i < R; i++) { wfv[i] = float(wf[(size_t(g) * D + d) * R + i]); wmv[i] = float(wm[(size_t(g) * D + d) * R + i]); }
    const int L = m_shape[1];
    const device float* hp = g == 0 ? h0 : (g == 1 ? h1 : h2);
    for (int r = 0; r < ROWS; r++) {
        const size_t b = r / L, l = r % L;
        const size_t hi = g == 0 ? b * h0_strides[0] + l * h0_strides[1] + d * h0_strides[2]
                        : (g == 1 ? b * h1_strides[0] + l * h1_strides[1] + d * h1_strides[2] : b * h2_strides[0] + l * h2_strides[1] + d * h2_strides[2]);
        float f = 0.0f, gg = 0.0f;
        for (int i = 0; i < R; i++) { const float sv = float(st[(size_t(g) * ROWS + r) * R + i]); f += sv * wfv[i]; gg += sv * wmv[i]; }
        const float hv = hp[hi];
        const float mv = m[b * m_strides[0] + l * m_strides[1] + (MI + g) * m_strides[2] + d * m_strides[3]];
        out[(size_t(g) * ROWS + r) * D + d] = (1.0f - metal::precise::tanh(f)) * hv + metal::precise::tanh(gg) * mv;
    }
""")

        def mg_batch(layer, attr, hs, messages, mi):
            """Gated messages for gates mi.. (G = len(hs)) of `layer`: (G, B, L, D) f32, or None (not applicable)."""
            pack = getattr(layer, attr, None)
            if pack is None or not _MGB_ON[0] or messages.ndim != 4 or messages.dtype != mx.float32:
                return None
            B, L_, D_ = hs[0].shape
            rows = B * L_
            if rows > 8 or any(h.dtype != mx.float32 or h.shape != (B, L_, D_) for h in hs) or D_ % 4 or D_ // 4 > 1024:
                return None
            wd, wf, wm, R_ = pack
            G = len(hs)
            h3 = list(hs) + [hs[0]] * (3 - G)
            st = mgb_rms(inputs=h3 + [messages], template=[("D", D_), ("ROWS", rows), ("MI", mi)],
                         grid=(D_ // 4, rows, G), threadgroup=(D_ // 4, 1, 1), output_shapes=[(G, rows, 2 * D_)], output_dtypes=[mx.bfloat16])[0]
            sd = mgb_down(inputs=[st, wd], template=[("G", G), ("R", R_), ("K", 2 * D_), ("ROWS", rows)],
                          grid=(32 * ((G * R_ + 3) // 4), 4, 1), threadgroup=(32, 4, 1), output_shapes=[(G, rows, R_)], output_dtypes=[mx.bfloat16])[0]
            return mgb_comb(inputs=[sd, wf, wm] + h3 + [messages], template=[("D", D_), ("R", R_), ("ROWS", rows), ("MI", mi)],
                            grid=(D_, G, 1), threadgroup=(min(256, D_), 1, 1), output_shapes=[(G, B, L_, D_)], output_dtypes=[mx.float32])[0]

        _MGB_FN[0] = mg_batch
        orig_mix = IL.DecoderLayer._mix_messages

        def mix_messages(self, states, messages):
            out = mg_batch(self, "_aqd_mgb3", tuple(states), messages, 0)
            if out is None:
                return orig_mix(self, states, messages)
            return out[0], out[1], out[2]

        IL.DecoderLayer._mix_messages = mix_messages
        if n_mgb:
            done.append(f"batched message gates ({n_mgb} gate sets, AQD_INKLING_MGB=0 off)")

    if not getattr(IL.TopKRouter, "_aqd_rows", False):
        orig_router = IL.TopKRouter.__call__

        router_k = mx.fast.metal_kernel(name="aqd_inkling_router_rows", input_names=["x", "w"], output_names=["out"], source="""
            // f32 router logits for 1..8 rows: one simdgroup per expert, lanes stride K, simd_sum; the same order for
            // every row count (verify rows agree with decode steps). Rounding-level vs mlx (TF32 GEMM past one row).
            const uint o = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            if (o >= E) return;
            float acc[ROWS];
            for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
            const device float* wr = w + o * K;
            for (int k = lane * 4; k < K; k += 128) {
                const float4 wv = *(const device float4*)(wr + k);
                for (int r = 0; r < ROWS; r++) {
                    float4 xv;
                    if (XF) xv = *(const device float4*)((const device float*)x + r * K + k);
                    else xv = float4(*(const device bfloat4*)((const device bfloat*)x + r * K + k));
                    acc[r] += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
                }
            }
            for (int r = 0; r < ROWS; r++) {
                const float v = simd_sum(acc[r]);
                if (lane == 0) out[r * E + o] = v;
            }
        """)

        def router_call(self, hidden_states):
            rows = hidden_states.size // hidden_states.shape[-1]
            Kd = hidden_states.shape[-1]
            if (rows <= 8 and _ROUTER_ROWS_ON[0] and Kd % 128 == 0 and self.weight.dtype == mx.float32
                    and hidden_states.dtype in (mx.bfloat16, mx.float32)):
                E_ = self.weight.shape[0]
                xt4 = "bfloat4" if hidden_states.dtype == mx.bfloat16 else "float4"
                logits = router_k(inputs=[hidden_states.reshape(rows, Kd), self.weight],
                                  template=[("K", Kd), ("E", E_), ("ROWS", rows), ("XT4", xt4)] if False else
                                  [("K", Kd), ("E", E_), ("ROWS", rows), ("XF", int(hidden_states.dtype == mx.float32))],
                                  grid=(32 * ((E_ + 3) // 4), 4, 1), threadgroup=(32, 4, 1),
                                  output_shapes=[(rows, E_)], output_dtypes=[mx.float32])[0].reshape(*hidden_states.shape[:-1], E_)
            elif rows == 1 or rows > _F32_ROWS_MAX or not _F32_ROWS_ON[0]:
                return orig_router(self, hidden_states)
            else:
                logits = _f32_rows(hidden_states.astype(mx.float32), self.weight.T)
            if IL._use_kernels():
                return IL.expert_routing(logits, self.e_score_correction_bias, top_k=self.top_k, multiplier=1.0,
                                         score_eps=IL._ROUTER_SCORE_EPS, route_scale=self.routed_scaling_factor)
            scores = mx.sigmoid(logits)
            biased = scores + self.e_score_correction_bias
            k = self.top_k
            indices = mx.argpartition(-biased, kth=k - 1, axis=-1)[..., :k]
            weights = mx.take_along_axis(scores, indices, axis=-1)
            weights = weights / (weights.sum(axis=-1, keepdims=True) + IL._ROUTER_SCORE_EPS)
            return indices, weights * self.routed_scaling_factor

        IL.TopKRouter.__call__ = router_call
        IL.TopKRouter._aqd_rows = True
        done.append("one-row f32 router / gate products for 2..8 rows")

    if (not getattr(IL.Experts, "_aqd_fast", False) and mx.metal.is_available()
            and _setting("AQD_INKLING_FAST_MOE") not in ("0", "false", "no")):
        orig_experts = IL.Experts.__call__

        def experts_call(self, x, indices):
            k = indices.shape[-1]
            P = indices.size
            rows = P // k
            if rows > 8 or x.dtype != mx.bfloat16 or x.shape[-1] % 256 or not _moe_fast_fits(self):
                return orig_experts(self, x, indices)
            D = x.shape[-1]
            return _moe_fast_rows(self, x.reshape(rows, D), indices.reshape(rows, k)).reshape(*indices.shape, D)

        IL.Experts.__call__ = experts_call
        IL.Experts._aqd_fast = True
        done.append(f"fast MoE experts for 1..8 rows, {_MOE_SGS} simdgroups per threadgroup (AQD_INKLING_FAST_MOE=0: mlx gather)")
        done.append("message gate kernels")

    try:
        import mlx_lm.models.inkling2.kernels as KI
    except ImportError:
        KI = None
    if KI is not None and not getattr(IL, "_aqd_rel_gqa", False) and hasattr(KI, "_RELATIVE_ATTENTION_SOURCE"):
        rel_src = KI._RELATIVE_ATTENTION_SOURCE
        edits = [
            ("const int head = threadgroup_position_in_grid.y;\n    const int kv_head = head / (HQ / HKV);",
             "const int kv_head = threadgroup_position_in_grid.y;\n    const int head = kv_head * (HQ / HKV) + int(sg) / 4;\n    const uint sg4 = sg % 4;"),
            ("const int row = q0 + int(sg) * 8 + fm;", "const int row = q0 + int(sg4) * 8 + fm;"),
            ("if (q0 + int(sg) * 8 >= L) {", "if (q0 + int(sg4) * 8 >= L) {"),
        ]
        if all(rel_src.count(a) == 1 for a, _ in edits):
            for a, b in edits:
                rel_src = rel_src.replace(a, b)
            gqa_k = mx.fast.metal_kernel(name="aqd_relative_attention_gqa", input_names=["q", "k", "v", "rel", "sinks", "key_start", "sizes", "scale"],
                                         output_names=["out"], source=rel_src, ensure_row_contiguous=False)
            orig_rel = IL.relative_attention

            def relative_attention(q, k, v, rel, sinks, *, scale, window, key_start):
                # The G query heads sharing a KV head run in one threadgroup and load each K/V tile once; every
                # row's math (16-key tiles, online softmax, MMA order) is upstream's, so outputs are bit-identical.
                B, Hq, L_, D = q.shape
                Hkv, S = k.shape[1], k.shape[2]
                G = Hq // Hkv if Hkv else 0
                TG = KI._TG * G
                if not G or Hq % Hkv or TG > 1024:
                    return orig_rel(q, k, v, rel, sinks, scale=scale, window=window, key_start=key_start)
                return gqa_k(
                    inputs=[q, k, v, mx.contiguous(rel), mx.contiguous(sinks.astype(mx.float32)), mx.contiguous(key_start.astype(mx.int32)),
                            mx.array([L_, S], dtype=mx.int32), KI.scalar(scale)],
                    template=[("T", q.dtype), ("D", D), ("HQ", Hq), ("HKV", Hkv), ("R", rel.shape[-1]), ("WINDOW", window),
                              ("BQ", KI._BQ), ("TG", TG)],
                    grid=((L_ + KI._BQ - 1) // KI._BQ * TG, Hkv, B), threadgroup=(TG, 1, 1),
                    output_shapes=[(B, L_, Hq, D)], output_dtypes=[q.dtype])[0]

            IL.relative_attention = relative_attention
            IL._aqd_rel_gqa = True
            done.append("GQA-shared relative attention (prefill)")

    if (not getattr(IL, "_aqd_rel_sdpa", False) and mx.metal.is_available() and hasattr(IL, "relative_attention")
            and _setting("AQD_INKLING_SDPA_ATTN") not in ("0", "false", "no")):
        # Prefill attention on MLX's fused SDPA (the M5 matrix units: ~25-28 TFLOPS here vs ~6 for the 16-key-tile
        # relative-attention kernel). The relative bias, causal/window visibility and the per-row sink become a bf16
        # additive mask (bias and sink are bf16 values, so the mask holds them exactly); the sink is one extra key
        # with zero K/V. Sliding layers run in 256-row query blocks, each with only its key band; global layers in
        # row blocks sized to keep each mask near 128 MB. Same math as the kernel; probabilities round to bf16 (the
        # kernel uses fp16), so results differ at rounding level (KL vs stock at the bf16 noise floor).
        sdpa_mask_k = mx.fast.metal_kernel(name="aqd_inkling_rel_mask", input_names=["rel", "sinks", "meta", "key_start"],
                                           output_names=["mask"], source="""
            // meta = [L, S, row0, key0, NR, NK, sink_col]: rows row0 .. row0+NR-1 of the chunk (diag = S - L + row)
            // against NK keys from key0, plus the sink column (0: keys follow it; NK: keys precede it).
            int j = thread_position_in_grid.x, i = thread_position_in_grid.y, h = thread_position_in_grid.z;
            int L = meta[0], S = meta[1], row0 = meta[2], key0 = meta[3], NR = meta[4], NK = meta[5], SC = meta[6];
            if (j > NK || i >= NR) return;
            int row = row0 + i;
            size_t o = (size_t(h) * NR + i) * (NK + 1) + j;
            if (j == SC) { mask[o] = static_cast<bfloat16_t>(sinks[size_t(row) * HQ + h]); return; }
            int key = key0 + (SC == 0 ? j - 1 : j);
            int d = (S - L + row) - key;
            bool vis = d >= 0 && key < S && key >= key_start[0] && (WIN == 0 || d < WIN);
            float b = d < R ? float(rel[(size_t(row) * HQ + h) * R + metal::clamp(d, 0, R - 1)]) : 0.0f;
            mask[o] = vis ? static_cast<bfloat16_t>(b) : static_cast<bfloat16_t>(-INFINITY);
        """)
        prev_rel = IL.relative_attention

        def relative_attention_sdpa(q, k, v, rel, sinks, *, scale, window, key_start):
            B, Hq, L_, D = q.shape
            Hkv, S = k.shape[1], k.shape[2]
            if (B != 1 or L_ < 16 or q.dtype != mx.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype
                    or rel.dtype != mx.bfloat16 or Hq % Hkv):
                return prev_rel(q, k, v, rel, sinks, scale=scale, window=window, key_start=key_start)
            R = rel.shape[-1]
            window = int(window or 0)
            rel_c = mx.contiguous(rel)
            sinks_c = mx.contiguous(sinks.astype(mx.bfloat16))
            ks = mx.contiguous(key_start.astype(mx.int32).reshape(-1)[:1])
            zero = mx.zeros((1, Hkv, 1, D), k.dtype)
            if not window:
                # global: the zero sink key goes in front once, so every row block is a view kk[:, :, :key_hi + 1]
                kz = mx.concatenate([zero, k], axis=2)
                vz = mx.concatenate([zero, v], axis=2)
            if window:
                blk = 256
            else:
                blk = 1024
                while blk > 128 and Hq * blk * (S + 1) * 2 > (128 << 20):
                    blk //= 2
            outs = []
            for r0 in range(0, L_, blk):
                nr = min(blk, L_ - r0)
                key_hi = S - L_ + r0 + nr
                key_lo = max(0, S - L_ + r0 - window + 1) if window else 0
                nk = key_hi - key_lo
                sink_col = nk if window else 0
                mask = sdpa_mask_k(inputs=[rel_c, sinks_c, mx.array([L_, S, r0, key_lo, nr, nk, sink_col], mx.int32), ks],
                                   template=[("HQ", Hq), ("R", R), ("WIN", window)], grid=(nk + 1, nr, Hq),
                                   threadgroup=(256, 1, 1), output_shapes=[(1, Hq, nr, nk + 1)], output_dtypes=[mx.bfloat16])[0]
                if window:  # sliding: a small band copy per block, sink key last
                    kk = mx.concatenate([k[:, :, key_lo:key_hi], zero], axis=2)
                    vv = mx.concatenate([v[:, :, key_lo:key_hi], zero], axis=2)
                else:
                    kk, vv = kz[:, :, : key_hi + 1], vz[:, :, : key_hi + 1]
                outs.append(mx.fast.scaled_dot_product_attention(q[:, :, r0:r0 + nr], kk, vv, scale=scale, mask=mask))
            out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=2)
            return out.transpose(0, 2, 1, 3)

        IL.relative_attention = relative_attention_sdpa
        IL._aqd_rel_sdpa = True
        done.append("prefill attention on fused SDPA (AQD_INKLING_SDPA_ATTN=0: exact kernel)")

    if not getattr(IL.DecoderLayer, "_aqd_norms", False) and mx.metal.is_available() and model.model.language_model.args.hidden_size % 4 == 0 \
            and model.model.language_model.args.hidden_size // 4 <= 1024:
        eps = repr(float(model.model.language_model.args.rms_norm_eps)) + "f"
        mk = lambda name, src, ins, outs: mx.fast.metal_kernel(name=name, input_names=ins, output_names=outs, source=src.replace("EPS", eps))
        # rms_single_row semantics (D/4 threads x 4 reads, float sum of squares, two simd_sum stages, precise rsqrt)
        k_rms = mk("aqd_inkling_rms_f32", r"""
    uint row = threadgroup_position_in_grid.y; uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sums[32]; threadgroup float inv_s[1];
    float hv[4]; float acc = 0;
for (int j = 0; j < 4; ++j) { uint i = lid * 4 + j; hv[j] = float(x[row * D + i]); acc += hv[j] * hv[j]; }
    acc = simd_sum(acc);
    if (sg == 0) sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) { acc = simd_sum(sums[lane]); if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / D + EPS); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s[0];
for (int j = 0; j < 4; ++j) { uint i = lid * 4 + j; out[row * D + i] = hv[j] * inv; }""", ["x"], ["out"])          # rms(f32(x)) -> f32
        k_add_rms = mk("aqd_inkling_add_rms", r"""
    uint row = threadgroup_position_in_grid.y; uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sums[32]; threadgroup float inv_s[1];
    float hv[4]; float acc = 0;
for (int j = 0; j < 4; ++j) { uint i = lid * 4 + j; hv[j] = float(a[row * D + i]) + float(b[row * D + i]); res[row * D + i] = hv[j]; acc += hv[j] * hv[j]; }
    acc = simd_sum(acc);
    if (sg == 0) sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) { acc = simd_sum(sums[lane]); if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / D + EPS); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s[0];
for (int j = 0; j < 4; ++j) { uint i = lid * 4 + j; out[row * D + i] = hv[j] * inv; }""", ["a", "b"], ["res", "out"])  # r = f32(a)+f32(b); rms(r)
        k_wrms = mk("aqd_inkling_wrms_cast", r"""
    uint row = threadgroup_position_in_grid.y; uint lid = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup; uint sg = simdgroup_index_in_threadgroup;
    threadgroup float sums[32]; threadgroup float inv_s[1];
    float hv[4]; float acc = 0;
for (int j = 0; j < 4; ++j) { uint i = lid * 4 + j; hv[j] = x[row * D + i]; acc += hv[j] * hv[j]; }
    acc = simd_sum(acc);
    if (sg == 0) sums[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) sums[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) { acc = simd_sum(sums[lane]); if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / D + EPS); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = inv_s[0];
for (int j = 0; j < 4; ++j) { uint i = lid * 4 + j; float y = float(w[i]) * (hv[j] * inv); out[row * D + i] = static_cast<T>(y); }""", ["x", "w"], ["out"])   # T(w * rms(x))
        k_add_cast = mk("aqd_inkling_add_cast", r"""uint i = thread_position_in_grid.x; if (i >= N) return; float s = r[i] + float(h[i]); out[i] = static_cast<T>(s);""", ["r", "h"], ["out"])  # T(r + f32(h))

        def rms_f32(x):
            D = x.shape[-1]; rows = x.size // D
            return k_rms(inputs=[x], template=[("D", D)], grid=(D // 4, rows, 1), threadgroup=(D // 4, 1, 1),
                         output_shapes=[x.shape], output_dtypes=[mx.float32])[0]

        def add_rms(a, b):
            D = a.shape[-1]; rows = a.size // D
            return k_add_rms(inputs=[a, b], template=[("D", D)], grid=(D // 4, rows, 1), threadgroup=(D // 4, 1, 1),
                             output_shapes=[a.shape, a.shape], output_dtypes=[mx.float32, mx.float32])

        def wrms_cast(norm, x, dtype):
            if x.dtype != mx.float32 or norm.weight.dtype != mx.bfloat16 or abs(norm.eps - float(eps[:-1])) > 0 or dtype != mx.bfloat16:
                return norm(x).astype(dtype)
            D = x.shape[-1]; rows = x.size // D
            return k_wrms(inputs=[x, norm.weight], template=[("D", D), ("T", dtype)], grid=(D // 4, rows, 1), threadgroup=(D // 4, 1, 1),
                          output_shapes=[x.shape], output_dtypes=[dtype])[0]

        orig_layer = IL.DecoderLayer.__call__

        def layer_call(self, hidden_states, block_states, *, cache=None, conv_mask=None, messages=None):
            dtype = hidden_states.dtype
            if dtype != mx.bfloat16 or hidden_states.shape[-1] % 4:
                return orig_layer(self, hidden_states, block_states, cache=cache, conv_mask=conv_mask, messages=messages)
            # mlx-lm's DecoderLayer.__call__ with the norm / residual / cast chains fused (bit-identical)
            conv = cache[1] if cache is not None else None
            conv_states = list(conv.cache) if conv is not None else [None] * 4
            block_residual = hidden_states
            normed_residual = rms_f32(block_residual)
            attention_inputs = None
            if self.attention_input is not None:
                attention_inputs = self.attention_input(block_states, normed_residual)
            hidden_states = self._self_attention(hidden_states, attention_inputs, cache, conv_states, conv_mask, messages)
            hidden_states, conv_states[2] = self.post_attention_convolution(hidden_states, conv_states[2], conv_mask)
            if self.is_block_boundary:
                residual = hidden_states.astype(mx.float32)
                normed_states = rms_f32(hidden_states) if hidden_states.dtype == mx.bfloat16 else IL.unweighted_rms_norm(residual)
                block = normed_residual[None]
                block_states = block if block_states is None else mx.concatenate([block_states, block])
            elif hidden_states.dtype == mx.bfloat16:
                residual, normed_states = add_rms(block_residual, hidden_states)
            else:
                residual = block_residual.astype(mx.float32) + hidden_states.astype(mx.float32)
                normed_states = IL.unweighted_rms_norm(residual)
            hidden_states = self.mlp_input(block_states, normed_states)[..., 0, :]
            if messages is not None:
                mgb = _MGB_FN[0]
                out = mgb(self, "_aqd_mgb1", (hidden_states,), messages, 3) if mgb is not None else None
                hidden_states = out[0] if out is not None else self.mlp_message_gate(hidden_states, messages[..., 3, :])
            hidden_states = self.mlp(wrms_cast(self.post_attention_layernorm, hidden_states, dtype))
            hidden_states, conv_states[3] = self.post_mlp_convolution(hidden_states, conv_states[3], conv_mask)
            if conv is not None:
                n_ = self.post_mlp_convolution.kernel_size - 1
                for i, window in enumerate(conv_states):
                    conv[i] = IL._conv_state(window, conv.lengths, n_)
                conv.advance(block_residual.shape[1])
            if hidden_states.dtype == mx.bfloat16:
                n = residual.size
                out = k_add_cast(inputs=[residual, hidden_states], template=[("N", n), ("T", dtype)], grid=(n, 1, 1),
                                 threadgroup=(256, 1, 1), output_shapes=[residual.shape], output_dtypes=[dtype])[0]
                return out, block_states
            hidden_states = residual + hidden_states.astype(mx.float32)
            return hidden_states.astype(dtype), block_states

        orig_sl_self, orig_full_self = IL.SlidingDecoderLayer._self_attention, IL.FullDecoderLayer._self_attention

        def sliding_self(self, hidden_states, attention_inputs, cache, conv_states, conv_mask, messages):
            dtype = hidden_states.dtype
            if attention_inputs is not None:
                hidden_states = attention_inputs[..., 0, :]
            if messages is None:
                states = (wrms_cast(self.input_layernorm, hidden_states, dtype),) * 3
            else:
                mgb = _MGB_FN[0]
                out = mgb(self, "_aqd_mgb3", (hidden_states,) * 3, messages, 0) if mgb is not None else None
                if out is not None:
                    G_, B_, L_, D_ = out.shape
                    o = wrms_cast(self.input_layernorm, out.reshape(G_ * B_, L_, D_), dtype).reshape(G_, B_, L_, D_)
                    states = [o[0], o[1], o[2]]
                else:
                    states = self._mix_messages((hidden_states,) * 3, messages)
                    states = [wrms_cast(self.input_layernorm, x, dtype) for x in states]
            return self.self_attn(*states, cache=cache, conv_states=conv_states, conv_mask=conv_mask)

        def full_self(self, hidden_states, attention_inputs, cache, conv_states, conv_mask, messages):
            dtype = hidden_states.dtype
            if attention_inputs is None:
                query_states = key_states = value_states = hidden_states
            else:
                query_states, key_states, value_states = (attention_inputs[..., i, :] for i in range(3))
            if messages is not None:
                query_states, key_states, value_states = self._mix_messages((query_states, key_states, value_states), messages)
            return self.self_attn(wrms_cast(self.q_input_layernorm, query_states, dtype), wrms_cast(self.k_input_layernorm, key_states, dtype),
                                  wrms_cast(self.v_input_layernorm, value_states, dtype), cache=cache, conv_states=conv_states, conv_mask=conv_mask)

        IL.DecoderLayer.__call__ = layer_call
        IL.SlidingDecoderLayer._self_attention, IL.FullDecoderLayer._self_attention = sliding_self, full_self
        IL.DecoderLayer._aqd_norms = True
        done.append("fused layer norms / residuals")

    # decode-step projection stacking
    import mlx.nn as nn

    tm = model.model.language_model
    n = 0
    for L in tm.layers:
        a = L.self_attn
        mods4 = [a.q_proj, a.r_proj, a.gate_proj, a.sink_proj]
        mods6 = [a.k_proj, a.v_proj] + mods4
        if any(getattr(m, "bias", None) is not None for m in mods6):
            continue
        quant = None
        if all(isinstance(m, nn.QuantizedLinear) for m in mods6):
            # AQD_INKLING_Q8: stack the packed weights, scales and biases the same way (qmv reduces each output
            # row on its own, so the stacked product equals the separate ones)
            kinds = {(m.group_size, m.bits, getattr(m, "mode", "affine")) for m in mods6}
            if len(kinds) != 1 or next(iter(kinds))[2] != "affine" or any(getattr(m, "biases", None) is None for m in mods6):
                continue
            quant = next(iter(kinds))
        elif any(type(m) is not nn.Linear or m.weight.dtype != mx.bfloat16 for m in mods6):
            continue
        sizes4 = [m.weight.shape[0] for m in mods4]
        kv_rows = a.k_proj.weight.shape[0] + a.v_proj.weight.shape[0]
        # One stacked [k; v; q; r; gate; sink] matrix; the original projections become row views of it (same data,
        # no second copy), and the 4-way stack is its tail rows.
        names = ("weight", "scales", "biases") if quant else ("weight",)
        stacks = {nm: mx.concatenate([getattr(m, nm) for m in mods6], 0) for nm in names}
        mx.eval(*stacks.values())
        off = 0
        for m in mods6:
            rows = m.weight.shape[0]
            for nm in names:
                setattr(m, nm, stacks[nm][off:off + rows])
            off += rows
        a._aqd_w6 = stacks["weight"]
        a._aqd_w4 = stacks["weight"][kv_rows:]
        if quant:
            a._aqd_s6, a._aqd_b6 = stacks["scales"], stacks["biases"]
            a._aqd_s4, a._aqd_b4 = stacks["scales"][kv_rows:], stacks["biases"][kv_rows:]
            object.__setattr__(a, "_aqd_quant", quant[:2])
        object.__setattr__(a, "_aqd_split4", list(itertools.accumulate(sizes4))[:-1])
        object.__setattr__(a, "_aqd_split6", list(itertools.accumulate([a.k_proj.weight.shape[0], a.v_proj.weight.shape[0]] + sizes4))[:-1])
        n += 1
    if n and not getattr(IL.Attention, "_aqd_stacked", False):
        orig_attend = IL.Attention._attend

        norm_kernels = {}
        gate_k = mx.fast.metal_kernel(name="aqd_inkling_attn_gate", input_names=["attn", "gate"], output_names=["out"], source=r"""
    uint i = thread_position_in_grid.x;
    if (i >= N) return;
    float a = float(attn[i]); float x = float(gate[i]);
    float yy = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
    float s = x < 0 ? yy : 1.0f - yy;
    out[i] = T(a * s);
""")

        def head_norms(self, q, k, v, rel):
            """q / k / rel L2 clips and v unit RMS in one kernel (bit-exact: square-then-add, 4 per lane for D=128,
            sequential for the 16-wide rel heads; rms_single_row semantics for v)."""
            B, L_, HQ, D = q.shape
            HK, DR = k.shape[2], rel.shape[3]
            if (D != 128 or v.shape[3] != 128 or DR > 32 or q.dtype != mx.bfloat16 or k.dtype != q.dtype
                    or v.dtype != q.dtype or rel.dtype != q.dtype):
                return None
            key = (self.q_l2_clip.threshold, self.rel_l2_clip.threshold, self.eps)
            kern = norm_kernels.get(key)
            if kern is None:
                lit = lambda x: repr(float(x)) + "f"
                src = (r"""
    // one simdgroup per (row, slot); slots: [0,HQ) q, [HQ,HQ+HK) k, [HQ+HK,HQ+2HK) v, [HQ+2HK, 2HQ+2HK) rel
    uint g = threadgroup_position_in_grid.x * (threads_per_threadgroup.x / 32) + simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    const uint SLOTS = 2 * HQ + 2 * HK;
    uint row = g / SLOTS, slot = g % SLOTS;
    if (row >= ROWS) return;
    if (slot < HQ + HK) {                       // L2 clip, D = 128: lane holds 4 contiguous, square then add
        bool isq = slot < HQ; uint h = isq ? slot : slot - HQ;
        const device T* x = isq ? q + (row * HQ + h) * D : k + (row * HK + h) * D;
        device T* o = isq ? qo + (row * HQ + h) * D : ko + (row * HK + h) * D;
        float v[4]; float s = 0.0f;
        for (int i = 0; i < 4; ++i) { v[i] = float(x[lane * 4 + i]) * (isq ? float(qscale[h * D + lane * 4 + i]) : 1.0f); float p = v[i] * v[i]; s = s + p; }
        s = simd_sum(s);
        float f = metal::min(QK_TH / (metal::precise::sqrt(s) + 1e-6f), 1.0f);
        for (int i = 0; i < 4; ++i) o[lane * 4 + i] = T(v[i] * f);
    } else if (slot < HQ + 2 * HK) {            // unit RMS of v in f32 (rms_single_row, 32 threads x 4)
        uint h = slot - HQ - HK;
        const device T* x = v + (row * HK + h) * D; device T* o = vo + (row * HK + h) * D;
        float xv[4]; float acc = 0.0f;
        for (int i = 0; i < 4; ++i) { xv[i] = float(x[lane * 4 + i]); acc += xv[i] * xv[i]; }
        acc = simd_sum(acc);
        float inv = metal::precise::rsqrt(acc / D + EPS);
        for (int i = 0; i < 4; ++i) o[lane * 4 + i] = T(xv[i] * inv);
    } else {                                    // L2 clip, DR = 16, scaled: sequential sum
        uint h = slot - HQ - 2 * HK;
        const device T* x = rel + (row * HQ + h) * DR; device T* o = relo + (row * HQ + h) * DR;
        float s = 0.0f;
        for (int i = 0; i < DR; ++i) { float vv = float(x[i]) * float(relscale[h * DR + i]); float p = vv * vv; s = s + p; }
        float f = metal::min(REL_TH / (metal::precise::sqrt(s) + 1e-6f), 1.0f);
        if (lane < DR) o[lane] = T(float(x[lane]) * float(relscale[h * DR + lane]) * f);
    }
""").replace("QK_TH", lit(key[0])).replace("REL_TH", lit(key[1])).replace("EPS", lit(key[2]))
                kern = norm_kernels[key] = mx.fast.metal_kernel(name=f"aqd_inkling_head_norms_{len(norm_kernels)}",
                    input_names=["q", "k", "v", "rel", "qscale", "relscale"], output_names=["qo", "ko", "vo", "relo"], source=src)
            rows = B * L_
            return kern(inputs=[q, k, v, rel, self.q_l2_clip.scale, self.rel_l2_clip.scale],
                        template=[("T", q.dtype), ("HQ", HQ), ("HK", HK), ("D", D), ("DR", DR), ("ROWS", rows)],
                        grid=(rows * (2 * HQ + 2 * HK) * 32, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[q.shape, k.shape, v.shape, rel.shape], output_dtypes=[q.dtype] * 4)

        def attend(self, hidden_states, query_states, key_states, value_states, relative_states, cache, tau=None, _gs=None):
            # mlx-lm's _attend, with gate / sinks optionally precomputed (stacked decode projection) and the per-head
            # normalizations and output gate as fused kernels.
            B, L_, _ = hidden_states.shape
            gate, sinks = _gs if _gs is not None else (self.gate_proj(hidden_states), self.sink_proj(hidden_states))
            query_states = query_states.reshape(B, L_, self.num_heads, -1)
            key_states = key_states.reshape(B, L_, self.num_key_value_heads, -1)
            value_states = value_states.reshape(B, L_, self.num_key_value_heads, -1)
            relative_states = relative_states.reshape(B, L_, self.num_heads, -1)
            fused = head_norms(self, query_states, key_states, value_states, relative_states)
            if fused is not None:
                query_states, key_states, value_states, relative_states = fused
            else:
                query_states = self.q_l2_clip(query_states)
                key_states = self.k_l2_clip(key_states)
                value_states = IL.unweighted_rms_norm(value_states.astype(mx.float32), self.eps).astype(value_states.dtype)
                relative_states = self.rel_l2_clip(relative_states)
            if tau is not None:
                query_states = (query_states.astype(mx.float32) * tau).astype(query_states.dtype)
                relative_states = (relative_states.astype(mx.float32) * tau).astype(relative_states.dtype)
            position_bias = self.rel_logits_proj(relative_states)
            query_states = query_states.transpose(0, 2, 1, 3)
            key_states = key_states.transpose(0, 2, 1, 3)
            value_states = value_states.transpose(0, 2, 1, 3)
            if cache is not None:
                key_states, value_states = cache.update_and_fetch(key_states, value_states)
            attn_output = self._attention(query_states, key_states, value_states, position_bias, sinks, cache)
            attn_output = attn_output.reshape(B, L_, -1)
            if attn_output.dtype == gate.dtype == mx.bfloat16:
                n = attn_output.size
                mixed = gate_k(inputs=[attn_output, gate], template=[("T", gate.dtype), ("N", n)], grid=(n, 1, 1),
                               threadgroup=(256, 1, 1), output_shapes=[attn_output.shape], output_dtypes=[gate.dtype])[0]
                return self.o_proj(mixed)
            attn_output = attn_output.astype(mx.float32) * mx.sigmoid(gate.astype(mx.float32))
            return self.o_proj(attn_output.astype(gate.dtype))

        orig_sliding, orig_full = IL.SlidingAttention.__call__, IL.FullAttention.__call__

        def stacked_mm(self, x, rows):
            w = self._aqd_w6 if rows == 6 else self._aqd_w4
            q8 = getattr(self, "_aqd_quant", None)
            if q8 is None:
                return x @ w.T
            sc, bi = (self._aqd_s6, self._aqd_b6) if rows == 6 else (self._aqd_s4, self._aqd_b4)
            return mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=q8[0], bits=q8[1])

        def sliding_call(self, hidden_states, key_hidden_states, value_hidden_states, *, cache, conv_states, conv_mask):
            if "_aqd_w4" not in self or hidden_states.shape[1] > _STACK_ROWS[0]:
                return orig_sliding(self, hidden_states, key_hidden_states, value_hidden_states, cache=cache,
                                    conv_states=conv_states, conv_mask=conv_mask)
            kv_cache = cache[0] if cache is not None else None
            if key_hidden_states is hidden_states and value_hidden_states is hidden_states:
                k, v, q, r, g, s = mx.split(stacked_mm(self, hidden_states, 6), self._aqd_split6, axis=-1)
            else:
                q, r, g, s = mx.split(stacked_mm(self, hidden_states, 4), self._aqd_split4, axis=-1)
                k, v = self.k_proj(key_hidden_states), self.v_proj(value_hidden_states)
            key_states, conv_states[0] = self.k_sconv(k, conv_states[0], conv_mask)
            value_states, conv_states[1] = self.v_sconv(v, conv_states[1], conv_mask)
            return attend(self, hidden_states, q, key_states, value_states, r, kv_cache, None, _gs=(g, s))

        def full_call(self, hidden_states, key_hidden_states, value_hidden_states, *, cache, conv_states, conv_mask):
            if "_aqd_w4" not in self or hidden_states.shape[1] > _STACK_ROWS[0]:
                return orig_full(self, hidden_states, key_hidden_states, value_hidden_states, cache=cache,
                                 conv_states=conv_states, conv_mask=conv_mask)
            kv_cache = cache[0] if cache is not None else None
            q, r, g, s = mx.split(stacked_mm(self, hidden_states, 4), self._aqd_split4, axis=-1)
            key_states, conv_states[0] = self.k_sconv(self.k_proj(key_hidden_states), key_hidden_states, conv_states[0], conv_mask)
            value_states, conv_states[1] = self.v_sconv(self.v_proj(value_hidden_states), value_hidden_states, conv_states[1], conv_mask)
            offset = kv_cache.offset if kv_cache is not None else 0
            position_ids = IL._positions(offset, hidden_states.shape[1]).astype(mx.float32)
            tau = 1.0 + self.log_scaling_alpha * mx.log(mx.maximum((position_ids + 1) / self.log_scaling_n_floor, 1.0))
            return attend(self, hidden_states, q, key_states, value_states, r, kv_cache, tau[..., None, None], _gs=(g, s))

        IL.Attention._attend = attend
        IL.SlidingAttention.__call__, IL.FullAttention.__call__ = sliding_call, full_call
        IL.Attention._aqd_stacked = True
        done.append(f"stacked decode projections ({n} layers)")
    return done


def _install_qwen35_fusions(model) -> int:
    """qwen3_5 / qwen3_5_moe: stack quantized projections that read the same input into one matmul.
    Bit-identical logits (checked teacher-forced over prefill + decode); ~4% faster decode.
      - GatedDeltaNet in_proj_qkv + in_proj_z (always), in_proj_b + in_proj_a (decode steps only)
      - MoE router gate + shared_expert_gate (decode steps only; 8-bit)
      - shared expert gate_proj + up_proj, routed experts gate_proj + up_proj (gather_qmm)
    Fused-always weights replace the originals (no extra memory); decode-only pairs are tiny and
    keep their originals for the prefill path, where the stacked matmul rounds differently."""
    import mlx.core as mx

    if not _is_q35(model):
        return 0
    ns = _q35()
    Q, N, SL, swiglu = ns.QL, ns.N, ns.SL, ns.swiglu
    layers = getattr(_q35_parts(model)[0], "layers", None)
    if layers is None:
        return 0
    n = 0
    shared_slot = _setting("AQD_MOE_GLUE") not in ("0", "false", "no")
    for L in layers:
        n += _fuse_qwen35_layer(L, shared_slot)
    if not n or getattr(Q, "_aqd_fused", False):
        return n

    gdn_orig = Q.GatedDeltaNet.__call__
    GD = ns.R

    if _setting("AQD_GDN_DECODE") not in ("0", "false", "no"):
        _GDN_DECODE[0] = _gdn_decode_kernels()

    def gdn_call(self, inputs, mask=None, cache=None):
        if "_aqd_qkvz" not in self or self.sharding_group is not None:
            return gdn_orig(self, inputs, mask, cache)
        B, S, _ = inputs.shape
        dk = _GDN_DECODE[0]
        if (
            dk is not None and S == 1 and mask is None and cache is not None and cache[0] is not None
            and cache[1] is not None and cache.lengths is None and inputs.dtype == mx.bfloat16 and dk[0](self)
        ):
            qkvz, ba = self._aqd_qkvz(inputs), self._aqd_ba(inputs)
            q, k, v, g, beta, window = dk[1](self, qkvz, ba, cache[0])
            cache[0] = window[:, 1:]
            out, cache[1] = GD.gated_delta_kernel(q, k, v, g, beta, cache[1], None)
            cache.advance(1)
            return self.out_proj(dk[2](self, out, qkvz).reshape(B, 1, -1))
        qkv, z, b, a = _gdn_project(self, inputs)
        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
        else:
            conv_state = mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        state = cache[1] if cache else None
        q, k = _q35_qk_norm(q, k, k.shape[-1] ** -0.5)
        out, state = GD.gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias, state, mask, use_kernel=not self.training)
        if cache is not None:
            cache[1] = state
            cache.advance(S)
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, -1))

    import mlx.nn as nn

    def mlp_call(self, x):
        if "_aqd_gu" not in self:
            return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
        g, u = mx.split(self._aqd_gu(x), 2, axis=-1)
        return self.down_proj(swiglu(g, u))

    sw_orig = SL.SwitchGLU.__call__

    def switch_call(self, x, indices):
        if "_aqd_gu" not in self:
            return sw_orig(self, x, indices)
        if (_MULTI_ROWS[0] and indices.size >= _GATHER_MIN_PAIRS and x.dtype == mx.bfloat16
                and _gather_rows_fits(self._aqd_gu, x.shape[-1]) and _gather_rows_fits(self.down_proj, self.down_proj["weight"].shape[-1] * 8)):
            return _switch_rows(self, x, indices)
        x = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64 and not _NO_SORT[0]
        idx, inv_order = indices, None
        if do_sort:
            x, idx, inv_order = SL._gather_sort(x, indices)
        g, u = mx.split(self._aqd_gu(x, idx, sorted_indices=do_sort), 2, axis=-1)
        x = self.down_proj(self.activation(u, g), idx, sorted_indices=do_sort)
        if do_sort:
            x = SL._scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)

    moe_orig = N.Qwen3NextSparseMoeBlock.__call__
    _MOE_GLUE[0] = _moe_glue_kernels() if _setting("AQD_MOE_GLUE") not in ("0", "false", "no") else None

    def moe_call(self, x):
        if "_aqd_gates" not in self or self.sharding_group is not None or x.shape[1] > _DECODE_ROWS:
            return moe_orig(self, x)
        logits = self._aqd_gates(x)
        k = self.top_k
        glue = _MOE_GLUE[0]
        if (
            glue is not None and self.norm_topk_prob and x.dtype == mx.bfloat16 and self.num_experts == 256 and k <= 8
            and getattr(self, "_aqd_shared_slot", False) and x.size == x.shape[-1]
        ):
            # one kernel: softmax (mlx's exact reduction order) + top-k in argpartition order + scores;
            # routed + shared experts in the same two gather matmuls; one combine kernel
            inds9, scores = glue[4](logits, k)
            return glue[5](self.switch_mlp(x, inds9), scores, logits)
        if glue is not None and self.norm_topk_prob and x.dtype == mx.bfloat16 and self.num_experts == 256 and k <= 8:
            # several rows (MTP verify, batched decode): the dense shared expert keeps its own matmul
            inds, scores = glue[4](logits, k, slot=False)
            return glue[6](self.switch_mlp(x, inds), scores, self.shared_expert(x), logits)
        gl, sg = mx.split(logits, [self.num_experts], axis=-1)
        gates = mx.softmax(gl, axis=-1, precise=True)
        if (
            glue is not None and self.norm_topk_prob and x.dtype == mx.bfloat16
            and getattr(self, "_aqd_shared_slot", False) and self.num_experts % 32 == 0
            and x.size == x.shape[-1]  # one row: the dense shared expert is a qmv there, as in the gather
        ):
            # softmax -> top-k + scores (one kernel) -> routed + shared experts in the same two
            # gather matmuls -> combine (one kernel)
            inds9, scores = glue[2](gates, k)
            return glue[3](self.switch_mlp(x, inds9), scores, sg)
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        if glue is not None and self.norm_topk_prob and x.dtype == mx.bfloat16:
            scores = glue[0](gates, inds)
            return glue[1](self.switch_mlp(x, inds), scores, self.shared_expert(x), sg)
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        y = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        return y + mx.sigmoid(sg) * self.shared_expert(x)

    attn_orig = N.Qwen3NextAttention.__call__
    sdpa = ns.sdpa

    def attn_call(self, x, mask=None, cache=None):
        if "_aqd_qkv" not in self:
            return attn_orig(self, x, mask, cache)
        B, L, D = x.shape
        q_proj_output, keys, values = mx.split(self._aqd_qkv(x), self._aqd_qkv_split, axis=-1)
        queries, gate = mx.split(q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, L, -1)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
        output = sdpa(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return self.o_proj(output * mx.sigmoid(gate))

    N.Qwen3NextAttention.__call__ = attn_call
    Q.GatedDeltaNet.__call__ = gdn_call
    N.Qwen3NextMLP.__call__ = mlp_call
    SL.SwitchGLU.__call__ = switch_call
    N.Qwen3NextSparseMoeBlock.__call__ = moe_call
    Q._aqd_fused = True
    return n


_ADD_NORM = [None]


# Models whose forward builds its attention mask with return_array=True; a split stage builds the same one.
_MASK_ARRAY_MODULES = ("mlx_lm.models.glm4_moe_lite",)


def _add_norm_width_ok(d: int) -> bool:
    """aqd_add_rms_norm runs one threadgroup of d // 4 threads per row, and Metal caps a threadgroup at 1024 threads
    (Qwen3.8-27B's 5120 needs 1280): wider models take the unfused path."""
    return d % 128 == 0 and d // 4 <= 1024


def _install_add_norm_decode(model) -> bool:
    """Decode steps (<= _DECODE_ROWS tokens per row) of qwen3_5 / qwen3_5_moe: each residual add and the RMSNorm
    after it run as one kernel (h = x + r; n = rms_norm(h)), mirroring mlx's rms_single_row exactly (512 threads x 4
    reads for D=2048, float sum of squares, two simd_sum stages, precise rsqrt, w * T(x * inv)). Bit-identical;
    40 layers x 4 kernels -> 2. AQD_ADD_NORM=0 disables."""
    import mlx.core as mx
    create_attention_mask, create_ssm_mask = _lm_sym("create_attention_mask"), _lm_sym("create_ssm_mask")

    if _setting("AQD_ADD_NORM") in ("0", "false", "no") or not mx.metal.is_available():
        return False
    if not _is_q35(model):
        return False
    Q, TM = _q35().QL, _q35().text_model_cls
    if getattr(TM, "_aqd_add_norm", False):
        return False
    kernel = mx.fast.metal_kernel(name="aqd_add_rms_norm", input_names=["x", "r", "w", "eps"], output_names=["hout", "out"], source="""
        uint row = threadgroup_position_in_grid.y;
        uint lid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;
        threadgroup float sums[32];
        threadgroup float inv_s[1];
        float hv[4];
        float acc = 0;
        for (int j = 0; j < 4; ++j) {
          uint i = lid * 4 + j;
          T h = static_cast<T>(static_cast<float>(x[row * D + i]) + static_cast<float>(r[row * D + i]));
          hout[row * D + i] = h;
          hv[j] = static_cast<float>(h);
          acc += hv[j] * hv[j];
        }
        acc = simd_sum(acc);
        if (sg == 0) sums[lane] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) sums[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
          acc = simd_sum(sums[lane]);
          if (lane == 0) inv_s[0] = metal::precise::rsqrt(acc / D + eps[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = inv_s[0];
        for (int j = 0; j < 4; ++j) {
          uint i = lid * 4 + j;
          out[row * D + i] = w[i] * static_cast<T>(hv[j] * inv);
        }
    """)
    eps_cache: dict = {}

    def add_norm(x, r, norm):
        d = x.shape[-1]
        n = x.size // d
        eps = eps_cache.get(norm.eps)
        if eps is None:
            eps = eps_cache[norm.eps] = mx.array([norm.eps], mx.float32)
        return kernel(inputs=[x, r, norm.weight, eps], template=[("T", x.dtype), ("D", d)], grid=(d // 4, n, 1),
                      threadgroup=(d // 4, 1, 1), output_shapes=[x.shape, x.shape], output_dtypes=[x.dtype, x.dtype])

    orig = TM.__call__

    def call(self, inputs, cache=None, input_embeddings=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        d = h.shape[-1]
        if (
            cache is None or h.ndim != 3 or h.shape[1] > _DECODE_ROWS or h.dtype != mx.bfloat16
            or not _add_norm_width_ok(d) or _ADD_NORM[0] is None
            or getattr(self, "pipeline_size", 1) != 1 or self.fa_idx is None or self.ssm_idx is None
            or any(not isinstance(L, Q.DecoderLayer) for L in self.layers)
        ):
            return orig(self, inputs, cache, input_embeddings)
        fa_mask = create_attention_mask(h, cache[self.fa_idx])
        ssm_mask = create_ssm_mask(h, cache[self.ssm_idx])
        layers = self.layers
        every = _SPEC_PIPELINE[0] if _SPEC_VERIFY[0] else 0
        n = layers[0].input_layernorm(h)
        for i, (L, c) in enumerate(zip(layers, cache)):
            if L.is_linear:
                r = L.linear_attn(n, ssm_mask, c)
            else:
                r = L.self_attn(n, fa_mask, c)
            h, n = add_norm(h, r, L.post_attention_layernorm)
            nxt = layers[i + 1].input_layernorm if i + 1 < len(layers) else self.norm
            h, n = add_norm(h, L.mlp(n), nxt)
            if every and i + 1 < len(layers) and (i in every if isinstance(every, tuple) else i % every == every - 1):
                mx.async_eval(h, n)
        return n

    _ADD_NORM[0] = add_norm
    TM.__call__ = call
    TM._aqd_add_norm = True
    return True


def _install_gdn_verify() -> bool:
    """MTP verify (2 tokens) on qwen3_5 gated-DeltaNet layers: project both tokens in one
    matmul (weights read once) but run the recurrence token by token and keep the state after
    token 1 on the cache (`cache.rollback`), so a rejected draft restores it instead of
    recomputing. Only active while _SPEC_VERIFY[0] is set."""
    import mlx.core as mx
    import mlx.nn as nn

    try:
        Q = _q35().QL
        compute_g, gated_delta_update = _q35().R.compute_g, _q35().R.gated_delta_update
    except ImportError:
        return False
    if getattr(Q, "_aqd_gdn_verify", False):
        return True
    orig = Q.GatedDeltaNet.__call__

    def call(self, inputs, mask=None, cache=None):
        B, S, _ = inputs.shape
        if (
            not _SPEC_VERIFY[0] or not 2 <= S <= _VERIFY_MAX_ROWS[0] or B != 1 or cache is None or cache[0] is None
            or cache.lengths is not None or self.sharding_group is not None
        ):
            return orig(self, inputs, mask, cache)
        dk, snap = _GDN_DECODE[0], _GDN_SNAPSHOT[0]
        if dk is not None and snap is not None and cache[1] is not None and inputs.dtype == mx.bfloat16 and dk[0](self):
            # fused glue (bit-identical): pre kernel -> one-launch recurrence with per-token states -> post kernel
            qkvz, ba = self._aqd_qkvz(inputs), self._aqd_ba(inputs)
            q, k, v, g, beta, window = dk[1](self, qkvz, ba, cache[0])
            cache[0] = window[:, S:]
            o, state, snaps = snap(q, k, v, g, beta, cache[1])
            cache[1] = state
            cache.rollback = [(window[:, j + 1 : j + 4], snaps[j]) for j in range(S - 1)]
            cache.advance(S)
            return self.out_proj(dk[2](self, o, qkvz).reshape(B, S, -1))
        qkv, z, b, a = _gdn_project(self, inputs)
        conv_input = mx.concatenate([cache[0], qkv], axis=1)
        n_keep = self.conv_kernel_size - 1
        conv_after = [conv_input[:, j : j + n_keep, :] for j in range(1, S)]
        cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = [
            t.reshape(B, S, h, d)
            for t, h, d in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                [self.head_k_dim, self.head_k_dim, self.head_v_dim],
            )
        ]
        q, k = _q35_qk_norm(q, k, k.shape[-1] ** -0.5)
        snap = _GDN_SNAPSHOT[0]
        if snap is not None and cache[1] is not None and q.shape[-1] % 32 == 0 and v.shape[-1] % 4 == 0:
            # One launch for all S tokens; the kernel also writes the state after each of the
            # first S-1 tokens. Same per-token arithmetic as the token-by-token loop below.
            o, state, snaps = snap(q, k, v, compute_g(self.A_log, a, self.dt_bias), _q35_beta(b), cache[1])
            cache[1] = state
            cache.rollback = [(conv_after[j], snaps[j]) for j in range(S - 1)]
            cache.advance(S)
            out = self.norm(o, z)
            return self.out_proj(out.reshape(B, S, -1))
        state, outs, states = cache[1], [], []
        for j in range(S):
            o, state = gated_delta_update(
                q[:, j : j + 1], k[:, j : j + 1], v[:, j : j + 1], a[:, j : j + 1], b[:, j : j + 1],
                self.A_log, self.dt_bias, state, None,
            )
            outs.append(o)
            states.append(state)
        cache[1] = state
        # rollback[j] = (conv window, recurrent state) after the first j + 1 verified tokens
        cache.rollback = list(zip(conv_after, states[:-1]))
        cache.advance(S)
        out = self.norm(mx.concatenate(outs, axis=1), z)
        return self.out_proj(out.reshape(B, S, -1))

    Q.GatedDeltaNet.__call__ = call
    Q._aqd_gdn_verify = True
    return True


class MtpAdapter:
    """What the MTP loop needs from one architecture: the head, the trunk (post-norm hidden),
    the output head, rollback of one rejected token, and the class whose __call__ is
    lm_head(trunk(x)) (hooked to prime the head and keep the last decode hidden state)."""

    def __init__(self, head, trunk, lm_fn, hook_class, rollback_arrays: bool, depth: int = 1):
        self.head = head
        self.trunk = trunk
        self.lm_fn = lm_fn
        self.hook_class = hook_class
        self.rollback_arrays = rollback_arrays
        self.depth = depth

    draft_lm = None  # optional output head over token ids [0, K): drafts only, so lossless

    def draft(self, h_prev, next_ids, cache):
        """(logits for the next token, post-norm MTP hidden of the last position). With draft_lm
        the logits cover ids [0, K) only; argmax indices are token ids either way."""
        u = self.head.advance(h_prev, next_ids, cache)
        norm = getattr(self.head, "head_norm", None) or self.head.norm
        un = norm(u[:, -1:, :])
        return (self.draft_lm or self.lm_fn)(un)[:, -1, :], un

    def logits(self, h):
        return self.lm_fn(h)

    def verify(self, ids, cache):
        _SPEC_VERIFY[0] = True
        # 6+ verify rows on a dense trunk: mlx's multi-row matmul tiles at 5 rows and reads the weights once per
        # tile; the multi-row kernel reads them once for all rows (bit-identical per row, self-tested at load).
        rows = getattr(self, "rows_kernel", False) and ids.shape[-1] >= 6
        if rows:
            _MULTI_ROWS[0] = True
        try:
            return self.trunk(ids, cache)
        finally:
            _SPEC_VERIFY[0] = False
            if rows:
                _MULTI_ROWS[0] = False

    def supports(self, cache) -> bool:
        from mlx_lm.models.cache import ArraysCache, KVCache

        allowed = (KVCache, ArraysCache) if self.rollback_arrays else (KVCache,)
        return all(type(c) in allowed for c in cache)

    def new_mcache(self):
        """An empty cache for the MTP layer."""
        from mlx_lm.models.cache import KVCache

        return KVCache()

    def rollback(self, cache, rejected: int = 1, verified: int = 2) -> None:
        """Undo the last `rejected` of `verified` tokens just run through verify."""
        rollback_caches(cache, rejected, verified)


def rollback_caches(caches, rejected: int, verified: int) -> None:
    """Undo the last `rejected` of `verified` tokens a verify pass just ran: attention caches (KVCache, or a CacheList
    of them) are trimmed; recurrent ArraysCaches restore the state recorded after token `kept` (qwen3_5:
    `cache.rollback[j] = (conv, state)`; qwen4_exp: `cache.aqd_steps[slot][j]`, any of its slots)."""
    from mlx_lm.models.cache import ArraysCache

    kept = verified - rejected
    for c in caches:
        if not isinstance(c, ArraysCache):
            c.trim(rejected)
            continue
        steps = getattr(c, "aqd_steps", None)
        if steps:
            for slot, values in steps.items():
                c[slot] = values[kept - 1]
        else:
            conv, state = c.rollback[kept - 1]
            c[0], c[1] = conv, state


def _qwen4_record(cache, slot: int, steps: list) -> None:
    """Keep the value a recurrent slot had after each of the first S-1 verified tokens (for rollback_caches)."""
    d = getattr(cache, "aqd_steps", None)
    if d is None:
        d = cache.aqd_steps = {}
    d[slot] = steps


def _qwen4_verifying(x, cache) -> bool:
    return (_SPEC_VERIFY[0] and 2 <= x.shape[1] <= _VERIFY_MAX_ROWS[0] and x.shape[0] == 1 and cache is not None
            and cache.lengths is None)


def _install_qwen4_verify() -> bool:
    """MTP verify (S tokens) on qwen4_exp: the recurrent slots keep their value after each verified token, so a rejected
    draft restores it instead of recomputing. Deltanet: projections for all S tokens in one matmul, the recurrence token
    by token (each step the decode call, so accepted tokens match plain decode); its conv window, the PLE short conv
    and the n-gram history are windows of what the layer concatenates anyway. Only active while _SPEC_VERIFY[0]."""
    import mlx.core as mx
    import mlx.nn as nn

    try:
        import mlx_lm.models.qwen4_exp.layers as L
    except ImportError:
        return False
    if getattr(L, "_aqd_verify", False):
        return True
    gdn_orig, conv_orig, ngram_orig = L.GatedDeltaNet.__call__, L.PLELayer._short_conv, L.NGramEmbedding.__call__

    def gdn(self, x, mask=None, cache=None):
        if not _qwen4_verifying(x, cache) or cache[0] is None or cache[1] is None:
            return gdn_orig(self, x, mask, cache)
        B, S, _ = x.shape
        mixed_qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        if mask is not None:
            mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([cache[0], mixed_qkv], axis=1)
        n_keep = self.conv_kernel_size - 1
        conv_steps = [mx.contiguous(conv_input[:, j : j + n_keep]) for j in range(1, S)]
        cache[0] = mx.contiguous(conv_input[:, -n_keep:])
        conv_out = nn.silu(self.conv1d(conv_input))
        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)
        q, k = L.normalize_qk(q, k, inv_scale=self.dk**-0.5, eps=1e-6)
        state, outs, states = cache[1], [], []
        for j in range(S):
            o, state = L.gated_delta_update(
                q[:, j : j + 1], k[:, j : j + 1], v[:, j : j + 1], a=a[:, j : j + 1], b=b[:, j : j + 1],
                A_log=self.A_log, dt_bias=self.dt_bias, state=state, mask=None, use_kernel=not self.training,
            )
            outs.append(o)
            states.append(state)
        cache[1] = state
        cache.advance(S)
        _qwen4_record(cache, 0, conv_steps)
        _qwen4_record(cache, 1, states[:-1])
        out = mx.concatenate(outs, axis=1)
        return self.out_proj(self.norm(out, gate=z).reshape(B, S, -1))

    def short_conv(self, x, cache):
        # The window the original keeps (`_keep_last(full, n)`), after each verified token.
        if _qwen4_verifying(x, cache) and cache[2] is not None:
            n = self.short_conv_state_len
            full = mx.concatenate([cache[2], x], axis=1)
            _qwen4_record(cache, 2, [mx.contiguous(full[:, j : j + n]) for j in range(1, x.shape[1])])
        return conv_orig(self, x, cache)

    def ngram(self, ids, cache=None):
        # Slot 3 holds the last n-1 tokens ^ eos (see NGramEmbedding.__call__), after each verified token.
        if _qwen4_verifying(ids, cache) and cache[3] is not None:
            n, eos = self.ngram_size, self.eos_token_id
            history = mx.concatenate([cache[3] ^ eos, ids], axis=1)
            _qwen4_record(cache, 3, [mx.contiguous(history[:, j : j + n - 1]) ^ eos for j in range(1, ids.shape[1])])
        return ngram_orig(self, ids, cache)

    L.GatedDeltaNet.__call__ = gdn
    L.PLELayer._short_conv = short_conv
    L.NGramEmbedding.__call__ = ngram
    L._aqd_verify = True
    return True


def _qwen4_trunk(inner):
    """qwen4_exp's text model up to (not including) the final mixer: the hc-wide residual [B, T, hc * hidden]."""
    import mlx.core as mx
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask

    def trunk(ids, cache=None, input_embeddings=None):
        h = inner.embed_tokens(ids) if input_embeddings is None else input_embeddings
        if cache is None:
            cache = [None] * len(inner.layers)
        attn_cache = cache[inner.first_attention]
        mask = create_attention_mask(h, cache=attn_cache[0] if attn_cache is not None else None)
        conv_mask = create_ssm_mask(h, cache=cache[inner.first_linear])
        h = mx.tile(h, (1, 1, inner.hc))
        for layer, c in zip(inner.layers, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
        return h

    return trunk


def qwen4_mtp_head(model):
    """Empty MTP head for qwen4_exp (Qwen4 MoE; SGLang qwen4_exp_mtp), depth 1, on the hc streams: per stream
    fc_embedding(pre_fc_norm_embedding(embed(x_{t+1}))) + fc_hidden(stream of pre_fc_norm_hidden(h_t)) -> one
    full-attention hyper-connection decoder layer -> (its own) hyper_connection_mixer -> shared lm_head. h_t is the
    trunk's hc-wide residual before the final mixer; the layer's hc-wide output is the next draft step's h."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx_lm.models.qwen4_exp.layers as L
    from mlx_lm.layers.attention import create_attention_mask

    inner = model.model
    args = model.args.text
    d, hc = args.hidden_size, args.hc_count
    layer_idx = args.layer_types.index("full_attention")
    if layer_idx + 1 in args.ple_layer_ids:
        raise ValueError("qwen4 MTP: the first attention layer is a PLE layer")

    class MtpHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc_embedding = nn.Linear(d, d, bias=False)
            self.fc_hidden = nn.Linear(d, d, bias=False)
            self.pre_fc_norm_embedding = L.RMSNorm(d, eps=args.rms_norm_eps)
            # one RMSNorm over the whole hc-wide residual (SGLang qwen4_exp_mtp: GemmaRMSNorm(hc_count * hidden_size))
            self.pre_fc_norm_hidden = L.RMSNorm(hc * d, eps=args.rms_norm_eps)
            self.layer = L.DecoderLayer(args, layer_idx=layer_idx)
            self.hyper_connection_mixer = L.GatedResidual(args, use_combine=False)

        def advance(self, h_prev, next_ids, cache):
            B, T, _ = h_prev.shape
            e = self.fc_embedding(self.pre_fc_norm_embedding(inner.embed_tokens(next_ids)))
            hn = self.pre_fc_norm_hidden(h_prev).reshape(B, T, hc, d)
            u = (self.fc_hidden(hn) + e[:, :, None, :]).reshape(B, T, hc * d)
            mask = create_attention_mask(u, cache=cache[0] if cache is not None else None)
            return self.layer(u, mask=mask, conv_mask=None, cache=cache, ids=None)

        def __call__(self, h_prev, next_ids, cache):
            u = self.advance(h_prev, next_ids, cache)
            return _qwen4_lm(model)(self.hyper_connection_mixer(u[:, -1:, :]))[:, -1, :]

    return MtpHead()


def _qwen4_lm(model):
    """lm_head over mixed (hidden-wide) states."""
    if getattr(model.args.text, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear
    return model.lm_head


class Qwen4MtpAdapter(MtpAdapter):
    """MtpAdapter on the hc streams: the trunk, verify and the draft chain pass the hc-wide residual; logits mix it first
    (the trunk's mixer for the trunk, the head's own for drafts)."""

    def __init__(self, model, head, depth: int):
        self.model = model
        inner = model.model
        lm = _qwen4_lm(model)
        super().__init__(head, _qwen4_trunk(inner), lambda h: lm(inner.hyper_connection_mixer(h)), type(model),
                         rollback_arrays=True, depth=depth)
        self.head_lm = lm

    def draft(self, h_prev, next_ids, cache):
        """(logits for the next token, the MTP layer's hc-wide residual at the last position: the next draft's h)."""
        u = self.head.advance(h_prev, next_ids, cache)[:, -1:, :]
        mixed = self.head.hyper_connection_mixer(u)
        return (self.draft_lm or self.head_lm)(mixed)[:, -1, :], u

    def supports(self, cache) -> bool:
        from mlx_lm.models.cache import ArraysCache, CacheList

        return all(type(c) in (CacheList, ArraysCache) for c in cache)

    def new_mcache(self):
        from mlx_lm.models.cache import CacheList, KVCache

        return CacheList(KVCache(), KVCache())


def load_mtp(model, model_dir: Path):
    """MtpAdapter from `<model_dir>/mtp.safetensors`, or None. The file's metadata names the
    architecture (mlx_mtp writes it at conversion)."""
    import mlx.core as mx
    import mlx.nn as nn

    path = model_dir / MTP_FILE
    if not path.exists():
        return None
    if type(model).__module__.startswith("mlx_lm.models.inkling2"):
        return load_dspark(model, model_dir)
    weights, meta = mx.load(str(path), return_metadata=True)
    kind = meta.get("model_type") or "glm4_moe_lite"
    if kind == "glm4_moe_lite" and _is_glm(model):
        import mlx_lm.models.glm4_moe_lite as GM

        head = glm_mtp_head(model)
        # MoE: every extra verify token reads extra experts, so one draft is the default.
        depth = int(_setting("AQD_MTP_DEPTH"))
        adapter = MtpAdapter(head, model.model, model.lm_head, GM.Model, rollback_arrays=False, depth=max(1, min(depth, 3)))
        if not _install_mla_small_l():
            return None
    elif kind == "qwen3_5" and _is_q35(model):
        trunk, lm_fn, targs, hook_cls = _q35_parts(model)
        moe = int(getattr(targs, "num_experts", 0) or 0) > 0
        head = qwen_mtp_head(model)
        # Depth 2 (second draft from the MTP layer's own output): opt-in on dense Qwen3.8-27B (1.18x
        # in-process but did not beat both server controls); default on qwen3_5_moe, where it beat depth 1
        # by 4% and depth 3 by 8% (same-process interleaved, greedy + temp 0.6). AQD_MTP_DEPTH overrides.
        depth = int(_setting("AQD_MTP_DEPTH"))
        adapter = MtpAdapter(head, trunk, lm_fn, hook_cls, rollback_arrays=True, depth=max(1, min(depth, 3)))
        if not _install_gdn_verify():
            return None
        # Round controller (AQD_MTP_ADAPT): 0..AQD_MTP_MAX_DEPTH drafts per round by expected tokens per cost.
        # default (auto): dense heads, where extra verify rows are nearly free (Qwen3.8-27B: 2.19x plain vs 1.65x at
        # depth 1); MoE trunks pay per row and keep their tuned fixed depth (Qwen3.6: neutral). "all" forces it on.
        adapter.adaptive = _MTP_ADAPT[0] and (not moe or _setting("AQD_MTP_ADAPT").strip().lower() == "all")
        adapter.moe = moe
        adapter.kmax = max(1, min(int(_setting("AQD_MTP_MAX_DEPTH")), 7))
        if adapter.adaptive:
            _VERIFY_MAX_ROWS[0] = max(_VERIFY_MAX_ROWS[0], adapter.kmax + 1)
            if not moe and _setting("AQD_MTP_ROWS_KERNEL") not in ("0", "false", "no"):
                _install_rows_qmm()
                adapter.rows_kernel = bool(_rows_selftest().get("kernel_ok"))
    elif kind == "qwen4_exp" and _is_qwen4_exp(model):
        head = qwen4_mtp_head(model)
        depth = int(_setting("AQD_MTP_DEPTH"))
        adapter = Qwen4MtpAdapter(model, head, depth=max(1, min(depth, 3)))
        if not _install_qwen4_verify():
            return None
        # MoE trunk: verify rows pay per expert read, so keep the fixed depth unless AQD_MTP_ADAPT=all.
        adapter.adaptive = _MTP_ADAPT[0] and _setting("AQD_MTP_ADAPT").strip().lower() == "all"
        adapter.moe = True
        adapter.kmax = max(1, min(int(_setting("AQD_MTP_MAX_DEPTH")), 7))
        if adapter.adaptive:
            _VERIFY_MAX_ROWS[0] = max(_VERIFY_MAX_ROWS[0], adapter.kmax + 1)
    else:
        return None
    # Draft over token ids [0, K) only: lossless (the verifier samples), 0.9 ms less per draft on
    # a 248K vocab, acceptance checked at 32K/64K on Qwen3.6-35B-A3B. 0 = full vocab.
    vocab = int(_setting("AQD_MTP_DRAFT_VOCAB") or 0)
    if vocab > 0:
        adapter.draft_lm = _prefix_rows_head(model, vocab)
    bits = int(meta.get("bits") or 16)
    if bits < 16:
        group = int(meta.get("group_size") or 64)
        if kind == "qwen4_exp":
            quantize_qwen4_mtp_head(head, group, bits)
        elif meta.get("router_bits"):
            quantize_mtp_head(head, group, bits, int(meta["router_bits"]))
        else:
            nn.quantize(head, group_size=group, bits=bits)
    head.load_weights(list(mtp_module_names(weights).items()), strict=True)
    mx.eval(head.parameters())
    if kind == "qwen3_5" and isinstance(getattr(head, "layer", None), nn.Module):
        if getattr(_q35().QL, "_aqd_fused", False):
            _fuse_qwen35_layer(head.layer, _setting("AQD_MOE_GLUE") not in ("0", "false", "no"))
    return adapter


def _install_dspark_taps() -> bool:
    """Wrap Inkling's DecoderLayer (visit inputs) and _conv_state (verify windows); idle unless _DSPARK_TAP is on."""
    try:
        import mlx_lm.models.inkling2.layers as IL
    except ImportError:
        return False
    if getattr(IL.DecoderLayer, "_aqd_dspark_taps", False):
        return True
    orig_layer = IL.DecoderLayer.__call__
    orig_state = IL._conv_state

    def layer_call(self, hidden_states, *args, **kwargs):
        tap = _DSPARK_TAP
        if tap["on"]:
            v = tap["visit"]
            tap["visit"] = v + 1
            if v in tap["want"]:
                tap["rows"][v] = hidden_states
            every = _SPEC_PIPELINE[0]
            if every and v and v % every == 0:
                # DSpark rounds are synchronous: submit the visits built so far so the GPU runs while Python builds
                # the rest of the trunk (~5 ms of graph building per call otherwise exposed). Same ops, same results.
                import mlx.core as mx
                mx.async_eval(hidden_states)
        return orig_layer(self, hidden_states, *args, **kwargs)

    def conv_state(window, lengths, n):
        out = orig_state(window, lengths, n)
        if _DSPARK_TAP["verify"]:
            _DSPARK_TAP["convlog"][id(out)] = (out, window)
        return out

    IL.DecoderLayer.__call__ = layer_call
    IL._conv_state = conv_state
    IL.DecoderLayer._aqd_dspark_taps = True
    _install_linear_ring()
    return True


class _DSparkCtx:
    """The draft's context K/V (one KVCache per draft layer) with the absolute position of every entry, kept as
    (start, count) runs: entries are appended in position order, possibly with gaps (tokens decoded while the
    sequence was batched with others), so a sliding layer's visible keys are always a suffix."""

    def __init__(self, n_layers: int, start: int):
        from mlx_lm.models.cache import KVCache

        self.kv = [KVCache() for _ in range(n_layers)]
        self.runs: list[list[int]] = []  # [start, count]
        self.base = [0] * n_layers  # entries dropped from the front of each layer's cache (compaction)
        self.next_pos = int(start)
        self.last_feat = None  # target features of the newest entry (the markov head's f_rnn input)

    def count(self) -> int:
        return sum(c for _, c in self.runs)

    def first_index_at(self, pos: int) -> int:
        """Index of the first entry with position >= pos."""
        idx = 0
        for start, count in self.runs:
            if start + count <= pos:
                idx += count
                continue
            return idx + max(pos - start, 0)
        return idx

    def append(self, layer: int, k, v):
        self.kv[layer].update_and_fetch(k, v)

    def note(self, pos0: int, n: int, last_feat) -> None:
        if self.runs and self.runs[-1][0] + self.runs[-1][1] == pos0:
            self.runs[-1][1] += n
        else:
            self.runs.append([pos0, n])
        self.next_pos = pos0 + n
        self.last_feat = last_feat

    def compact(self, layer: int, min_pos: int, slack: int = 1024) -> None:
        """Sliding layer: drop entries before min_pos (no later draft can see them) once more than `slack`."""
        c = self.kv[layer]
        if c.keys is None:
            return
        lo = max(self.first_index_at(min_pos) - self.base[layer], 0)
        if lo > slack:
            c.keys = mx_contiguous(c.keys[..., lo:c.offset, :])
            c.values = mx_contiguous(c.values[..., lo:c.offset, :])
            c.offset -= lo
            self.base[layer] += lo

    def fetch(self, layer: int, min_pos: int | None):
        """Keys and values of entries with position >= min_pos (all when None), or (None, None)."""
        c = self.kv[layer]
        if c.keys is None or c.offset == 0:
            return None, None
        lo = 0 if min_pos is None else max(self.first_index_at(min_pos) - self.base[layer], 0)
        if lo >= c.offset:
            return None, None
        return c.keys[..., lo:c.offset, :], c.values[..., lo:c.offset, :]


def mx_contiguous(a):
    import mlx.core as mx

    return mx.contiguous(a)


class DSparkAdapter:
    """Inkling 2's DSpark drafter (mtp.safetensors; llama.cpp src/models/dspark.cpp + dflash.cpp, converter
    conversion/inkling2.py). The draft attends to context K/V made from target features (inputs of layer visits
    5 / 23 / 41 and the final norm output), drafts `depth` tokens after the anchor in one block (anchor embedding +
    mask embeddings, non-causal), and a markov RNN head chains the block positions. Lossless: the verifier samples
    every position itself and a draft is kept only when it equals that sample."""

    kind = "dspark"

    def __init__(self, model, weights: dict, cfg: dict, depth: int, draft_vocab: int):
        import mlx.core as mx
        import mlx.nn as nn

        self.model = model
        self.tm = model.model.language_model
        text = model.args.text
        self.softcap = float(text.final_logit_softcapping or 0.0)
        self.n_vocab = int(text.unpadded_vocab_size)
        mt = cfg
        self.targets = [int(t) for t in mt["target_layer_ids"]]
        self.block = int(mt["block_size"])
        self.depth = max(1, min(int(depth), self.block - 1))
        self.local = set(int(i) for i in mt.get("local_layer_ids") or [])
        self.window = int(mt.get("sliding_window_size") or 0)
        self.n_layers = int(mt["num_hidden_layers"])
        self.hq, self.hk = int(mt["num_attention_heads"]), int(mt["num_key_value_heads"])
        self.hd = int(mt.get("head_dim") or mt["hidden_size"] // self.hq)
        self.d = int(mt["hidden_size"])
        self.eps = float(mt.get("rms_norm_eps") or 1e-6)
        self.theta = float(mt.get("rope_theta") or 1e6)
        self.trunk = lambda inputs, cache, *a, **k: self.tm(inputs, cache=cache)
        self.hook_class = type(model)
        self.rollback_arrays = True
        bf = mx.bfloat16
        W = {k: v.astype(bf) if v.dtype in (mx.float32, mx.float16, mx.bfloat16) else v for k, v in weights.items()}
        fuse = mx.softmax(W.pop("fuse_weight").astype(mx.float32), axis=-1)  # rows: draft layers, then the markov head
        self.fuse = fuse
        self.mask_embed = W.pop("mask_embed").reshape(1, 1, -1)
        mk = "markov_head."
        self.w1 = W.pop(mk + "markov_w1.weight")[: self.n_vocab]
        self.rnn_w = W.pop(mk + "rnn_proj.weight").astype(mx.float32)
        self.rnn_b = W.pop(mk + "rnn_proj.bias").astype(mx.float32)
        self.mk_norm = W.pop(mk + "dflare_norm.weight")
        hid_w = W.pop(mk + "hidden_out.weight").astype(mx.float32)  # [D, R]
        hid_b = W.pop(mk + "hidden_out.bias").astype(mx.float32)
        self.rank = int(self.w1.shape[1])
        self.W = W
        # Output head over token ids [0, Vd): the draft only decides what is tried.
        self.vd = min(int(draft_vocab), self.n_vocab) if draft_vocab > 0 else self.n_vocab
        head = model.lm_head
        if isinstance(head, nn.QuantizedLinear):
            self.head_q = (head.weight[: self.vd], head.scales[: self.vd],
                           head.biases[: self.vd] if getattr(head, "biases", None) is not None else None,
                           head.group_size, head.bits, getattr(head, "mode", "affine"))
            full = lambda rows: mx.dequantize(head.weight[rows], head.scales[rows],
                                              head.biases[rows] if getattr(head, "biases", None) is not None else None,
                                              group_size=head.group_size, bits=head.bits, mode=getattr(head, "mode", "affine"))
        else:
            self.head_q = None
            self.head_w = head.weight[: self.vd]
            full = lambda rows: head.weight[rows]
        # markov bias in vocab space (llama.cpp folds it the same way): w2 = unembed @ hidden_out, b2 = unembed @ b
        w2, b2 = [], []
        for i in range(0, self.vd, 8192):
            rows = slice(i, min(i + 8192, self.vd))
            u = full(rows).astype(mx.float32)
            w2.append((u @ hid_w).astype(bf))
            b2.append(u @ hid_b)
            mx.eval(w2[-1], b2[-1])
        self.w2 = mx.concatenate(w2)
        self.b2 = mx.concatenate(b2)
        self.bits = int(_setting("AQD_DSPARK_BITS") or 16)
        self.Q = {}
        if self.bits < 16:
            for name in list(W):
                w = W[name]
                if w.ndim == 2 and w.shape[1] % 64 == 0 and min(w.shape) >= 64:
                    self.Q[name] = tuple(mx.quantize(w, group_size=64, bits=self.bits)) + (64, self.bits)
                    del W[name]
            self.Q["w2"] = tuple(mx.quantize(self.w2, group_size=64, bits=self.bits)) + (64, self.bits)
            self.w2 = None
            if self.head_q is None:
                wq, sc, bi = mx.quantize(self.head_w, group_size=64, bits=self.bits)
                self.head_q, self.head_w = (wq, sc, bi, 64, self.bits, "affine"), None
        mx.eval(self.b2, self.fuse, self.rnn_w, self.rnn_b, *W.values(), *[a for q in self.Q.values() for a in q[:3]])
        _DSPARK_TAP["want"] = frozenset(self.targets[:-1])

    # -- interface shared with MtpAdapter -------------------------------------------------------------------
    def logits(self, h):
        """Model.__call__'s output head: lm_head, f32, softcap, unpadded vocab."""
        import mlx.core as mx

        logits = self.model.lm_head(h).astype(mx.float32)
        if self.softcap:
            logits = mx.tanh(logits / self.softcap) * self.softcap
        return logits[..., : self.n_vocab]

    def supports(self, cache) -> bool:
        from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

        return all(
            type(c) is CacheList and len(c.caches) == 2 and type(c[0]) in (KVCache, RotatingKVCache)
            and type(c[1]) is ArraysCache and c[0].keys is not None
            for c in cache
        )

    def new_cache(self, start: int) -> _DSparkCtx:
        return _DSparkCtx(self.n_layers, start)

    # -- target side ------------------------------------------------------------------------------------------
    def run_trunk(self, inputs, cache, verify: bool = False):
        """(post-norm hidden, target features: one [B, T, D] array per target id) of one trunk call."""
        import mlx.core as mx

        tap = _DSPARK_TAP
        tap.update(on=True, verify=verify, visit=0, rows={}, convlog={} if verify else tap["convlog"])
        try:
            h = self.trunk(inputs, cache)
        finally:
            tap["on"] = False
            tap["verify"] = False
        rows = tap["rows"]
        tap["rows"] = {}
        return h, [rows[t] for t in self.targets[:-1]] + [h]

    def rollback(self, cache, rejected: int, verified: int) -> None:
        """Undo the last `rejected` of `verified` tokens just run through run_trunk(verify=True). Sliding-window
        caches are also brought back to at most max_size keys (the next multi-token step keeps max_size - 1)."""
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        kept = verified - rejected
        log = _DSPARK_TAP["convlog"]
        _DSPARK_TAP["convlog"] = {}
        for c in cache:
            kv, conv = c[0], c[1]
            if type(kv) is KVCache:
                if rejected:
                    kv.trim(rejected)
            elif getattr(kv, "_aqd_lin", False):
                kv._aqd_n -= rejected
                kv.offset -= rejected
                kv._idx = kv._aqd_n
            else:
                # a multi-token update concatenates in temporal order (_idx == keys.shape[2])
                n = kv.keys.shape[2] - rejected
                lo = max(n - kv.max_size, 0)
                if rejected or lo:
                    kv.keys = kv.keys[..., lo:n, :]
                    kv.values = kv.values[..., lo:n, :]
                kv.offset -= rejected
                short = kv.max_size - kv.keys.shape[2]
                if kv.offset >= kv.max_size and short > 0:
                    # every new token rejected: the concat kept max_size - 1 older keys. Pad the front to a full
                    # ring; the pad is the slot the next one-token write fills (or the next concat trims).
                    pad = mx.zeros(kv.keys.shape[:2] + (short,) + kv.keys.shape[3:], kv.keys.dtype)
                    kv.keys = mx.concatenate([pad, kv.keys], axis=2)
                    kv.values = mx.concatenate([pad.astype(kv.values.dtype), kv.values], axis=2)
                kv._idx = kv.keys.shape[2]
            if rejected:
                for i in range(len(conv.cache)):
                    entry = log.get(id(conv.cache[i]))
                    if entry is None:
                        raise RuntimeError("dspark: no verify window for a conv state")
                    state, window = entry
                    k1 = state.shape[1]
                    conv.cache[i] = mx.contiguous(window[:, kept : kept + k1])

    # -- draft side -------------------------------------------------------------------------------------------
    def inject(self, ctx: _DSparkCtx, feats, pos0: int) -> None:
        """Context K/V for target features of positions pos0 .. pos0 + T - 1 (lazy)."""
        import mlx.core as mx

        T = int(feats[0].shape[1])
        W = self.W
        rows = [f[0] for f in feats]
        for li in range(self.n_layers):
            pre = f"layers.{li}."
            c = self._mix(rows, self.fuse[li]).astype(mx.bfloat16)
            c = mx.fast.rms_norm(c, W[pre + "dflare_norm.weight"], self.eps)[None]
            k = self._mm(c, pre + "self_attn.k_proj_ctx.weight").reshape(1, T, self.hk, self.hd)
            k = mx.fast.rms_norm(k, W[pre + "self_attn.k_norm_ctx.weight"], self.eps).transpose(0, 2, 1, 3)
            k = mx.fast.rope(k, self.hd, traditional=False, base=self.theta, scale=1.0, offset=pos0)
            v = self._mm(c, pre + "self_attn.v_proj_ctx.weight").reshape(1, T, self.hk, self.hd).transpose(0, 2, 1, 3)
            ctx.append(li, k, v)
        ctx.note(pos0, T, [r[-1] for r in rows])
        if self.window:
            for li in self.local:
                ctx.compact(li, ctx.next_pos - self.window)

    @staticmethod
    def _mix(rows, weights):
        """sum_i weights[i] * rows[i] in f32, one tap at a time."""
        import mlx.core as mx

        acc = None
        for i, r in enumerate(rows):
            term = r.astype(mx.float32) * weights[i]
            acc = term if acc is None else acc + term
        return acc

    def _mm(self, x, name):
        """x @ W[name].T, 8-bit when the draft is quantized."""
        import mlx.core as mx

        q = self.Q.get(name)
        if q is None:
            return x @ (self.W[name] if name != "w2" else self.w2).T
        return mx.quantized_matmul(x, q[0], q[1], q[2], transpose=True, group_size=q[3], bits=q[4])

    def _head(self, x):
        import mlx.core as mx

        if self.head_q is None:
            return x @ self.head_w.T
        w, sc, bi, g, b, mode = self.head_q
        return mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=g, bits=b, mode=mode)

    def draft(self, ctx: _DSparkCtx, anchor, pos: int, k: int | None = None, temp: float = 0.0, qs: list | None = None, sampler=None) -> list:
        """`k` drafts after `anchor` (token at position `pos`), as lazy uint32 [1] arrays: greedy, or with temp > 0
        sampled from the draft's own (softcapped, tempered) distribution, each q appended to `qs` (for p/q verify)."""
        import mlx.core as mx
        import mlx.nn as nn

        k = self.depth if k is None else k
        W, D, T = self.W, self.d, k + 1
        a = anchor if isinstance(anchor, mx.array) else mx.array([int(anchor)], dtype=mx.uint32)
        a = a.reshape(1, 1)
        x = mx.concatenate([self.tm.embed(a).astype(mx.bfloat16), mx.broadcast_to(self.mask_embed, (1, k, D))], axis=1)
        for li in range(self.n_layers):
            pre = f"layers.{li}."
            kc, vc = ctx.fetch(li, pos - self.window if li in self.local and self.window else None)
            h = mx.fast.rms_norm(x, W[pre + "input_layernorm.weight"], self.eps)
            q = self._mm(h, pre + "self_attn.q_proj.weight").reshape(1, T, self.hq, self.hd)
            q = mx.fast.rms_norm(q, W[pre + "self_attn.q_norm.weight"], self.eps).transpose(0, 2, 1, 3)
            kb = self._mm(h, pre + "self_attn.k_proj.weight").reshape(1, T, self.hk, self.hd)
            kb = mx.fast.rms_norm(kb, W[pre + "self_attn.k_norm.weight"], self.eps).transpose(0, 2, 1, 3)
            vb = self._mm(h, pre + "self_attn.v_proj.weight").reshape(1, T, self.hk, self.hd).transpose(0, 2, 1, 3)
            q = mx.fast.rope(q, self.hd, traditional=False, base=self.theta, scale=1.0, offset=pos)
            kb = mx.fast.rope(kb, self.hd, traditional=False, base=self.theta, scale=1.0, offset=pos)
            if kc is not None:
                kb, vb = mx.concatenate([kc, kb], axis=2), mx.concatenate([vc, vb], axis=2)
            o = mx.fast.scaled_dot_product_attention(q, kb, vb, scale=self.hd ** -0.5, mask=None)
            x = x + self._mm(o.transpose(0, 2, 1, 3).reshape(1, T, -1), pre + "self_attn.o_proj.weight")
            h = mx.fast.rms_norm(x, W[pre + "post_attention_layernorm.weight"], self.eps)
            gu = nn.silu(self._mm(h, pre + "mlp.gate_proj.weight")) * self._mm(h, pre + "mlp.up_proj.weight")
            x = x + self._mm(gu, pre + "mlp.down_proj.weight")
        hid = mx.fast.rms_norm(x, W["norm.weight"], self.eps)[0]  # [T, D]
        base = self._head(hid[1:]).astype(mx.float32)  # [k, Vd]; softcap is monotone, greedy skips it
        if ctx.last_feat is not None:
            f = self._mix(ctx.last_feat, self.fuse[-1]).astype(mx.bfloat16)
            f_rnn = mx.fast.rms_norm(f, self.mk_norm, self.eps).astype(mx.float32)
        else:
            f_rnn = mx.zeros((D,), mx.float32)
        hid32 = hid.astype(mx.float32)
        R = self.rank
        state = mx.zeros((R,), mx.float32)
        prev = a.reshape(1)
        out = []
        for i in range(1, T):
            w1p = self.w1[prev].reshape(R).astype(mx.float32)
            joint = mx.concatenate([state, w1p, hid32[i], f_rnn])
            j = self.rnn_w @ joint + self.rnn_b
            gate, cand, mo = mx.sigmoid(j[:R]), mx.tanh(j[R:2 * R]), mx.tanh(j[2 * R:])
            state = cand + gate * (state - cand)
            col = base[i - 1] + self._mm(mo.astype(mx.bfloat16)[None], "w2")[0].astype(mx.float32) + self.b2
            if temp > 0:
                lq = _sample_filter(sampler, mx.tanh(col / self.softcap) * self.softcap if self.softcap else col, temp)
                prev = mx.random.categorical(lq).astype(mx.uint32).reshape(1)
                if qs is not None:
                    qs.append(mx.exp(lq))
            else:
                prev = mx.argmax(col).astype(mx.uint32).reshape(1)
            out.append(prev)
        return out


def load_dspark(model, model_dir: Path):
    """DSparkAdapter from Inkling's `<model_dir>/mtp.safetensors`, or None. AQD_DSPARK=1 enables; AQD_DSPARK_K
    drafts per step (default 3); AQD_DSPARK_VOCAB draft head over ids [0, V) (0 = full)."""
    import mlx.core as mx

    if _setting("AQD_DSPARK") in ("0", "", "false", "no"):
        return None
    path = model_dir / MTP_FILE
    if not path.exists():
        return None
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    mt = cfg.get("mtp_config") or (cfg.get("text_config") or {}).get("mtp_config")
    if not mt or mt.get("markov_head_type") != "rnn_hidden" or not _install_dspark_taps():
        return None
    weights = mx.load(str(path))
    adapter = DSparkAdapter(
        model, weights, mt,
        depth=int(_setting("AQD_DSPARK_K")),
        draft_vocab=int(_setting("AQD_DSPARK_VOCAB") or 0),
    )
    log_mlx(f"dspark: draft loaded ({adapter.n_layers} layers, block {adapter.block}, {adapter.depth} drafts per step, "
            f"draft vocab {adapter.vd}, {adapter.bits}-bit)")
    return adapter


def _install_mtp_prime_hook(engine) -> bool:
    """While a lone request prefills, feed each chunk's final hidden states to the MTP layer so
    its own attention cache covers the prompt (acceptance 0.66 -> 0.79 at 8K in tests)."""
    import mlx.core as mx

    cls = engine.mtp.hook_class
    if getattr(cls, "_aqd_mtp_hook", False):
        return True
    orig = cls.__call__

    def call(self, inputs, cache=None, *args, **kwargs):
        adapter = engine.mtp
        if (
            adapter is None
            or inputs.ndim != 2
            or inputs.shape[0] != 1
            or len(engine.jobs) != 1
            or (inputs.shape[1] > 1 and engine._mtp_prime is None)
        ):
            return orig(self, inputs, cache, *args, **kwargs)
        if getattr(adapter, "kind", "") == "dspark":
            if args or any(v is not None for v in kwargs.values()):
                return orig(self, inputs, cache, *args, **kwargs)
            prime = engine._mtp_prime
            h, feats = adapter.run_trunk(inputs, cache)
            if inputs.shape[1] == 1:
                engine._mtp_last_h = h[:, -1:, :]
            if prime is not None:
                try:
                    adapter.inject(prime["mcache"], feats, prime["pos"])
                    prime["pos"] += int(inputs.shape[1])
                    mx.async_eval(*[c.keys for c in prime["mcache"].kv], *[c.values for c in prime["mcache"].kv])
                except Exception as exc:
                    log_mlx(f"dspark: prime skipped: {exc}")
                    engine._mtp_prime = None
            return adapter.logits(h)
        h = adapter.trunk(inputs, cache, *args, **kwargs)
        if inputs.shape[1] == 1:
            # The lone sequence's latest decode hidden state: the MTP takeover drafts from it.
            engine._mtp_last_h = h[:, -1:, :]
            return adapter.logits(h)
        prime = engine._mtp_prime
        try:
            carry = prime["carry"]
            if carry is None:
                h_prev, ids = h[:, :-1, :], inputs[:, 1:]
            else:
                h_prev, ids = mx.concatenate([carry, h[:, :-1, :]], axis=1), inputs
            prime["carry"] = h[:, -1:, :]
            adapter.head.advance(h_prev, ids, prime["mcache"])
            mx.async_eval(*[a for a in prime["mcache"].state if a is not None])
        except Exception as exc:
            log_mlx(f"mtp: prime skipped: {exc}")
            engine._mtp_prime = None
        return adapter.logits(h)

    cls.__call__ = call
    cls._aqd_mtp_hook = True
    return True

def snapshot_batch_cache(cache):
    """Per-layer snapshot of a one-row batch cache as plain caches (KV views + recurrent arrays),
    or None if a layer type is unknown or the row is padded."""
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache

    out = []
    for layer in cache:
        parts = _cache_list_parts(layer)
        if parts is not None:
            try:
                if any(getattr(part, "keys", None) is None and type(part).__name__ != "ArraysCache" for part in parts):
                    return None
                # mlx-lm counts left_padding down as tokens pass: an unpadded row reads <= 0
                if any(int(mx.max(part.left_padding).item()) > 0 for part in parts
                       if getattr(part, "left_padding", None) is not None):
                    return None
                fresh = layer.extract(0)
            except Exception:
                return None
            if prompt_cache_sizes([fresh]) == []:
                return None
            out.append(fresh)
            continue
        if type(layer) is ArraysCache:
            if any(a is None for a in layer.cache):
                return None
            fresh = ArraysCache(len(layer.cache))
            fresh.cache = list(layer.cache)
            out.append(fresh)
        elif type(layer) is KVCache:
            if layer.keys is None:
                return None
            fresh = KVCache()
            fresh.keys = layer.keys[..., : layer.offset, :]
            fresh.values = layer.values[..., : layer.offset, :]
            fresh.offset = layer.offset
            out.append(fresh)
        elif hasattr(layer, "left_padding") and hasattr(layer, "_idx") and getattr(layer, "keys", None) is not None:
            if layer.keys.shape[0] != 1 or int(mx.max(layer.left_padding).item()) != 0:
                return None
            fresh = KVCache()
            fresh.keys = layer.keys[..., : layer._idx, :]
            fresh.values = layer.values[..., : layer._idx, :]
            fresh.offset = int(layer._idx)
            out.append(fresh)
        else:
            return None
    return out


def _install_pool_capture_hook(engine) -> bool:
    """Hybrid models (recurrent layers) can reuse a cached prefix only at the exact length it
    was saved. Agent turns extend the previous *prompt* (the reply is re-rendered), so snapshot
    the cache when a lone request finishes prefilling its prompt and keep it as a pool anchor."""
    cls = type(engine.model)
    if getattr(cls, "_aqd_pool_capture", False):
        return True
    orig = cls.__call__

    def snap_at(cap, cache, target):
        try:
            snap = snapshot_batch_cache(cache)
            if snap is not None:
                engine.prefix_pool.store(cap["tokens"][:target], snap, anchor=True, group=cap["group"])
        except Exception as exc:
            log_mlx(f"prefix pool: prompt snapshot skipped: {exc}")

    def call(self, inputs, cache=None, *args, **kwargs):
        import mlx.core as mx

        cap = engine._pool_capture
        if cap is None or cache is None or inputs.ndim != 2 or inputs.shape[0] != 1:
            return orig(self, inputs, cache, *args, **kwargs)
        if len(engine.jobs) != 1:
            engine._pool_capture = None
            return orig(self, inputs, cache, *args, **kwargs)
        n = int(inputs.shape[1])
        targets = cap["targets"]
        while targets and targets[0] <= cap["count"]:
            targets.pop(0)
        # A snapshot point strictly inside this chunk: split the call there so the recurrent state exists at
        # exactly that length (hybrid entries are reusable only whole). Only prefill chunks reach this: the
        # last prompt token runs on its own, and its logits are never taken from a split chunk.
        if targets and n > 1 and cap["count"] < targets[0] < cap["count"] + n:
            k = targets[0] - cap["count"]
            out1 = orig(self, inputs[:, :k], cache, *args, **kwargs)
            cap["count"] += k
            snap_at(cap, cache, targets.pop(0))
            out2 = call(self, inputs[:, k:], cache, *args, **kwargs)
            return mx.concatenate([out1, out2], axis=1)
        out = orig(self, inputs, cache, *args, **kwargs)
        cap["count"] += n
        if targets and cap["count"] == targets[0]:
            snap_at(cap, cache, targets.pop(0))
        if not targets:
            engine._pool_capture = None
        return out

    cls.__call__ = call
    cls._aqd_pool_capture = True
    return True


class _SpecResponse:
    """Shaped like mlx-lm GenerationBatch.Response for the shared response handler."""

    def __init__(self, uid, token, finish_reason=None, prompt_cache=None, all_tokens=None):
        self.uid = uid
        self.token = token
        self.finish_reason = finish_reason
        self.prompt_cache = prompt_cache
        self.all_tokens = all_tokens

class GenerationCancelled(Exception):
    """In-flight generate or prefill was asked to stop."""

class SplitState:
    """Per-job KV for a physical split. One engine process serves many jobs."""

    __slots__ = ("caches", "prompt_tokens", "generated", "seq_len", "last_h", "block_states", "reply_split",
                 "mcache", "carry", "pend", "hist", "last_rows", "drafts", "sampler", "processors", "kv_len", "rounds",
                 "t_out", "wait")

    def __init__(self) -> None:
        self.caches = None
        self.prompt_tokens: list[int] = []
        self.generated: list[int] = []
        self.seq_len = 0
        self.last_h = None
        self.block_states = None
        self.reply_split = None
        self.mcache = None       # stage 1: MTP head KV cache (primed over the prompt)
        self.carry = None        # stage 1: post-norm hidden of the previous chunk's last row (prime pairing)
        self.pend = None         # stage 1: (post-norm hiddens, tokens) the next drafts start from
        self.hist: list[int] = []  # stage 1: prompt + emitted tokens (sampler context)
        self.last_rows = 0       # stage 0: rows in the last decode_rows call (rollback bound)
        self.drafts: list[int] = []  # stage 1: drafts sent with the last request
        self.sampler = None
        self.processors = None
        self.kv_len = 0          # stage 1: tokens whose KV both stages hold for good
        self.rounds = None       # stage 1: [rounds, drafts, accepted]
        self.t_out = None        # stage 1: when the last request was handed out
        self.wait = None         # stage 1: EMA (ms) of request -> next round (network + stage 0), per row count

class MlxEngine:
    def __init__(self) -> None:
        self.model = None
        self.tokenizer = None
        self.draft_model = None
        self.model_id = ""
        self.hidden_dim = 0
        self._model_hidden = 0
        self.n_layers = 0
        self.role = "full"
        self._config: dict = {}
        self._inkling = False
        self._inkling_blocks = None
        self._qwen4 = False
        self._gemma4 = False
        self._softcap = None
        # A first stage's token ids by the embedded hidden they belong to (id(h) -> (h, ids)): PLE layers read them,
        # and split rounds embed several jobs before running any layers.
        self._qwen4_ids: dict[int, tuple] = {}
        self.layer_start = 0
        self.kv_bits: int | None = None
        self.sessions: dict[str, dict] = {}
        self.split_jobs: dict[str, SplitState] = {}
        # stage 1: per-job tool-call splitter, kept apart from SplitState, which a round drops as it stops
        self.split_tools: dict[str, ToolCallSplit] = {}
        self.batch = None
        self.jobs: dict[int, dict] = {}
        self._tok_wrap = None
        self.generating = False
        self.stop_requested = False
        self.poll_control = None
        self._cancel_jobs: set[str] = set()
        self._cancel_reqs: set[int] = set()
        self._model_dir: Path | None = None
        self._chat_template_source = "chatml"
        self._stop_strings: tuple[str, ...] = ()
        self._eos_ids: set[int] = set()
        self.prefix_pool = PrefixPool()
        self.mtp = None
        self.spec: dict | None = None
        self._mtp_prime: dict | None = None
        self._mtp_last_h = None
        self._pool_capture: dict | None = None
        self._hybrid = False
        self._stop_token_seqs: list[list[int]] = []
        self.spec_stats = {"drafts": 0, "accepted": 0}

    def _new_detokenizer(self):
        """A fresh streaming detokenizer. mlx-lm <= 0.31 builds one from scratch on every
        TokenizerWrapper.detokenizer access (a 248K-entry token map for Qwen: ~85 ms per request); copy a
        prototype built once instead, as newer mlx-lm does internally."""
        import copy

        proto = getattr(self, "_detok_proto", None)
        if proto is None:
            proto = self._detok_proto = self._tok_wrap.detokenizer
        d = copy.copy(proto)
        d.reset()
        return d

    def _last_assistant_header_end(self, tokens: list[int]) -> int | None:
        """Index just past the last `<|im_start|>assistant\n` in tokens (chatml templates), else None."""
        hdr = getattr(self, "_assistant_header_ids", None)
        if hdr is None:
            hdr = []
            if self._chat_template_source == "chatml" or "<|im_start|>" in str(getattr(self._tok_wrap, "chat_template", "") or ""):
                try:
                    hdr = list(self._tok_wrap.encode("<|im_start|>assistant\n", add_special_tokens=False))
                except Exception:
                    hdr = []
            self._assistant_header_ids = hdr
        m = len(hdr)
        if not m:
            return None
        for i in range(len(tokens) - m, -1, -1):
            if tokens[i : i + m] == hdr:
                return i + m
        return None

    def _prefill_step(self) -> int:
        """AQD_PREFILL_STEP: tokens per prefill forward (per-model defaults in crates/profile/defaults.toml)."""
        return int(_setting("AQD_PREFILL_STEP"))

    def load(
        self,
        path: str,
        model_id: str | None,
        layer_start: int,
        layer_end: int,
        draft_path: str | None = None,
        kv_bits: int | None = None,
    ) -> dict:
        _install_mlx_quant_fix()
        from mlx_lm import load

        model_dir = Path(path)
        if model_dir.is_file():
            model_dir = model_dir.parent
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.role = str(config.get("aqd_role") or "full")
        self.layer_start = int(config.get("aqd_layer_start") or layer_start or 0)
        self._config = config
        self._inkling = config.get("model_type") == "inkling2_loop"
        if self._inkling:
            _install_inkling_global_layers(self.layer_start if self.role == "downstream" else 0)
        _set_shard_load_strict(self.role != "upstream")
        self.model, self.tokenizer = load(str(model_dir), tokenizer_config=_shard_tokenizer_config(config, self.role))
        self._qwen4 = _is_qwen4_exp(self.model)
        self._qwen4_ids = {}
        self._gemma4 = _is_gemma4(self.model)
        self._softcap = None
        if self._gemma4:
            from mlx_lm.models.gemma4_text.model import logit_softcap

            text = _transformer_trunk(self.model).config
            cap = text.final_logit_softcapping
            if cap:
                # Model.__call__'s own compiled softcap, so split logits match the whole model's bit for bit.
                self._softcap = lambda logits: logit_softcap(cap, logits)
        _promote_nested_args(self.model)
        if _install_glm4_moe_lite_decode_compile(self.model):
            log_mlx("glm4_moe_lite decode sections compiled")
        if self._inkling:
            what = _quantize_inkling_dense(self.model)
            if what:
                log_mlx(f"inkling2: {what}")
        for what in _install_inkling_fast_paths(self.model):
            log_mlx(f"inkling2: {what}")
        try:
            _q35_ok = _is_q35(self.model) and _q35() is not None
        except ImportError as exc:
            log_mlx(f"qwen3.5 fast paths: unsupported mlx-lm layout ({exc}); using stock paths")
            _q35_ok = False
        if _q35_ok:
            if _setting("AQD_QWEN_FUSE") not in ("0", "false", "no"):
                fused = _install_qwen35_fusions(self.model)
                if fused:
                    log_mlx(f"qwen3.5: fused {fused} projection groups")
            if _install_add_norm_decode(self.model):
                log_mlx("qwen3.5: fused residual add + RMSNorm for decode steps")
            if _setting("AQD_GDN_ROWS") not in ("0", "false", "no") and _install_gdn_rows_kernel():
                log_mlx("gated delta: 4-row recurrence kernel")
        if _fast_prefill_enabled():
            if _install_causal_string_mask():
                log_mlx("prefill: causal string mask for unpadded batch rows")
            if _setting("AQD_SSM_MASK_DROP") not in ("0", "false", "no") and _install_ssm_mask_drop():
                log_mlx("prefill: no recurrent-layer mask for unpadded single rows")
            if _install_mla_fast_prefill(self.model):
                log_mlx("prefill: fused MLA attention with bf16 K/V decompression")
        inner = _transformer_trunk(self.model)
        layers = getattr(inner, "layers", None)
        self.n_layers = len(layers) if layers is not None else _config_positive_int(
            config, "num_hidden_layers", "n_layers", "num_layers"
        )
        self.hidden_dim = _resolve_hidden_dim(config, self.model, inner)
        self._model_hidden = self.hidden_dim
        if self._inkling and self.role != "full":
            self.hidden_dim = self._inkling_handoff_width()
        self.model_id = model_id or str(config.get("model_id") or model_dir.name)
        self.kv_bits = int(kv_bits) if kv_bits else None
        self.draft_model = None
        if draft_path:
            draft_dir = Path(draft_path)
            if draft_dir.is_file():
                draft_dir = draft_dir.parent
            self.draft_model, _ = load(str(draft_dir))
            _promote_nested_args(self.draft_model)
        if layer_end not in (0, 2**32 - 1) and self.role == "full":
            # Logical range on a full package: drop unused layers after load.
            if layers is not None:
                keep = list(layers)[layer_start : layer_end + 1]
                inner.layers = keep
                self.n_layers = len(keep)
                self.role = "upstream" if layer_start == 0 else "downstream"
                self.layer_start = layer_start
        if self._gemma4 and self.role != "full":
            text = _transformer_trunk(self.model).config
            if text.hidden_size_per_layer_input or text.num_kv_shared_layers:
                # Per-layer inputs read every token id on every layer, and KV-shared layers read earlier layers'
                # caches: neither crosses a stage boundary (mlx_split.gemma4_cut_error refuses such splits).
                # Checked after the role is final, so a layer range on a full package is refused too.
                raise RuntimeError("gemma4 split: per-layer inputs and KV-shared layers can't be split across stages")
        if self._qwen4 and self.role != "full":
            # The hyper-connection streams cross the split: hc_count hidden states per token.
            self.hidden_dim = self._model_hidden * int(self._inner().hc)
        from mlx_lm.generate import BatchGenerator
        from mlx_lm.tokenizer_utils import TokenizerWrapper

        _install_batch_kv_extend_dtype_fix()

        self._model_dir = model_dir
        self._tok_wrap = (
            self.tokenizer
            if isinstance(self.tokenizer, TokenizerWrapper)
            else TokenizerWrapper(self.tokenizer)
        )
        self.tokenizer = self._tok_wrap
        self._install_chat_template(model_dir)
        eos = package_eos_token_ids(model_dir, self._tok_wrap)
        self._eos_ids = set(eos)
        try:
            self._tok_wrap.eos_token_ids = set(eos)
        except Exception:
            pass
        stop_tokens = [[t] for t in eos]
        stops = list(eos_stop_strings(self._tok_wrap, eos))
        if self._chat_template_source == "chatml":
            im_end = encode_stop_text(self._tok_wrap, CHATML_STOP)
            if im_end:
                stop_tokens.append(im_end)
            stops.append(CHATML_STOP)
        self._stop_strings = unique_stop_strings(stops)
        stop_tokens = unique_stop_sequences(stop_tokens)
        self.batch = BatchGenerator(
            self.model,
            max_tokens=2048,
            stop_tokens=stop_tokens or None,
            completion_batch_size=8,
            prefill_batch_size=8,
            prefill_step_size=self._prefill_step(),
        )
        self.jobs = {}
        self._stop_token_seqs = [list(seq) for seq in (stop_tokens or [])]
        self.mtp = None
        if _setting("AQD_MTP") not in ("0", "false", "no") and self.role == "full":
            try:
                self.mtp = load_mtp(self.model, model_dir)
            except Exception as exc:
                log_mlx(f"mtp: load failed: {exc}")
                self.mtp = None
            if self.mtp is not None and _install_mtp_prime_hook(self):
                log_mlx("mtp: self-speculative decoding enabled for single-stream decode")
            else:
                self.mtp = None
        self._split_mtp = None
        self._split_depth = 0
        self._split_rows = False
        if (self.role in ("upstream", "downstream") and not self._inkling
                and _setting("AQD_MTP") not in ("0", "false", "no")
                and _setting("AQD_SPLIT_MTP") not in ("0", "false", "no")):
            try:
                if (_is_q35(self.model) and _q35() is not None) or self._qwen4:
                    if self.role == "downstream":
                        # the package keeps mtp.safetensors at its root, next to the layer-slice folders
                        mdir = model_dir if (model_dir / MTP_FILE).exists() else model_dir.parent
                        self._split_mtp = load_mtp(self.model, mdir)
                        if self._split_mtp is not None:
                            want = _setting("AQD_SPLIT_MTP_DEPTH").strip().lower()
                            self._split_auto = want in ("", "auto")
                            self._split_depth = 2 if self._split_auto else max(1, min(int(want), 7))
                            self._split_kmax = max(1, min(int(_setting("AQD_SPLIT_MTP_MAX_DEPTH")), 7))
                            self._split_rows = True
                            _VERIFY_MAX_ROWS[0] = max(4, (self._split_kmax if self._split_auto else self._split_depth) + 1)
                            log_mlx(f"split: MTP across the pipe, "
                                    f"{'adaptive depth 1..' + str(self._split_kmax) if self._split_auto else str(self._split_depth)} drafts per round")
                    else:
                        self._split_rows = _install_qwen4_verify() if self._qwen4 else _install_gdn_verify()
                        _VERIFY_MAX_ROWS[0] = 8  # stage 0 serves whatever depth stage 1 drafts (up to 7)
                        if self._split_rows:
                            log_mlx("split: multi-row decode requests (MTP verify) supported")
            except Exception as exc:
                log_mlx(f"split: MTP unavailable: {exc}")
                self._split_mtp, self._split_depth = None, 0
        self._reply_opens_thinking = False
        if self._inkling:
            try:
                probe = self._messages_to_prompt(
                    [{"role": "user", "content": "hi"}],
                    enable_thinking=False,
                )
                self._reply_opens_thinking = prompt_has_open_inkling(probe) or prompt_has_open_think(probe)
            except Exception:
                self._reply_opens_thinking = False
        self.prefix_pool = PrefixPool(f"{self.model_id}|{path}|{self.role}|{self.layer_start}")
        self._hybrid = is_hybrid_cache(self._make_prompt_cache(None))
        if self._hybrid and self.prefix_pool.enabled and self.role == "full":
            if _install_pool_capture_hook(self):
                log_mlx("prefix pool: hybrid model, prompt-end snapshots enabled")
        self._prewarm_from_env()
        return {
            "model_id": self.model_id,
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "role": self.role,
        }

    def _prewarm_from_env(self) -> None:
        """Prefill fixed prompt heads (system prompt + tool definitions) into the prefix pool at
        startup, so the first real request already hits. AQD_PREWARM_FILE is a JSON list of
        {"messages": [...], "tools": [...]?, "enable_thinking": bool?, "chat_template_kwargs": {}?}.
        Rendered without the generation cue; the pool matches on the longest token prefix, so a
        few tokens of template seam at the end cost nothing."""
        path = os.environ.get("AQD_PREWARM_FILE")
        if not path or self.role != "full" or not self.prefix_pool.enabled:
            return
        try:
            items = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        except Exception as exc:
            log_mlx(f"prewarm: cannot read {path}: {exc}")
            return
        if isinstance(items, dict):
            items = [items]
        for index, item in enumerate(items):
            try:
                t0 = time.perf_counter()
                # Requests reach the engine through Rust serde_json (no preserve_order), so
                # object keys arrive sorted. Sort here too or the rendered tool block differs.
                raw_tools = item.get("tools")
                if raw_tools is not None:
                    raw_tools = json.loads(json.dumps(raw_tools, sort_keys=True))
                messages, tools, choice = prepare_tools_request(
                    item.get("messages") or [], raw_tools, None
                )
                tokens = self.tokenize_messages(
                    messages,
                    enable_thinking=bool(item.get("enable_thinking", False)),
                    tools=tools,
                    tool_choice=choice,
                    chat_template_kwargs=item.get("chat_template_kwargs"),
                    add_generation_prompt=False,
                )
                cached, keep = self.prefix_pool.lookup(tokens + [-1])
                if keep >= len(tokens):
                    log_mlx(f"prewarm {index}: {len(tokens)} tokens already cached")
                    continue
                cache = self._make_prompt_cache(self.kv_bits)
                import mlx.core as mx

                step = 2048
                for start in range(0, len(tokens), step):
                    self.model(mx.array([tokens[start : start + step]]), cache=cache)
                    mx.eval([layer.state for layer in cache])
                self.prefix_pool.store(tokens, cache)
                log_mlx(
                    f"prewarm {index}: {len(tokens)} tokens in {time.perf_counter() - t0:.1f}s"
                )
            except Exception as exc:
                log_mlx(f"prewarm {index} failed: {exc}")

    def _install_chat_template(self, model_dir: Path) -> None:
        tmpl = package_chat_template(model_dir, self._tok_wrap)
        if tmpl:
            self._chat_template_source = "package"
        else:
            tmpl = CHATML_TEMPLATE
            self._chat_template_source = "chatml"
        for obj in (self._tok_wrap, getattr(self._tok_wrap, "_tokenizer", None)):
            if obj is None:
                continue
            try:
                obj.chat_template = tmpl
            except Exception:
                pass
        if hasattr(self._tok_wrap, "has_chat_template"):
            self._tok_wrap.has_chat_template = True

    def _messages_to_prompt(
        self,
        messages: list[dict],
        enable_thinking: bool = False,
        tools=None,
        chat_template_kwargs: dict | None = None,
        tool_choice=None,
        add_generation_prompt: bool = True,
    ) -> str:
        normalized = normalize_messages(messages)
        apply = getattr(self.tokenizer, "apply_chat_template", None)
        if callable(apply) and (
            getattr(self.tokenizer, "chat_template", None)
            or self._chat_template_source == "package"
        ):
            thinking = bool(enable_thinking)
            extra = dict(chat_template_kwargs or {})
            extra.setdefault("enable_thinking", thinking)
            template_src = str(getattr(self._tok_wrap or self.tokenizer, "chat_template", None) or "")
            if (
                not thinking
                and INKLING_THINK_OPEN in template_src
                and INKLING_TEXT_OPEN in template_src
            ):
                # The template defaults to effort 0.9 when this is omitted, and it
                # ignores enable_thinking. none is the short scratchpad.
                extra.setdefault("reasoning_effort", "none")
            kwargs: dict = {
                "tokenize": False,
                "add_generation_prompt": bool(add_generation_prompt),
                # Qwen jinja treats *omitted* enable_thinking as on. Always pass
                # the bool so off prefills `<think></think>` like llama.cpp.
                "enable_thinking": thinking,
            }
            # Merge remaining template kwargs (reasoning_effort, thinking_budget, …).
            for key, value in extra.items():
                if key == "enable_thinking":
                    continue
                kwargs[key] = value
            if tools:
                kwargs["tools"] = tools
            if tool_choice is not None and tools:
                kwargs["tool_choice"] = tool_choice
            try:
                rendered = apply(normalized, **kwargs)
                if isinstance(rendered, str):
                    return rendered
            except TypeError:
                # Retry without tool_choice if the template rejects it.
                if "tool_choice" in kwargs:
                    kwargs.pop("tool_choice", None)
                    try:
                        rendered = apply(normalized, **kwargs)
                        if isinstance(rendered, str):
                            return rendered
                    except TypeError:
                        pass
                # Retry without tools if the template/binding rejects them.
                if "tools" in kwargs:
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    try:
                        rendered = apply(normalized, **kwargs)
                        if isinstance(rendered, str):
                            return rendered
                    except TypeError:
                        pass
                # Some tokenizers only accept nested chat_template_kwargs.
                flat_keys = [
                    k
                    for k in list(kwargs.keys())
                    if k
                    not in {
                        "tokenize",
                        "add_generation_prompt",
                        "tools",
                        "tool_choice",
                        "chat_template_kwargs",
                    }
                ]
                nested = {k: kwargs.pop(k) for k in flat_keys}
                nested.setdefault("enable_thinking", thinking)
                kwargs["chat_template_kwargs"] = nested
                if tools:
                    kwargs["tools"] = tools
                if tool_choice is not None and tools:
                    kwargs["tool_choice"] = tool_choice
                try:
                    rendered = apply(normalized, **kwargs)
                    if isinstance(rendered, str):
                        return rendered
                except TypeError:
                    kwargs.pop("chat_template_kwargs", None)
                    kwargs.pop("tools", None)
                    kwargs.pop("tool_choice", None)
                    rendered = apply(
                        normalized,
                        tokenize=False,
                        add_generation_prompt=bool(add_generation_prompt),
                    )
                    if isinstance(rendered, str):
                        return rendered
            except Exception:
                pass
        return render_chatml(normalized, add_generation_prompt=bool(add_generation_prompt))

    def tokenize_messages(
        self,
        messages: list[dict],
        enable_thinking: bool = False,
        tools=None,
        chat_template_kwargs: dict | None = None,
        tool_choice=None,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        return self._encode_prompt(
            self._messages_to_prompt(
                messages,
                enable_thinking,
                tools=tools,
                chat_template_kwargs=chat_template_kwargs,
                tool_choice=tool_choice,
                add_generation_prompt=add_generation_prompt,
            )
        )

    def _tool_split(self, tools, tool_choice=None) -> ToolCallSplit:
        active = tools_are_active(tools, tool_choice)
        start, end, parser = resolve_tool_bounds(self.tokenizer, active)
        return ToolCallSplit(
            start=start,
            end=end,
            parser=parser,
            tools=tools,
            enabled=active,
        )

    def _prepare_chat(
        self,
        messages: list[dict],
        tools=None,
        tool_choice=None,
    ) -> tuple[list[dict], list | None, object]:
        return prepare_tools_request(messages, tools, tool_choice)

    def _encode_prompt(self, prompt: str) -> list[int]:
        encode = getattr(self.tokenizer, "encode", None)
        if encode is None:
            return []
        try:
            encoded = encode(prompt, add_special_tokens=False)
        except TypeError:
            encoded = encode(prompt)
        if hasattr(encoded, "ids"):
            return list(encoded.ids)
        return list(encoded)

    def _inner(self):
        return _transformer_trunk(self.model)

    def _new_cache(self):
        """Layer KV slots for a physical split. Same constructor as local generate."""
        return self._make_prompt_cache(self.kv_bits)

    def _split_state(self, job_id: str | None, *, reset: bool = False) -> SplitState:
        key = split_job_key(job_id)
        if reset or key not in self.split_jobs:
            while len(self.split_jobs) >= MAX_SPLIT_JOBS and key not in self.split_jobs:
                oldest = next(iter(self.split_jobs))
                self.split_jobs.pop(oldest, None)
            self.split_jobs[key] = SplitState()
        return self.split_jobs[key]

    def _drop_split_state(self, job_id: str | None) -> None:
        self.split_jobs.pop(split_job_key(job_id), None)

    def _service_control(self) -> None:
        poll = self.poll_control
        if poll is not None:
            poll()

    def _remember_cancel(self, job_id: str | None, req_id: int | None) -> None:
        if job_id:
            self._cancel_jobs.add(str(job_id))
        if req_id is not None:
            try:
                self._cancel_reqs.add(int(req_id))
            except (TypeError, ValueError):
                pass

    def _clear_cancel(self, job_id: str | None, req_id: int | None) -> None:
        if job_id:
            self._cancel_jobs.discard(str(job_id))
        if req_id is not None:
            try:
                self._cancel_reqs.discard(int(req_id))
            except (TypeError, ValueError):
                pass

    def _cancel_requested(self, job_id: str | None, req_id: int | None) -> bool:
        if job_id and str(job_id) in self._cancel_jobs:
            return True
        if req_id is None:
            return False
        try:
            return int(req_id) in self._cancel_reqs
        except (TypeError, ValueError):
            return False

    def _abort_if_cancelled(self, job_id: str | None, req_id: int | None) -> None:
        self._service_control()
        if self.stop_requested or self._cancel_requested(job_id, req_id):
            self._clear_cancel(job_id, req_id)
            raise GenerationCancelled()

    def _attention_mask(self, h, cache):
        """The mask the model's own forward builds: from its first layer's cache, as an array where the model asks
        for one (GLM's MLA attention adds the mask to its scores, so the string "causal" fails there)."""
        try:
            create_attention_mask = _lm_sym("create_attention_mask")

            first = cache[0] if isinstance(cache, (list, tuple)) and cache else cache
            as_array = type(self._inner()).__module__.startswith(_MASK_ARRAY_MODULES)
            return create_attention_mask(h, first, return_array=as_array)
        except Exception:
            return None

    def _language(self):
        model = self.model
        inner = getattr(model, "model", None)
        language = getattr(inner, "language_model", None)
        if language is not None:
            return language
        return self._inner()

    def _inkling_handoff_width(self) -> int:
        from mlx_split import bank_block_count, inkling_geometry

        hidden = int(self._model_hidden or self.hidden_dim or 0)
        geometry = inkling_geometry(self._config)
        if geometry is None or hidden <= 0:
            return hidden
        core_start, core_end, block = geometry
        if self.role == "downstream":
            boundary = int(self.layer_start)
        else:
            boundary = int(self._config.get("aqd_layer_end") or 0) + 1
        return hidden * (1 + bank_block_count(boundary, core_start, core_end, block))

    def _embed(self, token_ids):
        import mlx.core as mx

        tokens = mx.array(token_ids)[None]
        if self._inkling and self.role != "full":
            embed = getattr(self._language(), "embed", None)
            if callable(embed):
                return embed(tokens)
        if self._qwen4 and self.role != "full":
            # As Qwen4ExpModel.__call__: every hyper-connection stream starts as the embedding.
            inner = self._inner()
            h = mx.tile(inner.embed_tokens(tokens), (1, 1, inner.hc))
            while len(self._qwen4_ids) >= 4 * MAX_SPLIT_JOBS:
                self._qwen4_ids.pop(next(iter(self._qwen4_ids)))
            self._qwen4_ids[id(h)] = (h, tokens)
            return h
        inner = self._inner()
        if self._gemma4 and self.role != "full":
            # As Gemma4TextModel.__call__: the embedding times sqrt(hidden_size).
            return inner.embed_tokens(tokens) * inner.embed_scale
        if hasattr(inner, "embed_tokens"):
            return inner.embed_tokens(tokens)
        if hasattr(inner, "tok_embeddings"):
            return inner.tok_embeddings(tokens)
        raise RuntimeError("model has no embedding layer")

    def _run_layers(self, h, cache):
        import mlx.core as mx

        if self._inkling and self.role != "full":
            return self._run_inkling_shard(h, cache)
        if self._qwen4 and self.role != "full":
            return self._run_qwen4_shard(h, cache)
        if self._gemma4 and self.role != "full":
            return self._run_gemma4_shard(h, cache)
        layers = self._inner().layers
        kinds = [getattr(layer, "is_linear", None) for layer in layers]
        if cache is not None and any(k is True for k in kinds) and any(k is False for k in kinds):
            # hybrid (qwen3_5): per-kind masks from one cache of each kind, as the full model's forward builds them
            fa_mask = _lm_sym("create_attention_mask")(h, cache[kinds.index(False)])
            ssm_c = cache[kinds.index(True)]  # mlx-lm create_ssm_mask
            ssm_mask = ssm_c.make_mask(h.shape[1]) if ssm_c and hasattr(ssm_c, "make_mask") else None
            add_norm = _ADD_NORM[0]
            if (add_norm is not None and h.ndim == 3 and h.shape[1] <= _DECODE_ROWS and h.dtype == mx.bfloat16
                    and _add_norm_width_ok(h.shape[-1]) and _setting("AQD_SPLIT_FUSED") not in ("0", "false", "no")):
                # decode / verify rows: the single-node decode loop (fused residual add + RMSNorm, bit-identical;
                # verify rows submit every _SPEC_PIPELINE[0] layers so the GPU starts while the rest is built).
                # A final stage also returns the post-norm hidden from the last fused add (see _split_post_norm).
                final_norm = getattr(self._inner(), "norm", None) if self.role == "downstream" else None
                every = _SPEC_PIPELINE[0] if _SPEC_VERIFY[0] else 0
                n = layers[0].input_layernorm(h)
                post = None
                for i, (L, c) in enumerate(zip(layers, cache)):
                    r = L.linear_attn(n, ssm_mask, c) if L.is_linear else L.self_attn(n, fa_mask, c)
                    h, n = add_norm(h, r, L.post_attention_layernorm)
                    if i + 1 < len(layers):
                        h, n = add_norm(h, L.mlp(n), layers[i + 1].input_layernorm)
                    elif final_norm is not None:
                        h, post = add_norm(h, L.mlp(n), final_norm)
                    else:
                        h = h + L.mlp(n)
                    if every and i + 1 < len(layers) and i % every == every - 1:
                        mx.async_eval(h, n)
                self._split_post = (h, post) if post is not None else None
                return h
            for layer, slot, linear in zip(layers, cache, kinds):
                h = layer(h, mask=ssm_mask if linear else fa_mask, cache=slot)
            return h
        mask = self._attention_mask(h, cache)
        for i, layer in enumerate(layers):
            slot = cache[i] if cache is not None else None
            try:
                h = layer(h, mask=mask, cache=slot)
            except TypeError:
                try:
                    h = layer(h, mask, slot)
                except TypeError:
                    h = layer(h)
        return h

    def _split_batch_ok_static(self) -> bool:
        return (_setting("AQD_SPLIT_BATCH") not in ("0", "false", "no") and not self._inkling
                and _ADD_NORM[0] is not None)

    def _split_batch_ok(self, asks: list) -> bool:
        """Stacked split rows need the qwen3_5 hybrid decode path (fused projections, GDN verify kernels, fused
        residual + norm, MoE glue) on every layer, and per-job caches in the state a verify step expects."""
        if _setting("AQD_SPLIT_BATCH") in ("0", "false", "no"):
            return False
        if _setting("AQD_SPLIT_FUSED") in ("0", "false", "no") or os.environ.get("AQD_SPLIT_STUB"):
            return False
        if self._inkling or _ADD_NORM[0] is None or _GDN_DECODE[0] is None or _GDN_SNAPSHOT[0] is None:
            return False
        if len({a[0] for a in asks}) != 1:
            return False
        ok = getattr(self, "_split_batch_layers", None)
        if ok is None:
            dk = _GDN_DECODE[0]
            layers = self._inner().layers
            ok = bool(layers) and _add_norm_width_ok(self._model_hidden) and any(
                getattr(L, "is_linear", None) is True for L in layers) and any(
                getattr(L, "is_linear", None) is False for L in layers)
            for L in layers if ok else ():
                if L.is_linear:
                    G = L.linear_attn
                    ok = ("_aqd_qkvz" in G and "_aqd_ba" in G and G.sharding_group is None and bool(dk[0](G)))
                else:
                    ok = "_aqd_qkv" in L.self_attn
                sw = getattr(L.mlp, "switch_mlp", None)
                ok = ok and (sw is None or ("_aqd_gu" in sw and "_aqd_gates" in L.mlp))
                if not ok:
                    break
            self._split_batch_layers = ok
            log_mlx(f"split: stacked rows across jobs {'on' if ok else 'off (layers lack the fused decode path)'}")
        if not ok:
            return False
        import mlx.core as mx

        for _, h, caches in asks:
            if h.dtype != mx.bfloat16 or h.ndim != 3 or h.shape[0] != 1 or not 2 <= h.shape[1] <= _DECODE_ROWS:
                return False
            if caches is None:
                return False
        return True

    def _run_layers_multi(self, hs: list, caches_list: list):
        """Several jobs' verify rows (2+ each) through this stage's layers as one stack: the projections, MoE and the
        fused residual + norm run once over all rows (weights read once; the same matrix-vector kernels and per-row
        arithmetic as one job alone, so bit-identical), while the GDN recurrence, attention and caches stay per job.
        Not for 1-row jobs: mlx computes a lone row with a different kernel (qmv_fast vs qmv_wide), so _split_groups
        runs those alone.
        Mirrors _run_layers' fused loop with the GDN verify path and attn_call. Returns per-job hiddens and, on the
        final stage, per-job post-norm hiddens (else Nones)."""
        import mlx.core as mx

        create_attention_mask = _lm_sym("create_attention_mask")
        sdpa = _q35().sdpa
        dk, snap, add_norm = _GDN_DECODE[0], _GDN_SNAPSHOT[0], _ADD_NORM[0]
        layers = self._inner().layers
        if add_norm is None or int(hs[0].shape[-1]) // 4 > 1024:  # the fused kernel's one-threadgroup limit (D <= 4096)
            def add_norm(x, r, norm):
                y = x + r
                return y, norm(y)
        kinds = [L.is_linear for L in layers]
        fa_i, ssm_i = kinds.index(False), kinds.index(True)
        sizes = [int(h.shape[1]) for h in hs]
        offs = list(itertools.accumulate([0] + sizes[:-1]))
        M = sum(sizes)
        fa_masks = [create_attention_mask(h, c[fa_i]) for h, c in zip(hs, caches_list)]
        ssm_masks = [c[ssm_i].make_mask(n) if c[ssm_i] is not None and hasattr(c[ssm_i], "make_mask") else None
                     for n, c in zip(sizes, caches_list)]
        final_norm = getattr(self._inner(), "norm", None) if self.role == "downstream" else None
        every = _SPEC_PIPELINE[0]

        def gdn(G, n, i):
            qkvz, ba = G._aqd_qkvz(n), G._aqd_ba(n)
            outs = []
            for a, S, caches, mask in zip(offs, sizes, caches_list, ssm_masks):
                c = caches[i]
                if c[0] is None or c[1] is None or c.lengths is not None:
                    raise RuntimeError("stacked split rows: GDN cache not in decode state")
                qkvz_j, ba_j = qkvz[:, a : a + S], ba[:, a : a + S]
                q, k, v, g, beta, window = dk[1](G, qkvz_j, ba_j, c[0])
                c[0] = window[:, S:]
                o, state, snaps = snap(q, k, v, g, beta, c[1])
                c[1] = state
                c.rollback = [(window[:, j + 1 : j + 4], snaps[j]) for j in range(S - 1)]
                c.advance(S)
                outs.append(dk[2](G, o, qkvz_j).reshape(1, S, -1))
            return G.out_proj(mx.concatenate(outs, axis=1))

        def attn(A, n, i):
            proj = A._aqd_qkv(n)
            outs = []
            for a, S, caches, mask in zip(offs, sizes, caches_list, fa_masks):
                cache = caches[i]
                q_proj_output, keys, values = mx.split(proj[:, a : a + S], A._aqd_qkv_split, axis=-1)
                queries, gate = mx.split(q_proj_output.reshape(1, S, A.num_attention_heads, -1), 2, axis=-1)
                gate = gate.reshape(1, S, -1)
                queries = A.q_norm(queries).transpose(0, 2, 1, 3)
                keys = A.k_norm(keys.reshape(1, S, A.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
                values = values.reshape(1, S, A.num_key_value_heads, -1).transpose(0, 2, 1, 3)
                queries = A.rope(queries, offset=cache.offset)
                keys = A.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
                output = sdpa(queries, keys, values, cache=cache, scale=A.scale, mask=mask)
                output = output.transpose(0, 2, 1, 3).reshape(1, S, -1)
                outs.append(output * mx.sigmoid(gate))
            return A.o_proj(mx.concatenate(outs, axis=1))

        def mlp(L, n):  # (M, 1, D): the MoE's several-rows decode path, as each job's (1, S, D) takes alone
            return L.mlp(n.reshape(M, 1, -1)).reshape(1, M, -1)

        _install_rows_qmm()
        _SPEC_VERIFY[0], _NO_SORT[0], _MULTI_ROWS[0] = True, True, bool(_rows_selftest().get("split_ok"))
        try:
            h = mx.concatenate(hs, axis=1)
            n = layers[0].input_layernorm(h)
            post = None
            for i, L in enumerate(layers):
                r = gdn(L.linear_attn, n, i) if L.is_linear else attn(L.self_attn, n, i)
                h, n = add_norm(h, r, L.post_attention_layernorm)
                if i + 1 < len(layers):
                    h, n = add_norm(h, mlp(L, n), layers[i + 1].input_layernorm)
                elif final_norm is not None:
                    h, post = add_norm(h, mlp(L, n), final_norm)
                else:
                    h = h + mlp(L, n)
                if every and i + 1 < len(layers) and i % every == every - 1:
                    mx.async_eval(h, n)
        finally:
            _SPEC_VERIFY[0], _NO_SORT[0], _MULTI_ROWS[0] = False, False, False
        split = lambda x: [x[:, a : a + S] for a, S in zip(offs, sizes)]
        return split(h), (split(post) if post is not None else [None] * len(hs))

    def _run_qwen4_shard(self, h, cache):
        """This stage's layers of a hyper-connection model (qwen4_exp), as Qwen4ExpModel.__call__ runs them.

        h is hc_count streams wide: the first stage tiled the embedding (_embed), the last merges the streams
        (_logits_from_hidden). Each layer kind takes its mask from its first layer's cache, and PLE layers read the
        token ids, so the splitter keeps them on the first stage (mlx_split.qwen4_cut_error)."""
        layers = self._inner().layers
        _, ids = self._qwen4_ids.pop(id(h), (None, None))
        if ids is None and any(layer.ple is not None for layer in layers):
            raise RuntimeError("qwen4 split: a PLE layer needs the token ids, which only the first stage has")
        cache = cache if cache is not None else [None] * len(layers)
        kinds = [layer.layer_type for layer in layers]
        attn_cache = cache[kinds.index("full_attention")]
        mask = _lm_sym("create_attention_mask")(h, cache=attn_cache[0] if attn_cache is not None else None)
        conv_mask = _lm_sym("create_ssm_mask")(h, cache=cache[kinds.index("linear_attention")])
        for layer, slot in zip(layers, cache, strict=True):
            h = layer(h, mask=mask, conv_mask=conv_mask, cache=slot, ids=ids)
        return h

    def _run_gemma4_shard(self, h, cache):
        """This stage's layers of a Gemma 4 model, as Gemma4TextModel.__call__ runs them: a mask per layer kind
        (sliding window or full) from the stage's own caches, and each layer's (kvs, offset) passed on to the layer
        that shares it (always itself here: the load refuses KV-shared layers on a split). The stage's layer_types are
        cut to its layers by the splitter, so each layer keeps its kind and shapes. Returns the pre-norm hidden."""
        inner = self._inner()
        layers = inner.layers
        cache = list(cache) if cache is not None else []
        cache = cache + [None] * (len(layers) - len(cache))
        masks = inner._make_masks(h, cache)
        intermediates = [(None, None)] * len(layers)
        for idx, (layer, slot, mask, prev_idx) in enumerate(zip(layers, cache, masks, inner.previous_kvs)):
            kvs, offset = intermediates[prev_idx]
            h, kvs, offset = layer(h, mask, slot, per_layer_input=None, shared_kv=kvs, offset=offset)
            intermediates[idx] = (kvs, offset)
        return h

    def _inkling_conv_mask(self, cache, n_tokens: int):
        if not cache:
            return None
        try:
            return cache[0][1].make_mask(n_tokens)
        except Exception:
            return None

    def _walk_inkling(self, layers, hidden, block_states, caches, conv_mask, bank):
        language = self._language()
        pending = iter(caches)
        for index, layer in enumerate(layers):
            messages = None
            if bank is not None and hasattr(language, "message_input"):
                messages = language.message_input(bank, index)
            hidden, block_states = layer(
                hidden,
                block_states,
                cache=next(pending),
                conv_mask=conv_mask,
                messages=messages,
            )
        return hidden, block_states

    def _run_inkling_shard(self, h, cache):
        import mlx.core as mx
        from mlx_lm.models.inkling2.layers import unweighted_rms_norm

        language = self._language()
        args = language.args
        loop = getattr(args, "loop_config", None) or {}
        core_start = int(loop.get("core_start", 0))
        core_end = int(loop.get("core_end", 0))
        passes = int(loop.get("num_passes", 1))
        hidden_size = int(args.hidden_size)
        start = int(self.layer_start)
        end = int(self._config.get("aqd_layer_end", start)) + 1
        conv_mask = self._inkling_conv_mask(cache, int(h.shape[-2] if h.ndim >= 2 else 1))

        if self.role == "downstream":
            hidden, blocks = _unpack_bank(h, hidden_size)
            # Back to the activation dtype. The final norm's weight carries it; the embedding's may be a quantized
            # uint32 table.
            weight = getattr(getattr(language, "norm", None), "weight", None)
            if weight is not None:
                hidden = hidden.astype(weight.dtype)
            if start <= core_start and end >= core_end and loop:
                hidden, blocks = self._run_imported_loop(
                    language, hidden, blocks, cache, conv_mask, core_start, core_end, passes
                )
            else:
                hidden, blocks = self._walk_inkling(
                    language.layers, hidden, blocks, cache, conv_mask, None
                )
            self._inkling_blocks = blocks
            return hidden

        if start == 0 and loop and end >= core_end and core_end <= len(language.layers):
            hidden, blocks = language._run_loop(h, cache, conv_mask)
        else:
            hidden, blocks = self._walk_inkling(language.layers, h, None, cache, conv_mask, None)
        self._inkling_blocks = blocks
        packed = _pack_bank(hidden, blocks)
        mx.eval(packed)
        return packed

    def _run_imported_loop(
        self, language, hidden, block_states, cache, conv_mask, core_start, core_end, passes
    ):
        from mlx_lm.models.inkling2.layers import unweighted_rms_norm

        n_core = core_end - core_start
        core_layers = list(language.layers[:n_core])
        coda_layers = list(language.layers[n_core:])
        pending = list(cache or [])
        used = 0
        prelude_hidden = hidden
        prelude_blocks = block_states
        prelude_n = 0 if block_states is None else int(block_states.shape[0])
        for loop_pass in range(passes):
            bank = None
            if loop_pass > 0 and block_states is not None:
                import mlx.core as mx

                bank = (
                    block_states[prelude_n + 1 :],
                    unweighted_rms_norm(hidden.astype(mx.float32)),
                )
                hidden, block_states = prelude_hidden, prelude_blocks
            take = pending[used : used + len(core_layers)]
            used += len(core_layers)
            hidden, block_states = self._walk_inkling(
                core_layers, hidden, block_states, take, conv_mask, bank
            )
        if coda_layers:
            hidden, block_states = self._walk_inkling(
                coda_layers, hidden, block_states, pending[used:], conv_mask, None
            )
        return hidden, block_states

    def _inkling_logits(self, h):
        import mlx.core as mx
        from mlx_lm.models.inkling2.layers import unweighted_rms_norm

        language = self._language()
        blocks = self._inkling_blocks
        normed = unweighted_rms_norm(h.astype(mx.float32))
        mixed = language.final_input(blocks, normed)[..., 0, :]
        # TextModel.__call__ casts the final norm back to the activation dtype (the norm weight's) before the head.
        mixed = language.norm(mixed).astype(language.norm.weight.dtype)
        logits = self.model.lm_head(mixed)
        softcap = float(getattr(language.args, "final_logit_softcapping", 0) or 0)
        logits = logits.astype(mx.float32)
        if softcap:
            logits = mx.tanh(logits / softcap) * softcap
        vocab = int(getattr(language.args, "unpadded_vocab_size", 0) or 0)
        if vocab > 0:
            logits = logits[..., :vocab]
        return logits

    def _logits_from_hidden(self, h):
        if self._inkling and self.role == "downstream":
            return self._inkling_logits(h)
        inner = self._inner()
        if self._qwen4 and self.role != "full":
            h = inner.hyper_connection_mixer(h)  # merges the streams; the model has no final norm
        if hasattr(inner, "norm"):
            h = inner.norm(h)
        if hasattr(self.model, "lm_head") and self.model.lm_head is not None:
            return self._capped(self.model.lm_head(h))
        embed = getattr(inner, "embed_tokens", None)
        if embed is not None and hasattr(embed, "as_linear"):
            return self._capped(embed.as_linear(h))
        raise RuntimeError("model has no lm_head")

    def _capped(self, logits):
        """Gemma's final logit softcap, which Model.__call__ applies after the head; other models' logits as they are."""
        return self._softcap(logits) if self._softcap is not None else logits

    def _make_prompt_cache(self, kv_bits: int | None):
        bits = kv_bits if kv_bits is not None else self.kv_bits
        try:
            from mlx_lm.models.cache import make_prompt_cache
        except ImportError:
            return self._legacy_kv_caches()
        try:
            if bits:
                return make_prompt_cache(self.model, kv_bits=int(bits))
            return make_prompt_cache(self.model)
        except TypeError:
            return make_prompt_cache(self.model)

    def _legacy_kv_caches(self):
        import mlx.core as mx

        try:
            from mlx_lm.models.cache import KVCache
        except ImportError:
            from mlx_lm.models.base import KVCache

        caches = []
        for layer in self._inner().layers:
            attn = getattr(layer, "self_attn", None) or getattr(layer, "attention", None)
            n_kv = getattr(attn, "n_kv_heads", None) or getattr(attn, "num_key_value_heads", 1)
            head_dim = getattr(attn, "head_dim", None) or (
                self.hidden_dim // max(int(n_kv), 1)
            )
            try:
                caches.append(KVCache())
            except TypeError:
                caches.append(KVCache(int(n_kv), int(head_dim)))
        mx.eval(mx.array(0))
        return caches

    def _extract_batch_cache(self, uid: int):
        """Copy this sequence's KV out of the batch before it is dropped.

        The cache object passed into insert is never filled. The batch merges
        it and only returns the filled copy when it stops on its own. A stop
        we notice in the text has to be copied first.
        """
        batch = self.batch
        if batch is None:
            return None, None
        try:
            found = batch.extract_cache([uid])
        except Exception:
            return None, None
        if not isinstance(found, dict):
            return None, None
        return unpacked_prompt_cache(found.get(uid))

    def _adopt_token_prefix(self, session_id: str | None, cache, tokens: list[int], keep: int):
        if session_id:
            self.sessions[session_id] = {
                "cache": cache,
                "tokens": list(tokens[:keep]),
            }
        log_mlx(f"prefill reused {keep} of {len(tokens)} tokens")
        return cache, list(tokens[keep:])

    def _session_prompt(
        self,
        session_id: str | None,
        tokens: list[int],
        kv_bits: int | None,
        cache_kv_b64: str | None = None,
        restore_tokens: list[int] | None = None,
    ):
        # The live cache is already in this process. Reuse it when the new
        # prompt extends those tokens, and decode a snapshot only on a miss.
        slot = self.sessions.get(session_id) if session_id else None
        live = slot.get("cache") if slot else None
        live_tokens = slot.get("tokens") if slot else None
        if (
            live is not None
            and live_tokens
            and tokens[: len(live_tokens)] == [int(token) for token in live_tokens]
            and len(tokens) >= len(live_tokens)
        ):
            if cache_holds(live, len(live_tokens)):
                return live, list(tokens[len(live_tokens) :])
            log_mlx(
                f"session cache holds {prompt_cache_sizes(live)[:1]} of {len(live_tokens)} tokens; "
                "full prefill"
            )
            self.sessions.pop(session_id, None)
        restore = cache_from_b64(cache_kv_b64, kv_bits) if cache_kv_b64 and restore_tokens else None
        if (
            restore is not None
            and restore_tokens
            and tokens[: len(restore_tokens)] == [int(token) for token in restore_tokens]
            and len(tokens) >= len(restore_tokens)
            and cache_holds(restore, len(restore_tokens))
        ):
            if session_id:
                self.sessions[session_id] = {
                    "cache": restore,
                    "tokens": [int(token) for token in restore_tokens],
                }
            return restore, list(tokens[len(restore_tokens) :])
        if self.role == "full" and not self.split_jobs:
            pooled_cache, keep = self.prefix_pool.lookup(tokens)
            if pooled_cache is not None and keep > 0:
                log_mlx(f"prefix pool hit {keep}/{len(tokens)}")
                return self._adopt_token_prefix(session_id, pooled_cache, tokens, keep)
        if not session_id:
            return self._make_prompt_cache(kv_bits), tokens
        cache = self._make_prompt_cache(kv_bits)
        self.sessions[session_id] = {"cache": cache, "tokens": []}
        return cache, tokens

    def generate(
        self,
        messages: list[dict],
        max_tokens: int,
        sampling: dict,
        req_id: int,
        enable_thinking: bool = False,
        session_id: str | None = None,
        kv_bits: int | None = None,
        tools=None,
        tool_choice=None,
        extract_reasoning: bool = True,
        chat_template_kwargs: dict | None = None,
        cache_kv_b64: str | None = None,
        cache_tokens: list[int] | None = None,
        export_cache: bool = False,
        job_id: str | None = None,
    ) -> None:
        self.generating = True
        try:
            self._generate_inner(
                messages,
                max_tokens,
                sampling,
                req_id,
                enable_thinking,
                session_id,
                kv_bits,
                tools,
                tool_choice,
                extract_reasoning,
                chat_template_kwargs,
                cache_kv_b64,
                cache_tokens,
                export_cache,
                job_id,
            )
        finally:
            self.generating = False

    def _generate_inner(
        self,
        messages: list[dict],
        max_tokens: int,
        sampling: dict,
        req_id: int,
        enable_thinking: bool,
        session_id: str | None,
        kv_bits: int | None,
        tools,
        tool_choice,
        extract_reasoning: bool,
        chat_template_kwargs: dict | None,
        cache_kv_b64: str | None,
        cache_tokens: list[int] | None,
        export_cache: bool,
        job_id: str | None,
    ) -> None:
        from mlx_lm import stream_generate

        apply_sampling_seed(sampling)
        messages, active_tools, choice_wire = self._prepare_chat(
            messages, tools, tool_choice
        )
        prompt = self._messages_to_prompt(
            messages,
            enable_thinking,
            tools=active_tools,
            chat_template_kwargs=chat_template_kwargs,
            tool_choice=choice_wire,
        )
        tokens = self._encode_prompt(prompt)
        cache, prompt_tokens = self._session_prompt(
            session_id,
            tokens,
            kv_bits,
            cache_kv_b64=cache_kv_b64,
            restore_tokens=cache_tokens,
        )
        kwargs: dict = {"max_tokens": max_tokens, "prompt_cache": cache}
        bits = kv_bits if kv_bits is not None else self.kv_bits
        # A quantized cache stores k_pe as a list of packed tensors. This model's
        # attention calls swapaxes on that tensor, so quantizing mid-prefill
        # crashes once the resident prompt passes quantized_kv_start.
        if bits:
            kwargs["kv_bits"] = int(bits)
            kwargs["quantized_kv_start"] = 5000
        if self.draft_model is not None:
            kwargs["draft_model"] = self.draft_model
        sampler, processors = build_sampler_and_processors(sampling)
        if sampler is not None:
            kwargs["sampler"] = sampler
        if processors is not None:
            kwargs["logits_processors"] = processors
        prompt_total = len(tokens)
        prefilled = max(prompt_total - len(prompt_tokens), 0)
        note_progress("prefill", prefilled, prompt_total)
        emit({
            "id": req_id,
            "event": "prefill",
            "tokens_prefilled": prefilled,
            "prompt_tokens_total": prompt_total,
        })

        def on_prefill(done: int, total: int) -> None:
            self._abort_if_cancelled(job_id, req_id)
            done_n = int(done)
            total_n = prompt_total
            note_progress("prefill", done_n, total_n)
            emit({
                "id": req_id,
                "event": "prefill",
                "tokens_prefilled": done_n,
                "prompt_tokens_total": total_n,
            })

        if self.draft_model is None:
            kwargs["prompt_progress_callback"] = on_prefill
        splitter = ThinkSplit.from_prompt(prompt) if extract_reasoning else None
        tool_split = self._tool_split(active_tools, choice_wire)
        accum = {"content": [], "reasoning": [], "tool_calls": []}
        generated: list[int] = []
        tokens_sampled = 0
        pending_stop = ""
        prompt_arg = prompt_tokens if (session_id or cache_kv_b64 or cache_tokens) else prompt
        # Token-id suffix when restoring/continuing a session.
        if isinstance(prompt_arg, list):
            prompt_arg = prompt_tokens
        try:
            self._abort_if_cancelled(job_id, req_id)
            for response in stream_generate(self.model, self.tokenizer, prompt_arg, **kwargs):
                self._abort_if_cancelled(job_id, req_id)
                token_id = getattr(response, "token", None)
                if token_id is not None:
                    try:
                        token_id = int(token_id)
                        if token_id in self._eos_ids:
                            break
                        generated.append(token_id)
                        tokens_sampled += 1
                    except (TypeError, ValueError):
                        token_id = None
                elif getattr(response, "finish_reason", None) == "stop":
                    break
                else:
                    tokens_sampled += 1
                note_progress("decode", prompt_total, prompt_total, tokens_sampled)
                text = getattr(response, "text", None) or ""
                text, pending_stop, hit_stop = clip_stop_stream(
                    text, pending_stop, self._stop_strings
                )
                if text:
                    pieces = (
                        splitter.feed(text)
                        if splitter is not None
                        else [("content", text)]
                    )
                    emit_generation_pieces(
                        pieces,
                        tool_split,
                        req_id,
                        extract_reasoning,
                        accum,
                    )
                if hit_stop:
                    break
        except GenerationCancelled:
            emit({"id": req_id, "ok": False, "error": "job cancelled"})
            return
        except Exception as exc:
            if is_memory_error(exc):
                log_mlx(f"out of memory: {exc}")
                clear_metal_cache()
            emit({"id": req_id, "ok": False, "error": str(exc), "trace": traceback.format_exc()})
            return
        finally:
            note_progress("idle")
        if splitter is not None:
            emit_generation_pieces(
                splitter.flush(), tool_split, req_id, extract_reasoning, accum
            )
        emit_generation_pieces(
            [], tool_split, req_id, extract_reasoning, accum, flush_tools=True
        )
        final_tokens = tokens + generated
        if session_id:
            prefix_len = 0
            slot = self.sessions.get(session_id)
            if slot and slot.get("tokens") and tokens[: len(slot["tokens"])] == slot["tokens"]:
                prefix_len = len(slot["tokens"])
            final_tokens = (
                tokens[:prefix_len] + prompt_tokens + generated
                if prefix_len
                else final_tokens
            )
            realize_prompt_cache(cache)
            self.sessions[session_id] = {
                "cache": cache,
                "tokens": final_tokens,
            }
        else:
            realize_prompt_cache(cache)
        if self.role == "full":
            self.prefix_pool.store(final_tokens, cache)
        export_tokens = final_tokens if (export_cache or session_id) else None
        emit_done_then_cache(
            {
                "id": req_id,
                "event": "done",
                "tokens_sampled": tokens_sampled,
                "prompt_tokens": len(tokens),
                "parsed": build_parsed_message(accum),
                "cache_ready": cache_is_ready(cache),
            },
            cache,
            export_tokens,
        )

    def has_batch_jobs(self) -> bool:
        return bool(self.jobs)

    def submit_generate(
        self,
        messages: list[dict],
        max_tokens: int,
        sampling: dict,
        req_id: int,
        enable_thinking: bool = False,
        session_id: str | None = None,
        kv_bits: int | None = None,
        job_id: str | None = None,
        tools=None,
        tool_choice=None,
        extract_reasoning: bool = True,
        chat_template_kwargs: dict | None = None,
        cache_kv_b64: str | None = None,
        cache_tokens: list[int] | None = None,
        export_cache: bool = False,
    ) -> None:
        if self.batch is None or self._tok_wrap is None:
            raise RuntimeError("MLX engine is not loaded")
        if self.spec is not None:
            self._spec_release()
        apply_sampling_seed(sampling)
        messages, active_tools, choice_wire = self._prepare_chat(
            messages, tools, tool_choice
        )
        prompt = self._messages_to_prompt(
            messages,
            enable_thinking,
            tools=active_tools,
            chat_template_kwargs=chat_template_kwargs,
            tool_choice=choice_wire,
        )
        tokens = self._encode_prompt(prompt)
        cache, prompt_tokens = self._session_prompt(
            session_id,
            tokens,
            kv_bits,
            cache_kv_b64=cache_kv_b64,
            restore_tokens=cache_tokens,
        )
        if _SPEC_TRACE:
            log_mlx(f"spec trace: sampling {sampling}")
        sampler, processors = build_sampler_and_processors(sampling)
        insert_kwargs: dict = {
            "max_tokens": [max(int(max_tokens), 1)],
            "caches": [cache],
        }
        if sampler is not None:
            insert_kwargs["samplers"] = [sampler]
        if processors is not None:
            insert_kwargs["logits_processors"] = [processors]
        uids = self.batch.insert([prompt_tokens], **insert_kwargs)
        uid = int(uids[0])
        if self._hybrid and self.prefix_pool.enabled and not self.jobs and len(prompt_tokens) > 1:
            # The batch prefills all but the last prompt token; snapshot when that is done. Also snapshot right
            # after the last assistant header: chat templates re-render the previous reply without its think
            # block, so the next turn's prompt matches this one only up to that header.
            start = len(tokens) - len(prompt_tokens)
            hdr = self._last_assistant_header_end(tokens) if os.environ.get("AQD_POOL_HEADER_ANCHOR", "1") not in ("0", "false", "no") else None
            targets = [t for t in (hdr,) if t and start < t < len(tokens) - 1]
            # Entries shorter than the pool minimum are never kept: skip their snapshots (each syncs per layer).
            targets = [t for t in targets + [len(tokens) - 1] if t >= self.prefix_pool.min_tokens]
            self._pool_seq = getattr(self, "_pool_seq", 0) + 1
            self._pool_capture = {
                "uid": uid,
                "group": self._pool_seq,
                "tokens": list(tokens),
                "count": start,
                "targets": targets,
            }
            if not targets:
                self._pool_capture = None
        else:
            self._pool_capture = None
        if self.mtp is not None and not self.jobs:
            from mlx_lm.models.cache import KVCache

            if getattr(self.mtp, "kind", "") == "dspark":
                start = len(tokens) - len(prompt_tokens)
                self._mtp_prime = {"uid": uid, "mcache": self.mtp.new_cache(start), "pos": start, "carry": None}
            else:
                self._mtp_prime = {"uid": uid, "mcache": self.mtp.new_mcache(), "carry": None}
        else:
            self._mtp_prime = None
        prompt_total = len(tokens)
        cached_len = max(prompt_total - len(prompt_tokens), 0)
        note_progress("prefill", cached_len, prompt_total)
        emit({
            "id": req_id,
            "event": "prefill",
            "tokens_prefilled": cached_len,
            "prompt_tokens_total": prompt_total,
        })
        self.jobs[uid] = {
            "req_id": req_id,
            "job_id": job_id,
            "splitter": ThinkSplit.from_prompt(prompt) if extract_reasoning else None,
            "extract_reasoning": bool(extract_reasoning),
            "tool_split": self._tool_split(active_tools, choice_wire),
            "accum": {"content": [], "reasoning": [], "tool_calls": []},
            "detok": self._new_detokenizer(),
            "session_id": session_id,
            "prompt_tokens": tokens,
            "suffix": prompt_tokens,
            "generated": [],
            "pending_stop": "",
            "prompt_total": prompt_total,
            "prefill_reported": cached_len >= prompt_total,
            "export_cache": bool(export_cache or session_id),
            "cache": cache,
            "sampler": sampler,
            "processors": processors,
            "max_tokens": max(int(max_tokens), 1),
        }
        if _TIMING:
            log_mlx(f"timing submit end id={req_id} t={time.time():.4f}")

    def pump(self) -> None:
        if self.batch is None or not self.jobs:
            return
        if self.spec is not None:
            if len(self.jobs) > 1:
                self._spec_release()
            else:
                self._handle_responses(self._spec_step())
                if self.spec is not None and self.spec.get("cool"):
                    self._spec_release(cool=True)
                return
        # One prefill chunk or decode step so cancel can land between them.
        prompt_responses, responses = self.batch.next()
        # A prompt that finished here moved to the generation batch, whose constructor already ran the step that samples
        # its first token; mlx-lm hands that token back only on the NEXT call, after queueing and waiting for one more
        # decode step (~55 ms of TTFT on a 27B). Emit it now from the batch (same token), and let the next call's copy
        # only do finish/stop bookkeeping. AQD_EARLY_FIRST=0 restores the old timing.
        early = []
        if _EARLY_FIRST[0]:
            gen = getattr(self.batch, "_generation_batch", None)
            for r in prompt_responses:
                if not getattr(r, "end_of_prompt", False) or gen is None or gen._next_tokens is None:
                    continue
                uid = int(r.uid)
                job = self.jobs.get(uid)
                if job is None or job.get("early_tok") is not None or job.get("generated") or uid not in gen.uids:
                    continue
                tok = int(gen._next_tokens[gen.uids.index(uid)].item())
                job["early_tok"] = tok
                resp = _SpecResponse(uid, tok)
                resp.early = True
                early.append(resp)
        for response in prompt_responses:
            job = self.jobs.get(int(response.uid))
            if job is None:
                continue
            progress = response.progress or (0, 0)
            total = int(job.get("prompt_total") or 0)
            kept = max(total - len(job.get("suffix") or []), 0)
            done = min(total, kept + int(progress[0] or 0))
            note_progress("prefill", done, total)
            emit({
                "id": job["req_id"],
                "event": "prefill",
                "tokens_prefilled": done,
                "prompt_tokens_total": total,
            })
        if early:
            self._handle_responses(early)
        if not responses:
            return
        self._handle_responses(responses)
        if self.mtp is not None and self.spec is None and len(self.jobs) == 1:
            uid = next(iter(self.jobs))
            job = self.jobs[uid]
            if len(job.get("generated") or []) < int(job.get("spec_resume_at", 0)):
                return
            if any(int(r.uid) == uid and getattr(r, "finish_reason", None) is None for r in responses):
                self._spec_take(uid)

    def _handle_responses(self, responses) -> None:
        sampled = sum(len(job.get("generated") or []) for job in self.jobs.values())
        note_progress("decode", sampled=sampled)
        finished: list[int] = []
        for response in responses:
            uid = int(response.uid)
            job = self.jobs.get(uid)
            if job is None:
                continue
            req_id = job["req_id"]
            finish_reason = getattr(response, "finish_reason", None)
            token_id = getattr(response, "token", None)
            text = ""
            if token_id is not None:
                try:
                    token_id = int(token_id)
                except (TypeError, ValueError):
                    token_id = None
            eog = finish_reason == "stop" or (
                token_id is not None and token_id in self._eos_ids
            )
            # the batch's own copy of a first token already emitted early: bookkeeping (finish/stop) only
            repeat = (not getattr(response, "early", False) and job.get("early_tok") is not None
                      and token_id == job["early_tok"] and len(job.get("generated") or []) == 1)
            if repeat:
                job["early_tok"] = None
            if token_id is not None and not eog and not repeat:
                job["generated"].append(token_id)
                job["detok"].add_token(token_id)
                text = getattr(job["detok"], "last_segment", None) or ""
            text, pending_stop, hit_stop = clip_stop_stream(
                text, str(job.get("pending_stop") or ""), self._stop_strings
            )
            job["pending_stop"] = pending_stop
            if eog:
                hit_stop = True
            if not job.get("prefill_reported"):
                total = int(job.get("prompt_total") or 0)
                note_progress("prefill", total, total)
                emit({
                    "id": req_id,
                    "event": "prefill",
                    "tokens_prefilled": total,
                    "prompt_tokens_total": total,
                })
                job["prefill_reported"] = True
            else:
                note_progress(
                    "decode",
                    int(job.get("prompt_total") or 0),
                    int(job.get("prompt_total") or 0),
                    len(job.get("generated") or []),
                )
            extract_reasoning = bool(job.get("extract_reasoning", True))
            splitter = job.get("splitter")
            tool_split: ToolCallSplit = job["tool_split"]
            accum = job["accum"]
            if text:
                pieces = (
                    splitter.feed(text)
                    if splitter is not None
                    else [("content", text)]
                )
                emit_generation_pieces(
                    pieces,
                    tool_split,
                    req_id,
                    extract_reasoning,
                    accum,
                )
            if getattr(response, "finish_reason", None) is None and not hit_stop:
                continue
            # The batch extracts KV only when it decides the sequence is done.
            # Copy first, then drop, so a text stop does not leave the empty
            # cache that insert was given.
            cache = getattr(response, "prompt_cache", None)
            kv_tokens = getattr(response, "all_tokens", None)
            if not cache_is_ready(cache):
                extracted, extracted_tokens = self._extract_batch_cache(uid)
                if cache_is_ready(extracted):
                    cache = extracted
                    if extracted_tokens:
                        kv_tokens = extracted_tokens
            if hit_stop and getattr(response, "finish_reason", None) is None:
                try:
                    self.batch.remove([uid])
                except Exception:
                    pass
            if splitter is not None:
                emit_generation_pieces(
                    splitter.flush(), tool_split, req_id, extract_reasoning, accum
                )
            emit_generation_pieces(
                [], tool_split, req_id, extract_reasoning, accum, flush_tools=True
            )
            session_id = job["session_id"]
            if not cache_is_ready(cache):
                cache = job.get("cache")
            if not cache_is_ready(cache):
                cache = self._make_prompt_cache(self.kv_bits)
            realize_prompt_cache(cache)
            generated = job["generated"]
            prompt_tokens = job["prompt_tokens"]
            suffix = job["suffix"]
            prefix_len = max(len(prompt_tokens) - len(suffix), 0)
            if isinstance(kv_tokens, list) and kv_tokens:
                final_tokens = list(prompt_tokens[:prefix_len]) + [int(t) for t in kv_tokens]
            else:
                final_tokens = list(prompt_tokens[:prefix_len]) + list(suffix) + list(generated)
            if session_id:
                self.sessions[session_id] = {
                    "cache": cache,
                    "tokens": final_tokens,
                }
            if self.role == "full":
                self.prefix_pool.store(final_tokens, cache)
            emit_done_then_cache(
                {
                    "id": req_id,
                    "event": "done",
                    "tokens_sampled": len(job["generated"]),
                    "prompt_tokens": len(job["prompt_tokens"]),
                    "parsed": build_parsed_message(accum),
                    "cache_ready": cache_is_ready(cache),
                },
                cache,
                final_tokens if job.get("export_cache") else None,
            )
            finished.append(uid)
        for uid in finished:
            self.jobs.pop(uid, None)
            if self._mtp_prime is not None and self._mtp_prime.get("uid") == uid:
                self._mtp_prime = None

    # ---- MTP self-speculative decoding (single active sequence) -------------------------
    def _spec_take(self, uid: int) -> bool:
        """Move the only decoding sequence out of the batch into the MTP loop."""
        from mlx_lm.models.cache import KVCache

        job = self.jobs.get(uid)
        if job is None or job.get("max_tokens") is None:
            return False
        try:
            found = self.batch.extract_cache([uid]).get(uid)
        except Exception:
            return False
        cache, kv_tokens = unpacked_prompt_cache(found)
        h_last, self._mtp_last_h = self._mtp_last_h, None
        if not cache or not kv_tokens or h_last is None or not self.mtp.supports(cache):
            return False
        try:
            self.batch.remove([uid])
        except Exception:
            return False
        # The batch runs one step ahead: the cache already holds the last emitted token t and
        # the batch sampled the next one without emitting it. The hook kept t's hidden state,
        # so sample the next token from it here (no recompute) and draft from there.
        kv = [int(t) for t in kv_tokens]
        prime, self._mtp_prime = self._mtp_prime, None
        primed = job.pop("mtp_cache", None)
        if primed is None:
            primed = prime["mcache"] if prime is not None and prime["uid"] == uid else None
        if getattr(self.mtp, "kind", "") == "dspark":
            if primed is None or primed.next_pos > len(kv):
                primed = self.mtp.new_cache(len(kv))
        elif primed is None:
            primed = self.mtp.new_mcache()
        self.spec = {
            "uid": uid,
            "cache": cache,
            "mcache": primed,
            "kv": kv,
            "hist": list(kv),
            "pend": None,
            "h0": h_last,
        }
        self._handle_responses(self._spec_step())
        return True

    def _spec_release(self, cool: bool = False) -> None:
        """Hand the sequence back to the batch (another request arrived, or DSpark acceptance is low: `cool`)."""
        spec, self.spec = self.spec, None
        if spec is None:
            return
        job = self.jobs.get(spec["uid"])
        if job is None:
            return
        if spec["pend"] is None:  # never stepped (take always steps once); nothing to hand back
            return
        last = spec["pend"][1][-1]
        # Keep the MTP layer's cache for when this sequence decodes alone again. Tokens
        # decoded meanwhile leave a short gap in it, which only lowers acceptance a little.
        job["mtp_cache"] = spec["mcache"]
        for c in spec["cache"]:
            for sub in (getattr(c, "caches", None) or [c]):
                _ring_normalize(sub)
        remaining = max(int(job["max_tokens"]) - len(job.get("generated") or []), 1)
        kwargs: dict = {
            "max_tokens": [remaining],
            "caches": [spec["cache"]],
            "all_tokens": [list(spec["kv"])],
        }
        if job.get("sampler") is not None:
            kwargs["samplers"] = [job["sampler"]]
        if job.get("processors") is not None:
            kwargs["logits_processors"] = [job["processors"]]
        uids = self.batch.insert([[int(last)]], **kwargs)
        self.jobs[int(uids[0])] = self.jobs.pop(spec["uid"])
        if cool:
            # decode plainly for a while; the prime hook keeps feeding the draft context from position len(kv)
            job["spec_resume_at"] = len(job.get("generated") or []) + _DSPARK_COOL[0]
            job.pop("mtp_cache", None)
            self._mtp_prime = {"uid": int(uids[0]), "mcache": spec["mcache"], "pos": len(spec["kv"]), "carry": None}

    def _spec_sample_lazy(self, job: dict, context, logits):
        """Sampled token as a lazy [1] array. `context` is the token history (mx array)."""
        import mlx.core as mx

        processors = job.get("processors")
        if processors:
            for processor in processors:
                logits = processor(context, logits)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampler = job.get("sampler")
        token = sampler(logprobs) if sampler is not None else mx.argmax(logprobs, axis=-1)
        return token.reshape(-1)[:1]

    def _spec_sample(self, job: dict, hist: list[int], logits) -> int:
        import mlx.core as mx

        context = mx.array(hist, dtype=mx.uint32)
        return int(self._spec_sample_lazy(job, context, logits).item())

    def _spec_build_drafts(self, spec, h_in, x_in, depth: int, temp: float = 0.0, qs: list | None = None, sampler=None) -> list:
        """`depth` drafts: the first from the trunk's hidden states, each later one from the MTP layer's own output
        and the previous draft (lazy; one graph). Greedy, or with temp > 0 sampled from the head's tempered
        distribution, each q appended to `qs` (p/q verify)."""
        import mlx.core as mx

        mcache = spec["mcache"]

        def pick(logits_d):
            if temp > 0:
                lq = _sample_filter(sampler, logits_d, temp)
                if qs is not None:
                    qs.append(mx.exp(lq).reshape(-1))
                return mx.random.categorical(lq).astype(mx.uint32).reshape(1)
            return mx.argmax(logits_d, axis=-1).astype(mx.uint32).reshape(1)

        logits_d, un = self.mtp.draft(h_in, mx.array([x_in]), mcache)
        drafts = [pick(logits_d)]
        for _ in range(depth - 1):
            logits_d, un = self.mtp.draft(un, drafts[-1].reshape(1, 1), mcache)
            drafts.append(pick(logits_d))
        return drafts

    # Speculative round controller shared by MTP heads: relative verify cost by rows (AQD_MTP_COSTS), draft cost per
    # drafted token (AQD_MTP_DRAFT_COST), acceptance learned per position.

    def _mtp_costs(self):
        c = getattr(self, "_mtp_cost_tab", None)
        if c is None:
            c = [float(x) for x in _setting("AQD_MTP_COSTS").split(",")]
            dc = float(_setting("AQD_MTP_DRAFT_COST"))
            self._mtp_cost_tab = c = (c, dc)
        return c

    def _mtp_pick(self, spec) -> int:
        kmax = getattr(self.mtp, "kmax", self.mtp.depth)
        if not _MTP_ADAPT[0] or not getattr(self.mtp, "adaptive", False):
            return self.mtp.depth
        costs, dc = self._mtp_costs()
        kmax = min(kmax, len(costs) - 1)
        acc = spec.setdefault("acc_pos", [0.8, 0.68, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35][:max(kmax, 1)] + [0.35] * 8)
        seen = spec.setdefault("acc_n", [0] * 16)
        # a position with few observations borrows the deepest well-observed position's estimate (decayed), so
        # depth keeps being explored when acceptance stays high instead of sitting on the priors
        est, last = list(acc), None
        for i in range(kmax):
            if seen[i] >= 4:
                last = i
            elif last is not None:
                est[i] = max(acc[i], acc[last] * 0.97 ** (i - last))
        best_k, best = 0, 1.0 / costs[0]
        e, run = 1.0, 1.0
        for kk in range(1, kmax + 1):
            run *= est[kk - 1]
            e += run
            v = e / (costs[kk] + dc * kk)
            if v > best:
                best_k, best = kk, v
        return best_k

    # DSpark round controller: relative cost of an n-row verify step vs one row (measured on M5 Pro, fast kernels;
    # AQD_DSPARK_COSTS overrides "1,1.3,...") and per-request acceptance by draft position.
    _DSPARK_COST = [float(x) for x in _setting("AQD_DSPARK_COSTS").split(",")]

    def _dspark_pick(self, spec) -> int:
        kmax = min(self.mtp.depth, len(self._DSPARK_COST) - 1)
        if not _DSPARK_ADAPT[0]:
            return kmax
        acc = spec.setdefault("acc_pos", [0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4][:max(kmax, 1)] + [0.4] * 8)
        best_k, best = 0, 1.0 / self._DSPARK_COST[0]
        e, run = 1.0, 1.0
        for kk in range(1, kmax + 1):
            run *= acc[kk - 1]
            e += run
            v = e / (self._DSPARK_COST[kk] + _DSPARK_DRAFT_COST[0] + _DSPARK_DRAFT_COST[1] * kk)  # + draft (measured)
            if v > best:
                best_k, best = kk, v
        return best_k

    def _ratio_accept(self, logits, drafts, qs, temp: float, sampler=None):
        """Lazy p/q verification of sampled drafts: (accept [k] bool, residual samples [k], bonus [1]). p is the
        request sampler's own distribution (temperature + its top-p / min-p / top-k)."""
        import mlx.core as mx

        k = len(drafts)
        lp = _sample_filter(sampler, logits.reshape(k + 1, -1), temp)
        bonus = mx.random.categorical(lp[k]).astype(mx.uint32).reshape(1)
        if not k:
            return None, None, bonus
        p = mx.exp(lp[:k])
        d = mx.concatenate(drafts).astype(mx.int32)
        q = mx.stack(qs)
        V = p.shape[-1]
        if q.shape[-1] < V:
            q = mx.pad(q, [(0, 0), (0, V - q.shape[-1])])
        q = q[:, :V]
        ar = mx.arange(k)
        accept = mx.random.uniform(shape=(k,)) < p[ar, d] / mx.maximum(q[ar, d], 1e-30)
        r = mx.maximum(p - q, 0.0)
        rs = r.sum(axis=-1, keepdims=True)
        rl = mx.where(rs > 0, mx.log(r / mx.maximum(rs, 1e-30)), lp[:k])
        return accept, mx.random.categorical(rl).astype(mx.uint32), bonus

    def _dspark_learn(self, spec, k: int, n_ok: int) -> None:
        acc = spec.get("acc_pos")
        if acc is None:
            return
        for i in range(min(n_ok + 1, k)):
            acc[i] = 0.9 * acc[i] + 0.1 * (1.0 if i < n_ok else 0.0)

    def _dspark_verify(self, spec, job, cache) -> list:
        """One DSpark step: draft k tokens after the pending token (anchor; k from the round controller, 0 = plain
        step), verify [anchor, drafts] in one target call, keep the agreeing prefix plus the verifier's own next
        sample, roll back the rest, and feed the kept positions' target features to the draft's context. Plain
        temperature requests draft by sampling and accept by p/q ratio (exact target distribution)."""
        import mlx.core as mx

        ad = self.mtp
        last = spec["pend"][1][-1]
        pos = len(spec["kv"])  # position of the anchor
        ctx = spec["mcache"]
        sampler = job.get("sampler")
        temp = float(getattr(sampler, "_aqd_temp", 0.0) or 0.0) if (_DSPARK_STOCH[0] and not job.get("processors")) else 0.0
        k = self._dspark_pick(spec)
        pre = spec.pop("pre_drafts", None)
        if pre is not None and pre[0] == k and pre[1] == temp:
            drafts, qs = pre[2], pre[3]
        else:
            qs = []
            drafts = ad.draft(ctx, last, pos, k, temp, qs, sampler) if k else []
            if _SPEC_PIPELINE[0] and drafts:
                mx.async_eval(*drafts)
        ids = mx.concatenate([mx.array([last], dtype=mx.uint32)] + drafts).reshape(1, k + 1)
        h, feats = ad.run_trunk(ids, cache, verify=True)
        logits = ad.logits(h)
        if temp > 0:
            lp = _sample_filter(sampler, logits[0], temp)
            p = mx.exp(lp)
            outs = []
            if k:
                d = mx.concatenate(drafts).astype(mx.int32)
                q = mx.stack(qs)
                if q.shape[-1] < p.shape[-1]:
                    q = mx.pad(q, [(0, 0), (0, p.shape[-1] - q.shape[-1])])
                q = q[:, : p.shape[-1]]
                pk = p[:k]
                ar = mx.arange(k)
                ratio = pk[ar, d] / mx.maximum(q[ar, d], 1e-30)
                accept = mx.random.uniform(shape=(k,)) < ratio
                r = mx.maximum(pk - q, 0.0)
                rs = r.sum(axis=-1, keepdims=True)
                rl = mx.where(rs > 0, mx.log(r / mx.maximum(rs, 1e-30)), lp[:k])
                resid = mx.random.categorical(rl).astype(mx.uint32)
                outs = [accept, resid]
            bonus = mx.random.categorical(lp[k]).astype(mx.uint32).reshape(1)
            mx.eval(*drafts, bonus, *outs)
            draft_ids = [int(x.item()) for x in drafts]
            n_ok = 0
            if k:
                acc_l, res_l = outs[0].tolist(), outs[1].tolist()
                while n_ok < k and acc_l[n_ok]:
                    n_ok += 1
                nxt = res_l[n_ok] if n_ok < k else int(bonus.item())
            else:
                nxt = int(bonus.item())
        else:
            context = mx.array(spec["hist"], dtype=mx.uint32)
            samples = []
            for i in range(k + 1):
                ctx_i = mx.concatenate([context] + drafts[:i]) if i else context
                samples.append(self._spec_sample_lazy(job, ctx_i, logits[:, i, :]))
            mx.eval(*drafts, *samples)
            draft_ids = [int(dd.item()) for dd in drafts]
            sampled = [int(t.item()) for t in samples]
            n_ok = 0
            while n_ok < k and sampled[n_ok] == draft_ids[n_ok]:
                n_ok += 1
            nxt = sampled[n_ok]
        self.spec_stats["drafts"] += k
        self.spec_stats["accepted"] += n_ok
        self.spec_stats["rounds"] = self.spec_stats.get("rounds", 0) + 1
        self._dspark_learn(spec, k, n_ok)
        spec["steps"] = spec.get("steps", 0) + 1
        if _DSPARK_ADAPT[0]:
            spec["zero_run"] = spec.get("zero_run", 0) + 1 if k == 0 else 0
            if spec["zero_run"] >= 16:
                spec["cool"] = True
        else:
            ema = 0.85 * spec.get("acc_ema", 1.5) + 0.15 * n_ok
            spec["acc_ema"] = ema
            if spec["steps"] >= 8 and ema < _DSPARK_MIN_ACC[0]:
                spec["cool"] = True
        emitted = draft_ids[:n_ok] + [nxt]
        ad.rollback(cache, rejected=k - n_ok, verified=k + 1)
        ad.inject(ctx, [f[:, : n_ok + 1] for f in feats], pos)
        spec["kv"] += [last] + draft_ids[:n_ok]
        spec["pend"] = (None, emitted)
        if _SPEC_PIPELINE[0] and self.spec is spec:
            k2 = self._dspark_pick(spec)
            if k2:
                q2 = []
                d2 = ad.draft(ctx, emitted[-1], pos + n_ok + 1, k2, temp, q2, sampler)
                spec["pre_drafts"] = (k2, temp, d2, q2)
                mx.async_eval(*d2)
        return emitted

    def _spec_step(self) -> list:
        """One draft+verify step. Lossless for any sampler: the verifier samples the next
        token itself and the draft is accepted only when it equals that sample."""
        import mlx.core as mx

        spec = self.spec
        uid = spec["uid"]
        job = self.jobs[uid]
        cache = spec["cache"]
        if spec["pend"] is None:
            h0 = spec.pop("h0")
            y = self._spec_sample(job, spec["hist"], self.mtp.logits(h0)[:, -1, :])
            spec["pend"] = (h0, [y])
            emitted = [y]
        elif getattr(self.mtp, "kind", "") == "dspark":
            emitted = self._dspark_verify(spec, job, cache)
        else:
            h_in, x_in = spec["pend"]
            last = x_in[-1]
            mcache = spec["mcache"]
            sampler = job.get("sampler")
            if _SPEC_TRACE:
                tr = spec.setdefault("trace", {"t0": time.perf_counter(), "rounds": 0, "busy": 0.0, "k": {}, "last_end": None, "gap": 0.0})
                t_round = time.perf_counter()
                if tr["last_end"] is not None:
                    tr["gap"] += t_round - tr["last_end"]
            temp = float(getattr(sampler, "_aqd_temp", 0.0) or 0.0) if (_MTP_STOCH[0] and not job.get("processors")) else 0.0
            depth = self._mtp_pick(spec)
            # Draft `depth` tokens (round controller; 0 = plain step): the first from the trunk's hidden states, each
            # later one from the MTP layer's own output and the previous draft. One graph, one sync. Greedy drafts are
            # accepted iff the sample at their position equals them; plain-temperature requests draft by sampling
            # and accept by p/q ratio (exact target distribution).
            pre = spec.pop("pre_drafts", None)
            if pre is not None and pre[0] == depth and pre[1] == temp:
                drafts, qs = pre[2], pre[3]
            else:
                qs = []
                drafts = self._spec_build_drafts(spec, h_in, x_in, depth, temp, qs, sampler) if depth else []
                if _SPEC_PIPELINE[0] and drafts:
                    mx.async_eval(*drafts)  # drafts run while the verify graph is built
            ids = mx.concatenate([mx.array([last], dtype=mx.uint32)] + drafts).reshape(1, depth + 1)
            h = self.mtp.verify(ids, cache)
            logits = self.mtp.logits(h)
            if temp > 0:
                accept, resid, bonus = self._ratio_accept(logits, drafts, qs, temp, sampler)
                mx.eval(*drafts, bonus, *([accept, resid] if depth else []))
                draft_ids = [int(d.item()) for d in drafts]
                n_ok = 0
                if depth:
                    acc_l = accept.tolist()
                    while n_ok < depth and acc_l[n_ok]:
                        n_ok += 1
                nxt = resid.tolist()[n_ok] if n_ok < depth else int(bonus.item())
            else:
                context = mx.array(spec["hist"], dtype=mx.uint32)
                samples = []
                for i in range(depth + 1):
                    ctx = mx.concatenate([context] + drafts[:i]) if i else context
                    samples.append(self._spec_sample_lazy(job, ctx, logits[:, i, :]))
                mx.eval(*drafts, *samples)
                draft_ids = [int(d.item()) for d in drafts]
                sampled = [int(t.item()) for t in samples]
                n_ok = 0
                while n_ok < depth and sampled[n_ok] == draft_ids[n_ok]:
                    n_ok += 1
                nxt = sampled[n_ok]
            if depth > 1:
                mcache.trim(depth - 1)  # speculative MTP entries; true positions are re-added next step
            self.spec_stats["drafts"] += depth
            self.spec_stats["accepted"] += n_ok
            self.spec_stats["rounds"] = self.spec_stats.get("rounds", 0) + 1
            acc = spec.get("acc_pos")
            if acc is not None:
                seen = spec.setdefault("acc_n", [0] * 16)
                for i in range(min(n_ok + 1, depth)):
                    acc[i] = 0.9 * acc[i] + 0.1 * (1.0 if i < n_ok else 0.0)
                    seen[i] += 1
            emitted = draft_ids[:n_ok] + [nxt]
            if n_ok < depth:
                self.mtp.rollback(cache, rejected=depth - n_ok, verified=depth + 1)
            spec["kv"] += [last] + draft_ids[:n_ok]
            if depth:
                spec["pend"] = (h[:, : n_ok + 1, :], emitted)
            else:
                # no draft ran: the head has not seen the pending positions yet; carry them into the next draft
                spec["pend"] = (mx.concatenate([h_in, h[:, :1, :]], axis=1), list(x_in) + emitted)
            if _SPEC_TRACE:
                tr["rounds"] += 1; tr["k"][depth] = tr["k"].get(depth, 0) + 1
                tr["busy"] += time.perf_counter() - t_round; tr["last_end"] = time.perf_counter()
                tr["temp"] = temp; tr["proc"] = bool(job.get("processors"))
            if _SPEC_PIPELINE[0] and self.spec is spec:
                # Next step's drafts touch only the MTP head's own cache (dropped with the spec state on
                # finish or cancel), so build and submit them now: they run while tokens are emitted.
                k2 = self._mtp_pick(spec)
                if k2:
                    nh, nx = spec["pend"]
                    q2 = []
                    d2 = self._spec_build_drafts(spec, nh, nx, k2, temp, q2, sampler)
                    spec["pre_drafts"] = (k2, temp, d2, q2)
                    mx.async_eval(*d2)
        out = []
        produced = len(job.get("generated") or [])
        for token in emitted:
            spec["hist"].append(token)
            produced += 1
            finish = None
            if produced >= int(job["max_tokens"]):
                finish = "length"
            elif any(
                seq and spec["hist"][-len(seq):] == seq for seq in self._stop_token_seqs
            ):
                finish = "stop"
            if finish is not None or token in self._eos_ids:
                out.append(_SpecResponse(uid, token, finish or "stop", cache, list(spec["kv"])))
                self.spec = None
                tr = spec.get("trace")
                if tr and tr["rounds"]:
                    wall = time.perf_counter() - tr["t0"]
                    log_mlx(f"spec trace: {tr['rounds']} rounds, {len(spec['hist'])} tokens in {wall:.2f}s, round {tr['busy'] / tr['rounds'] * 1e3:.1f} ms, "
                            f"gap {tr['gap'] / tr['rounds'] * 1e3:.1f} ms, k {dict(sorted(tr['k'].items()))}, temp {tr.get('temp')}, processors {tr.get('proc')}, "
                            f"acc {[round(x, 2) for x in (spec.get('acc_pos') or [])[:7]]}")
                stats = self.spec_stats
                log_mlx(
                    f"mtp: accepted {stats['accepted']}/{stats['drafts']} drafts "
                    f"({stats['accepted'] / max(stats['drafts'], 1):.2f}) in {stats.get('rounds', 0)} rounds since start"
                )
                break
            out.append(_SpecResponse(uid, token))
        return out

    def cancel_job(self, job_id: str | None = None, req_id: int | None = None) -> bool:
        self._remember_cancel(job_id, req_id)
        dropped_split = False
        if job_id:
            before = len(self.split_jobs)
            self._drop_split_state(str(job_id))
            self.split_tools.pop(split_job_key(str(job_id)), None)
            dropped_split = len(self.split_jobs) < before
        if self.batch is None:
            return dropped_split
        finished: list[int] = []
        for uid, job in list(self.jobs.items()):
            match_job = job_id and str(job.get("job_id") or "") == str(job_id)
            match_req = req_id is not None and job.get("req_id") == req_id
            if not (match_job or match_req):
                continue
            try:
                self.batch.remove([uid])
            except Exception:
                pass
            emit({
                "id": job["req_id"],
                "event": "done",
                "finish_reason": "cancelled",
                "tokens_sampled": len(job.get("generated") or []),
                "prompt_tokens": len(job.get("prompt_tokens") or []),
            })
            finished.append(uid)
        for uid in finished:
            self.jobs.pop(uid, None)
            if self.spec is not None and self.spec["uid"] == uid:
                self.spec = None
            if self._mtp_prime is not None and self._mtp_prime.get("uid") == uid:
                self._mtp_prime = None
        if not self.generating:
            self._clear_cancel(job_id, req_id)
        return bool(finished) or dropped_split

    def prefill_export(
        self,
        messages: list[dict],
        chunk_size: int,
        req_id: int,
        job_id: str | None = None,
        tools=None,
        tool_choice=None,
        enable_thinking: bool = False,
        chat_template_kwargs: dict | None = None,
    ) -> None:
        import mlx.core as mx

        slot = self._split_state(job_id, reset=True)
        messages, active_tools, choice_wire = prepare_tools_request(
            messages, tools, tool_choice
        )
        tokens = self.tokenize_messages(
            messages,
            enable_thinking=enable_thinking,
            tools=active_tools,
            tool_choice=choice_wire,
            chat_template_kwargs=chat_template_kwargs,
        )
        slot.prompt_tokens = tokens
        slot.generated = []
        slot.caches = self._new_cache()
        slot.seq_len = 0
        # The gateway asks for 64-token chunks (a llama.cpp default); MLX stages use their own prefill step instead
        # (4096 on qwen3_5_moe), the same chunking as single-node prefill: bit-identical to it, and MoE expert
        # weights are read once per 4096 tokens rather than once per 64. AQD_SPLIT_PREFILL_CHUNK overrides.
        env_chunk = os.environ.get("AQD_SPLIT_PREFILL_CHUNK", "").strip()
        chunk_size = int(env_chunk) if env_chunk.isdigit() and int(env_chunk) > 0 else max(int(chunk_size), self._prefill_step())
        chunk_size = max(int(chunk_size), 1)
        self.generating = True
        try:
            for start in range(0, len(tokens), chunk_size):
                self._abort_if_cancelled(job_id, req_id)
                piece = tokens[start : start + chunk_size]
                h = self._embed(piece)
                h = self._run_layers(h, slot.caches)
                mx.eval(h)
                hidden = mx_to_wire(h[0])
                seq_len = start + len(piece)
                note_progress("prefill", seq_len, len(tokens))
                flags = FLAG_PREFILL_CHUNK
                if seq_len >= len(tokens):
                    flags |= FLAG_PREFILL_FINAL
                payload = encode_handoff(
                    flags=flags,
                    seq_len=seq_len,
                    hidden_dim=self.hidden_dim,
                    chunk_start=start,
                    chunk_len=len(piece),
                    hiddens=hidden,
                    prompt_tokens=tokens if seq_len >= len(tokens) else piece,
                )
                emit(
                    {
                        "id": req_id,
                        "event": "chunk",
                        "handoff_b64": _b64(payload),
                    }
                )
                slot.seq_len = seq_len
        except GenerationCancelled:
            emit({"id": req_id, "ok": False, "error": "job cancelled"})
            return
        finally:
            self.generating = False
        emit({"id": req_id, "event": "done", "seq_len": len(tokens)})

    def ingest_prefill(self, payload: bytes, job_id: str | None = None) -> dict:
        import mlx.core as mx

        handoff = decode_handoff(payload)
        flags = int(handoff["flags"])
        chunk_start = int(handoff.get("chunk_start") or 0)
        slot = self._split_state(job_id)
        if is_new_split_prefill(flags, chunk_start, slot.caches is not None):
            slot = self._split_state(job_id, reset=True)
        if slot.caches is None:
            slot.caches = self._new_cache()
        width = int(handoff.get("hidden_dim") or self.hidden_dim)
        h = handoff_to_mx(handoff, width)
        h = self._run_layers(h, slot.caches)
        ids = [int(t) for t in (handoff.get("prompt_tokens") or [])]
        if self._split_mtp is not None and not (flags & FLAG_DECODE_BOUNDARY):
            n = int(h.shape[1])
            chunk_ids = ids[chunk_start : chunk_start + n] if len(ids) > n else ids
            if len(chunk_ids) == n:
                self._split_prime(slot, h, chunk_ids)
            else:
                slot.carry = None  # no ids for this chunk (old upstream): drafts start from an unprimed head
        mx.eval(h)
        slot.block_states = self._inkling_blocks
        slot.seq_len = int(handoff["seq_len"])
        if flags & FLAG_PREFILL_FINAL and ids:
            slot.prompt_tokens = ids
            slot.generated = []
        slot.last_h = h
        return {"seq_len": slot.seq_len}

    def _split_post_norm(self, h):
        if self._qwen4:
            return h  # no final norm: the MTP head reads the hc-wide residual, logits mix it (_logits_from_hidden_post)
        post = getattr(self, "_split_post", None)
        if post is not None and post[0] is h:
            return post[1]  # the fused decode loop already normalized it
        return self._inner().norm(h)

    def _split_prime(self, slot, h, chunk_ids: list[int]) -> None:
        """Feed one prefill chunk to the MTP head (pairs (h_t, x_t+1)), as single-node prefill does in its hook."""
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        hp = self._split_post_norm(h)
        if slot.mcache is None:
            slot.mcache = self._split_mtp.new_mcache()
        if slot.carry is None:
            h_prev, x = hp[:, :-1, :], chunk_ids[1:]
        else:
            h_prev, x = mx.concatenate([slot.carry, hp[:, :-1, :]], axis=1), chunk_ids
        slot.carry = hp[:, -1:, :]
        if x:
            self._split_mtp.head.advance(h_prev, mx.array([x], dtype=mx.uint32), slot.mcache)
            mx.async_eval(*[a for a in slot.mcache.state if a is not None])

    def split_round(self, payload: bytes | None, sampling: dict, max_new: int, job_id: str | None = None) -> dict:
        """Stage 1, one round trip: verify the rows stage 0 returned for the ids sent last round (none on the first
        round: sample from the prompt's last hidden), emit tokens, draft, and name the ids to send at `pos`."""
        return self._split_drive([self._split_round_gen(payload, sampling, max_new, job_id)])[0]

    def split_rounds(self, reqs: list) -> list:
        """Several jobs' stage 1 rounds at once: their verify rows run through the layers and the head as one stack
        (see _split_forward). Each entry of the result is the round's dict or (exception, traceback)."""
        return self._split_drive([self._split_round_gen(*r) for r in reqs])

    def decode_rows_many(self, reqs: list) -> list:
        """Several jobs' stage 0 rows at once (see _split_forward). Entries: handoff bytes or (exception, traceback)."""
        return self._split_drive([self._decode_rows_gen(*r) for r in reqs])

    def _split_drive(self, gens: list) -> list:
        """Run split generators (they yield ("head" | "rows", h, caches) when they need layers run and get the result
        back). Rows of several jobs are stacked into one forward pass where _split_forward allows it."""
        single = len(gens) == 1
        outs: list = [None] * len(gens)
        asks = []
        for i, g in enumerate(gens):
            try:
                asks.append((i, g, next(g)))
            except StopIteration as e:
                outs[i] = e.value
            except Exception as exc:
                if single:
                    raise
                outs[i] = (exc, traceback.format_exc())
        for group in self._split_groups([a[2] for a in asks]):
            try:
                results = self._split_forward([asks[k][2] for k in group])
            except Exception as exc:
                if single:
                    raise
                for k in group:
                    outs[asks[k][0]] = (exc, traceback.format_exc())
                continue
            for k, res in zip(group, results):
                i, g, _ = asks[k]
                try:
                    g.send(res)
                    raise RuntimeError("split generator asked for layers twice")
                except StopIteration as e:
                    outs[i] = e.value
                except Exception as exc:
                    if single:
                        raise
                    outs[i] = (exc, traceback.format_exc())
        return outs

    def _split_groups(self, asks: list) -> list:
        """Indices into `asks`, grouped for one forward pass each: verify rows (2.._DECODE_ROWS per job) stack up to
        AQD_SPLIT_BATCH_ROWS (16) rows in all. Every matmul must give each row the bits it gets when its job runs
        alone (mlx's several-row matrix-vector path): the multi-row kernel does for up to 16 rows; without it, mlx
        does up to the cap _rows_selftest measured (12 for the largest matrices on M5; more rows switch to the tiled
        matmul, which rounds differently). Single-row asks run alone (1-row matmuls take a different kernel)."""
        t = _rows_selftest() if self._split_batch_ok_static() else {"split_ok": False, "cap": 1}
        cap = max(1, min(int(_setting("AQD_SPLIT_BATCH_ROWS")),
                         _ROWS_MAX if t.get("split_ok") else t["cap"]))
        groups, cur, used = [], [], 0
        for k, (_, h, _) in enumerate(asks):
            rows = int(h.shape[1])
            if not 2 <= rows <= _DECODE_ROWS:
                groups.append([k])
                continue
            if cur and used + rows > cap:
                groups.append(cur)
                cur, used = [], 0
            cur.append(k)
            used += rows
        if cur:
            groups.append(cur)
        return groups

    def _split_forward(self, asks: list) -> list:
        """Layers (and, for "head" asks, final norm + lm_head) for each ask; one stacked pass when allowed."""
        if len(asks) > 1 and self._split_batch_ok(asks):
            hs, posts = self._run_layers_multi([a[1] for a in asks], [a[2] for a in asks])
            if asks[0][0] == "rows":
                return hs
            import mlx.core as mx

            sizes = [int(h.shape[1]) for h in hs]
            _MULTI_ROWS[0] = bool(_ROWS.get("split_ok"))
            try:
                logits = self._logits_from_hidden_post(mx.concatenate(posts, axis=1))
            finally:
                _MULTI_ROWS[0] = False
            out, a = [], 0
            for p, n in zip(posts, sizes):
                out.append((p, logits[:, a : a + n, :]))
                a += n
            return out
        out = []
        for kind, h, caches in asks:
            _SPEC_VERIFY[0] = int(h.shape[1]) > 1
            try:
                h = self._run_layers(h, caches)
            finally:
                _SPEC_VERIFY[0] = False
            if kind == "rows":
                out.append(h)
            else:
                hp = self._split_post_norm(h)
                out.append((hp, self._logits_from_hidden_post(hp)))
        return out

    def _split_reply_split(self, slot: SplitState) -> ThinkSplit:
        """Stage 1's reasoning splitter for a job's reply. Stage 1 never renders the prompt, but the prefill brings its
        ids: when the generation prompt left a think block open (Qwen with enable_thinking prefills `<think>`), the
        reply starts inside it, as `ThinkSplit.from_prompt` decides on a full model. Otherwise the load-time answer
        (Inkling's template always opens one)."""
        tail = slot.prompt_tokens[-64:] if slot.prompt_tokens else []
        try:
            split = ThinkSplit.from_prompt(self.tokenizer.decode(list(tail)) if tail else "")
        except Exception:
            split = ThinkSplit(in_think=False)
        if split.in_think:
            return split
        opens = bool(getattr(self, "_reply_opens_thinking", False))
        return ThinkSplit(in_think=opens, mode=("inkling" if self._inkling else "think") if opens else None)

    def split_tool_pass(self, req: dict, out: dict) -> dict:
        """Stage 1: pull tool-call markup out of a split round's text into `tool_calls`, as the full-model path does
        (`emit_generation_pieces`). The job's first round carries the request's `tools` / `tool_choice`; later rounds
        reuse the splitter it set up, so a call cut across rounds still parses. Without tools the round is unchanged."""
        key = split_job_key(req.get("job_id"))
        if "tools" in req:
            self.split_tools.pop(key, None)
            try:
                _, active, choice_wire = prepare_tools_request([], req.get("tools"), req.get("tool_choice"))
            except ToolChoiceError:
                active, choice_wire = None, None
            split = self._tool_split(active, choice_wire)
            if split.enabled:
                while len(self.split_tools) >= MAX_SPLIT_JOBS:
                    self.split_tools.pop(next(iter(self.split_tools)))
                self.split_tools[key] = split
        split = self.split_tools.get(key)
        if split is None:
            return out
        pieces = split.feed(str(out.get("text") or ""))
        if out.get("stop"):
            pieces += split.flush()
            self.split_tools.pop(key, None)
        text, calls = [], []
        for kind, piece in pieces:
            if kind == "content":
                text.append(str(piece or ""))
            elif kind == "tool_call" and isinstance(piece, dict):
                calls.append(piece)
        out = {**out, "text": "".join(text)}
        if calls:
            out["tool_calls"] = calls
        return out

    def _split_round_gen(self, payload: bytes | None, sampling: dict, max_new: int, job_id: str | None = None):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        adapter = self._split_mtp
        if adapter is None:  # no MTP head (other models, Inkling, AQD_SPLIT_MTP=0): the old one-token round
            if payload is not None:
                self.ingest_prefill(payload, job_id)
            plain = self._split_state(job_id)
            r = self.decode_step(sampling, job_id)
            if r["stop"]:
                return {"tokens": [], "text": "", "reasoning": "", "stop": True, "send": [], "pos": 0}
            stop = int(max_new) <= 1  # this round's token used the request's last budget slot
            if stop:
                self._drop_split_state(job_id)
            return {"tokens": [r["token"]], "text": r["text"], "reasoning": r["reasoning"], "stop": stop,
                    "send": [] if stop else [r["token"]], "pos": int(plain.seq_len)}
        slot = self._split_state(job_id)
        if slot.last_h is None:
            raise RuntimeError("split_round before ingest_prefill")
        t_in = time.perf_counter()
        if slot.t_out is not None and payload is not None:
            rows_prev = len(slot.drafts) + 1
            w = (t_in - slot.t_out) * 1e3
            slot.wait = {} if slot.wait is None else slot.wait
            slot.wait[rows_prev] = w if rows_prev not in slot.wait else 0.7 * slot.wait[rows_prev] + 0.3 * w
            slot.last_rows = rows_prev  # (stage 1 reuses this field: rows of the request just answered)
        lm = self._logits_from_hidden_post
        if slot.rounds is None:
            apply_sampling_seed(sampling)
            slot.sampler, slot.processors = build_sampler_and_processors(sampling)
            slot.hist = list(slot.prompt_tokens)
            slot.kv_len = int(slot.seq_len)
            slot.rounds = [0, 0, 0]
        job = {"sampler": slot.sampler, "processors": slot.processors}
        if payload is None:
            hp = self._split_post_norm(slot.last_h[:, -1:, :])
            y = self._spec_sample(job, slot.hist, lm(hp)[:, -1, :])
            emitted = [y]
            slot.pend = (hp, [y])
        else:
            handoff = decode_handoff(payload)
            h = handoff_to_mx(handoff, int(handoff.get("hidden_dim") or self.hidden_dim))
            rows = int(h.shape[1])
            drafts = list(slot.drafts)
            if rows != len(drafts) + 1:
                raise RuntimeError(f"split_round: {rows} rows for {len(drafts)} drafts")
            hp, logits = yield ("head", h, slot.caches)
            context = mx.array(slot.hist, dtype=mx.uint32)
            samples = []
            for i in range(rows):
                ctx = mx.concatenate([context, mx.array(drafts[:i], dtype=mx.uint32)]) if i else context
                samples.append(self._spec_sample_lazy(job, ctx, logits[:, i, :]))
            mx.eval(*samples)
            sampled = [int(t.item()) for t in samples]
            n_ok = 0
            while n_ok < len(drafts) and sampled[n_ok] == drafts[n_ok]:
                n_ok += 1
            if adapter is not None and slot.mcache is not None and len(drafts) > 1:
                slot.mcache.trim(len(drafts) - 1)  # chained-draft MTP entries; true positions are re-added next draft
            if n_ok < len(drafts):
                adapter.rollback(slot.caches, rejected=len(drafts) - n_ok, verified=rows)
            slot.rounds[1] += len(drafts)
            slot.rounds[2] += n_ok
            emitted = drafts[:n_ok] + [sampled[n_ok]]
            slot.kv_len += n_ok + 1
            slot.pend = (hp[:, : n_ok + 1, :], emitted)
        slot.rounds[0] += 1
        out, stop, text, reasoning = [], False, [], []
        if slot.reply_split is None:
            slot.reply_split = self._split_reply_split(slot)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        for token in emitted:
            out.append(token)
            slot.hist.append(token)
            slot.generated.append(token)
            if (token in getattr(self, "_eos_ids", ()) or (isinstance(eos, int) and token == eos)
                    or any(seq and slot.hist[-len(seq):] == seq for seq in self._stop_token_seqs)):
                stop = True
                out.pop()
                break
            for kind, piece in slot.reply_split.feed(self.tokenizer.decode([token])):
                (reasoning if kind == "reasoning" else text).append(piece)
            if len(out) >= max(int(max_new), 1):  # max_new: this request's remaining budget
                stop = True
                break
        if stop:
            r = slot.rounds
            log_mlx(f"split: {r[0]} rounds, {len(slot.generated)} tokens, accepted {r[2]}/{r[1]} drafts")
            self._drop_split_state(job_id)
            return {"tokens": out, "text": "".join(text), "reasoning": "".join(reasoning), "stop": True, "send": [], "pos": 0}
        slot.drafts = []
        depth = self._split_pick_depth(slot, (time.perf_counter() - t_in) * 1e3, len(emitted) if payload is not None else 0)
        if adapter is not None and depth > 0:
            if slot.mcache is None:
                slot.mcache = adapter.new_mcache()
            h_in, x_in = slot.pend
            logits_d, un = adapter.draft(h_in, mx.array([x_in], dtype=mx.uint32), slot.mcache)
            dr = [mx.argmax(logits_d, axis=-1).astype(mx.uint32).reshape(1)]
            for _ in range(depth - 1):
                logits_d, un = adapter.draft(un, dr[-1].reshape(1, 1), slot.mcache)
                dr.append(mx.argmax(logits_d, axis=-1).astype(mx.uint32).reshape(1))
            mx.eval(*dr)
            slot.drafts = [int(d.item()) for d in dr]
        slot.t_out = time.perf_counter()
        return {"tokens": out, "text": "".join(text), "reasoning": "".join(reasoning), "stop": False,
                "send": [emitted[-1]] + slot.drafts, "pos": slot.kv_len}

    def _split_pick_depth(self, slot, own_ms: float, verified_rows: int) -> int:
        """Draft depth for the next request. AQD_SPLIT_MTP_DEPTH=auto (default): 2, or 3 once the wait for stage 0's
        rows (round trip + stage 0) passes 15 ms while this stage is not the bottleneck. Measured (c1, 100 Mbps):
        loopback/5 ms d2 best; 20 ms d3 +2%, 50 ms d3 +9%, 250 ms d3 +16%; d5/d7 never better (chained-draft
        acceptance falls off). A busy stage (several jobs, or one GPU shared with stage 0) keeps 2: deeper verify
        rows cost compute there and won 0 in c4 tests. Depth never changes output (lossless verify)."""
        if not getattr(self, "_split_auto", False):
            return self._split_depth
        import collections

        now = time.perf_counter()
        busy = getattr(self, "_split_busy", None)
        if busy is None:
            busy = self._split_busy = collections.deque()
        busy.append((now, own_ms))
        while busy and busy[0][0] < now - 1.0:
            busy.popleft()
        util = sum(ms for _, ms in busy) / 1000.0
        wait = (slot.wait or {}).get(slot.last_rows or 0)
        if wait is not None and wait > 15.0 and util < 0.5:
            return min(3, self._split_kmax)
        return min(2, self._split_kmax)

    def _logits_from_hidden_post(self, hp):
        """lm_head over post-norm hiddens (split_round normalizes once for both the head and the drafts)."""
        if self._qwen4:
            return _qwen4_lm(self.model)(self._inner().hyper_connection_mixer(hp))
        if hasattr(self.model, "lm_head") and self.model.lm_head is not None:
            return self._capped(self.model.lm_head(hp))
        return self._capped(self._inner().embed_tokens.as_linear(hp))

    def probe_costs(self, shapes: list[list[int]], context: int = 512, reps: int = 5) -> list[dict]:
        """Forward cost (ms) of `rows` tokens for each of `seqs` sequences in one call, after a `context`-token
        prompt per sequence, through the loaded model (aqd's kernels included) and its production cache. Forwards
        are issued back to back with `async_eval`, as the engine runs them, so building the next graph overlaps
        the GPU: the cost is total time / `reps` after one warm-up. Positions only advance, so recurrent layers
        need no rollback. Used by `aqd profile ceiling` (layer 2)."""
        import mlx.core as mx

        out = []
        caches: dict[int, list] = {}
        for seqs, rows in shapes:
            cache = caches.get(seqs)
            if cache is None:
                cache = self._make_prompt_cache(None)
                done = 0
                while done < context:
                    n = min(512, context - done)
                    mx.eval(self.model(mx.full((seqs, n), 1000, dtype=mx.int32), cache=cache))
                    done += n
                caches[seqs] = cache
            x = mx.full((seqs, rows), 1000, dtype=mx.int32)
            mx.eval(self.model(x, cache=cache))  # warm-up: compiles kernels for this shape
            t = time.perf_counter()
            y = None
            for _ in range(reps):
                y = self.model(x, cache=cache)
                mx.async_eval(y)
            mx.eval(y)
            ms = (time.perf_counter() - t) * 1000.0 / reps
            out.append({"seqs": int(seqs), "rows": int(rows), "ms": ms})
        return out

    _KL_PROMPTS = (
        "Explain how a refrigerator keeps food cold, step by step.",
        "Write a Python function that returns the n-th Fibonacci number, with a short docstring.",
        "Summarise the causes of the French Revolution in one paragraph.",
        "A train leaves at 3:15 pm and travels 210 km at 84 km/h. When does it arrive? Show the working.",
    )

    def kl_score(self, ref_path: str, write_ref: bool, new_tokens: int = 64) -> dict:
        """Log-probs of a fixed greedy continuation of four prompts, stepped through the production cache one row
        at a time (the decode path) and four rows at a time (the verify path). With `write_ref`, generate the
        continuations greedily and save tokens and log-probs to `ref_path` as the reference; the 1-row vs 4-row
        KL of the reference is the noise floor. Otherwise teacher-force the reference tokens and return the mean
        KL(reference || this load) per path and top-1 agreement. Used by `aqd profile tune` to gate settings
        whose output differs at rounding level."""
        import mlx.core as mx
        import numpy as np

        def prefill(ids):
            cache = self._make_prompt_cache(None)
            if ids:
                mx.eval(self.model(mx.array([ids], dtype=mx.int32), cache=cache))
            return cache

        def logprobs(logits):
            lp = logits.astype(mx.float32)
            lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
            mx.eval(lp)
            return np.array(lp)

        def forced(ids, cont, rows):
            cache = prefill(ids[:-1])
            seq = [ids[-1]] + list(cont[:-1])
            out = [logprobs(self.model(mx.array([seq[i:i + rows]], dtype=mx.int32), cache=cache)[0])
                   for i in range(0, len(seq), rows)]
            return np.concatenate(out)

        def greedy(ids):
            cache = prefill(ids[:-1])
            t, cont = ids[-1], []
            for _ in range(new_tokens):
                lp = logprobs(self.model(mx.array([[t]], dtype=mx.int32), cache=cache)[0])
                t = int(lp[-1].argmax())
                cont.append(t)
            return cont

        def kl(p, q):
            p64, q64 = p.astype(np.float64), q.astype(np.float64)
            return (np.exp(p64) * (p64 - q64)).sum(-1)

        prompts = [list(self.tokenizer.encode(t)) for t in self._KL_PROMPTS]
        if write_ref:
            conts = [greedy(ids) for ids in prompts]
            lp1 = np.stack([forced(ids, c, 1) for ids, c in zip(prompts, conts)])
            lp4 = np.stack([forced(ids, c, 4) for ids, c in zip(prompts, conts)])
            np.savez(ref_path, tokens=np.array(conts, dtype=np.int64), lp1=lp1, lp4=lp4)
            return {"floor_kl": float(kl(lp1, lp4).mean()),
                    "floor_top1": float((lp1.argmax(-1) == lp4.argmax(-1)).mean())}
        ref = np.load(ref_path)
        conts = ref["tokens"].tolist()
        out = {}
        for rows, name in ((1, "lp1"), (4, "lp4")):
            got = np.stack([forced(ids, c, rows) for ids, c in zip(prompts, conts)])
            r = ref[name]
            out[f"kl{rows}"] = float(kl(r, got).mean())
            out[f"top1_{rows}"] = float((r.argmax(-1) == got.argmax(-1)).mean())
        return out

    def decode_rows(self, tokens: list[int], pos: int, job_id: str | None = None) -> bytes:
        """Stage 0: run `tokens` (1..8 ids) from position `pos`. A `pos` behind this stage's length means stage 1
        rejected the tail of the previous rows: drop them first (KV trim + recurrent snapshot)."""
        return self._split_drive([self._decode_rows_gen(tokens, pos, job_id)])[0]

    def _decode_rows_gen(self, tokens: list[int], pos: int, job_id: str | None = None):
        import mlx.core as mx
        from mlx_lm.models.cache import KVCache

        slot = self._split_state(job_id)
        stub = os.environ.get("AQD_SPLIT_STUB", "")
        t_call = time.perf_counter()
        if stub.startswith("replay:"):
            return self._split_stub_replay(stub[7:], slot, tokens, int(pos), t_call)
        if slot.caches is None:
            slot.caches = self._new_cache()
        pos, have = int(pos), int(slot.seq_len)
        if pos < have:
            rejected, verified = have - pos, int(slot.last_rows)
            kept = verified - rejected
            if not 0 < kept < verified:
                raise RuntimeError(f"decode_rows: cannot roll back {rejected} of {verified} rows")
            rollback_caches(slot.caches, rejected, verified)
        elif pos > have:
            raise RuntimeError(f"decode_rows: position {pos} ahead of stage length {have}")
        rows = len(tokens)
        if rows > 1 and not self._split_rows:
            raise RuntimeError("decode_rows: multi-row requests need the verify kernels")
        h = self._embed([int(t) for t in tokens])
        h = yield ("rows", h, slot.caches)
        hidden = mx_to_wire(h[0])
        slot.seq_len = pos + rows
        slot.last_rows = rows
        payload = encode_handoff(
            flags=FLAG_DECODE_BOUNDARY,
            seq_len=slot.seq_len,
            hidden_dim=self.hidden_dim,
            chunk_start=pos,
            chunk_len=rows,
            hiddens=hidden,
        )
        if stub.startswith("record:"):
            self._split_stub_record(stub[7:], slot, tokens, pos, payload, time.perf_counter() - t_call)
        return payload

    @staticmethod
    def _split_stub_key(slot, tokens, pos: int) -> str:
        import hashlib

        prompt = hashlib.sha1(",".join(map(str, slot.prompt_tokens)).encode()).hexdigest()[:16]
        return f"{prompt}_{pos}_{'-'.join(map(str, tokens))}"

    def _split_stub_record(self, root: str, slot, tokens, pos: int, payload: bytes, seconds: float) -> None:
        """Test only (AQD_SPLIT_STUB=record:DIR): keep this reply and how long it took, keyed by prompt/pos/ids."""
        d = Path(root)
        d.mkdir(parents=True, exist_ok=True)
        key = self._split_stub_key(slot, tokens, pos)
        (d / f"{key}.bin").write_bytes(struct.pack("<d", seconds) + payload)

    def _split_stub_replay(self, root: str, slot, tokens, pos: int, t_start: float | None = None) -> bytes:
        """Test only (AQD_SPLIT_STUB=replay:DIR): answer from a recording after sleeping as long as the real call
        took, without touching the GPU, so stage 0 behaves like a second machine. Greedy runs follow the recorded
        token paths; a miss is an error (the run diverged from the recording)."""
        t_start = time.perf_counter() if t_start is None else t_start
        path = Path(root) / f"{self._split_stub_key(slot, tokens, pos)}.bin"
        if not path.exists():
            raise RuntimeError(f"split stub: no recording for {path.name}")
        blob = path.read_bytes()
        (seconds,) = struct.unpack_from("<d", blob, 0)
        end = t_start + seconds  # precise: plain sleep overshoots ~50% at these lengths here; short sleeps + spin
        while (left := end - time.perf_counter()) > 0:
            if left > 0.003:
                time.sleep(left / 3)
        slot.seq_len = pos + len(tokens)
        slot.last_rows = len(tokens)
        return blob[8:]

    def decode_boundary(
        self, token: int, pos: int, job_id: str | None = None
    ) -> bytes:
        import mlx.core as mx

        slot = self._split_state(job_id)
        if slot.caches is None:
            slot.caches = self._new_cache()
        h = self._embed([int(token)])
        h = self._run_layers(h, slot.caches)
        mx.eval(h)
        hidden = mx_to_wire(h[0])
        slot.seq_len = int(pos) + 1
        return encode_handoff(
            flags=FLAG_DECODE_BOUNDARY,
            seq_len=slot.seq_len,
            hidden_dim=self.hidden_dim,
            chunk_start=int(pos),
            chunk_len=1,
            hiddens=hidden,
        )

    def decode_step(self, sampling: dict, job_id: str | None = None) -> dict:
        import mlx.core as mx

        slot = self._split_state(job_id)
        h = slot.last_h
        if h is None:
            raise RuntimeError("decode_step before ingest_prefill")
        if slot.block_states is not None:
            self._inkling_blocks = slot.block_states
        apply_sampling_seed(sampling)
        logits = self._logits_from_hidden(h)
        mx.eval(logits)
        row = logits[0, -1]
        sampler, _processors = build_sampler_and_processors(sampling)
        if sampler is not None:
            try:
                token = int(sampler(row[None]).item())
            except Exception:
                token = int(mx.argmax(row).item())
        else:
            temp = float(sampling.get("temperature") or 0.0)
            if temp <= 1e-5:
                token = int(mx.argmax(row).item())
            else:
                token = int(mx.random.categorical(row / temp).item())
        raw = self.tokenizer.decode([token])
        if slot.reply_split is None:
            slot.reply_split = self._split_reply_split(slot)
        pieces = slot.reply_split.feed(raw)
        text = "".join(piece for kind, piece in pieces if kind == "content")
        reasoning = "".join(piece for kind, piece in pieces if kind == "reasoning")
        slot.generated.append(token)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        stop = token in getattr(self, "_eos_ids", ()) or (isinstance(eos, int) and token == eos)
        if stop:
            self._drop_split_state(job_id)
        return {
            "token": token,
            "text": text,
            "reasoning": reasoning,
            "stop": stop,
        }

ENGINE = MlxEngine()

def _b64(payload: bytes) -> str:
    import base64

    return base64.b64encode(payload).decode("ascii")

def _unb64(text: str) -> bytes:
    import base64

    return base64.b64decode(text.encode("ascii"))

def emit_done_then_cache(done_body: dict, cache, cache_tokens: list[int] | None) -> None:
    """Tell the client the turn is finished, then snapshot the cache.

    The done line carries the token counts and the parsed reply. The cache
    file is a second copy for the session store, so it follows on its own line.
    """
    body = dict(done_body)
    body["cache_follows"] = cache_tokens is not None
    emit(body)
    if cache_tokens is None:
        return
    cached = {"id": body.get("id"), "event": "cache", "cache_tokens": cache_tokens}
    kv = cache_to_b64(cache)
    if kv:
        cached["cache_kv_b64"] = kv
    emit(cached)

def emit(obj: dict) -> None:
    if _TIMING and obj.get("event") in ("token", "prefill", "done") and obj.get("id") not in _TIMED:
        _TIMED.add((obj.get("id"), obj.get("event")))
        log_mlx(f"timing emit {obj.get('event')} id={obj.get('id')} t={time.time():.4f}")
    if _TIMING:
        _t = time.perf_counter()
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
    if _TIMING and (time.perf_counter() - _t) > 0.002:
        log_mlx(f"timing SLOW stdout write {(time.perf_counter() - _t) * 1e3:.1f} ms event={obj.get('event')}")


_TIMED: set = set()

def build_parsed_message(accum: dict) -> dict:
    content = "".join(accum.get("content") or [])
    reasoning = "".join(accum.get("reasoning") or [])
    tool_calls = list(accum.get("tool_calls") or [])
    # Drop streaming-only index for the final message payload.
    cleaned = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        entry = {k: v for k, v in call.items() if k != "index"}
        cleaned.append(entry)
    finish_reason = "tool_calls" if cleaned else "stop"
    parsed: dict = {"finish_reason": finish_reason}
    if content:
        parsed["content"] = content
    if reasoning:
        parsed["reasoning_content"] = reasoning
    if cleaned:
        parsed["tool_calls"] = cleaned
    return parsed

def emit_generation_pieces(
    pieces: list[tuple[str, object]],
    tool_split: ToolCallSplit | None,
    req_id: int,
    extract_reasoning: bool,
    accum: dict,
    flush_tools: bool = False,
) -> None:
    """Emit think + tool-split pieces and accumulate for final parsed message."""
    stream: list[tuple[str, object]] = list(pieces)
    if flush_tools and tool_split is not None:
        stream.extend(tool_split.flush())

    def emit_content(text: str) -> None:
        if not text:
            return
        emit({"id": req_id, "event": "token", "text": text})
        accum.setdefault("content", []).append(text)

    def emit_tool(call: dict) -> None:
        # OpenAI streaming requires delta.tool_calls to be an array.
        emit({"id": req_id, "event": "token", "tool_calls": [call]})
        accum.setdefault("tool_calls", []).append(call)

    for kind, piece in stream:
        if kind == "reasoning":
            text = str(piece or "")
            if not text:
                continue
            if not extract_reasoning:
                emit_content(text)
                continue
            emit({"id": req_id, "event": "token", "text": text, "reasoning": True})
            accum.setdefault("reasoning", []).append(text)
            continue
        if kind == "tool_call" and isinstance(piece, dict):
            emit_tool(piece)
            continue
        if kind != "content":
            continue
        text = str(piece or "")
        if not text:
            continue
        # Flushed tool-split content is already outside markers — don't re-feed.
        if flush_tools or tool_split is None or not tool_split.enabled:
            emit_content(text)
            continue
        for sk, sp in tool_split.feed(text):
            if sk == "content":
                emit_content(str(sp or ""))
            elif sk == "tool_call" and isinstance(sp, dict):
                emit_tool(sp)

_TIMING = os.environ.get("AQD_TIMING") == "1"


def handle(req: dict) -> None:
    cmd = req.get("cmd")
    req_id = req.get("id")
    if _TIMING:
        log_mlx(f"timing recv cmd={cmd} id={req_id} t={time.time():.4f}")
    if cmd == "load":
        result = ENGINE.load(
            req["path"],
            req.get("model_id"),
            int(req.get("layer_start") or 0),
            int(req.get("layer_end") or 0),
            req.get("draft_path"),
            int(req["kv_bits"]) if req.get("kv_bits") else None,
        )
        emit({"id": req_id, "ok": True, **result})
        return
    if cmd == "generate":
        tools = req.get("tools")
        tool_choice = req.get("tool_choice")
        reasoning = req.get("reasoning") or {}
        extract_reasoning = reasoning.get("extract_reasoning")
        if extract_reasoning is None:
            extract_reasoning = req.get("extract_reasoning")
        if extract_reasoning is None:
            extract_reasoning = True
        chat_template_kwargs = reasoning.get("chat_template_kwargs")
        if chat_template_kwargs is None:
            chat_template_kwargs = req.get("chat_template_kwargs")
        try:
            common = dict(
                messages=req.get("messages") or [],
                max_tokens=int(req.get("max_tokens") or 256),
                sampling=req.get("sampling") or {},
                req_id=int(req_id),
                enable_thinking=bool(
                    reasoning.get("enable_thinking", req.get("enable_thinking"))
                ),
                session_id=req.get("session_id") or req.get("cache_key"),
                kv_bits=int(req["kv_bits"]) if req.get("kv_bits") else None,
                tools=tools,
                tool_choice=tool_choice,
                extract_reasoning=bool(extract_reasoning),
                chat_template_kwargs=chat_template_kwargs
                if isinstance(chat_template_kwargs, dict)
                else None,
                cache_kv_b64=req.get("cache_kv_b64"),
                cache_tokens=req.get("cache_tokens"),
                export_cache=bool(req.get("export_cache")),
            )
            if ENGINE.draft_model is not None:
                ENGINE.generate(**common, job_id=req.get("job_id"))
            else:
                ENGINE.submit_generate(**common, job_id=req.get("job_id"))
        except ToolChoiceError as exc:
            emit({"id": req_id, "ok": False, "error": str(exc)})
        return
    if cmd == "tokenize":
        tools = req.get("tools")
        tool_choice = req.get("tool_choice")
        reasoning = req.get("reasoning") or {}
        chat_template_kwargs = reasoning.get("chat_template_kwargs")
        if chat_template_kwargs is None:
            chat_template_kwargs = req.get("chat_template_kwargs")
        try:
            messages, active_tools, choice_wire = prepare_tools_request(
                req.get("messages") or [], tools, tool_choice
            )
            tokens = ENGINE.tokenize_messages(
                messages,
                enable_thinking=bool(
                    reasoning.get("enable_thinking", req.get("enable_thinking"))
                ),
                tools=active_tools,
                tool_choice=choice_wire,
                chat_template_kwargs=chat_template_kwargs
                if isinstance(chat_template_kwargs, dict)
                else None,
            )
            emit({"id": req_id, "ok": True, "tokens": tokens})
        except ToolChoiceError as exc:
            emit({"id": req_id, "ok": False, "error": str(exc)})
        return
    if cmd == "cancel":
        ENGINE.cancel_job(req.get("job_id"), req.get("generate_id"))
        emit({"id": req_id, "ok": True})
        return
    if cmd == "prefill_export":
        tools = req.get("tools")
        tool_choice = req.get("tool_choice")
        reasoning = req.get("reasoning") or {}
        kwargs = reasoning.get("chat_template_kwargs")
        try:
            ENGINE.prefill_export(
                req.get("messages") or [],
                int(req.get("chunk_size") or 64),
                int(req_id),
                req.get("job_id"),
                tools=tools,
                tool_choice=tool_choice,
                enable_thinking=bool(reasoning.get("enable_thinking", False)),
                chat_template_kwargs=kwargs if isinstance(kwargs, dict) else None,
            )
        except ToolChoiceError as exc:
            emit({"id": req_id, "ok": False, "error": str(exc)})
        return
    if cmd == "ingest_prefill":
        result = ENGINE.ingest_prefill(_unb64(req["handoff_b64"]), req.get("job_id"))
        emit({"id": req_id, "ok": True, **result})
        return
    if cmd == "decode_boundary":
        payload = ENGINE.decode_boundary(
            int(req["token"]), int(req["pos"]), req.get("job_id")
        )
        emit({"id": req_id, "ok": True, "handoff_b64": _b64(payload)})
        return
    if cmd == "split_round":
        b64 = req.get("handoff_b64")
        result = ENGINE.split_round(_unb64(b64) if b64 else None, req.get("sampling") or {},
                                    int(req.get("max_new") or 1), req.get("job_id"))
        emit({"id": req_id, "ok": True, **ENGINE.split_tool_pass(req, result)})
        return
    if cmd == "probe_costs":
        result = ENGINE.probe_costs(req["shapes"], int(req.get("context") or 512), int(req.get("reps") or 5))
        emit({"id": req_id, "ok": True, "costs": result})
        return
    if cmd == "kl_score":
        result = ENGINE.kl_score(str(req["ref_path"]), bool(req.get("write_ref")), int(req.get("new_tokens") or 64))
        emit({"id": req_id, "ok": True, **result})
        return
    if cmd == "decode_rows":
        payload = ENGINE.decode_rows([int(t) for t in req["tokens"]], int(req["pos"]), req.get("job_id"))
        emit({"id": req_id, "ok": True, "handoff_b64": _b64(payload)})
        return
    raise RuntimeError(f"unknown cmd {cmd}")

def main() -> None:
    import select

    exclusive_q: list[dict] = []

    stdin_fd = sys.stdin.fileno()
    pending = bytearray()
    stdin_eof = False

    def next_line(block: bool) -> str | None:
        # select() sees only the fd, not Python's readline buffer, so several
        # requests arriving in one pipe read would sit unread until the batch
        # drained. Keep our own byte buffer and only wait on the fd when it
        # holds no complete line.
        nonlocal stdin_eof
        while True:
            nl = pending.find(b"\n")
            if nl >= 0:
                raw = bytes(pending[: nl + 1])
                del pending[: nl + 1]
                return raw.decode("utf-8")
            if stdin_eof:
                if pending:
                    raw = bytes(pending)
                    pending.clear()
                    return raw.decode("utf-8")
                return ""
            if not block:
                ready, _, _ = select.select([stdin_fd], [], [], 0)
                if not ready:
                    return None
            chunk = os.read(stdin_fd, 1 << 16)
            if not chunk:
                stdin_eof = True
            else:
                pending.extend(chunk)

    def read_req(block: bool) -> dict | None:
        line = next_line(block)
        if line is None:
            return None
        if line == "":
            return {"cmd": "_eof"}
        line = line.strip()
        if not line:
            return None
        return json.loads(line)

    def emit_err(req: dict, exc: Exception) -> None:
        if is_memory_error(exc):
            log_mlx(f"out of memory: {exc}")
            clear_metal_cache()
        emit(
            {
                "id": req.get("id"),
                "ok": False,
                "error": str(exc),
                "trace": traceback.format_exc(),
            }
        )

    def service_control() -> None:
        while True:
            try:
                nxt = read_req(block=False)
            except Exception as exc:
                emit_err({"id": None}, exc)
                return
            if nxt is None:
                return
            if nxt.get("cmd") == "_eof":
                ENGINE.stop_requested = True
                return
            cmd = nxt.get("cmd")
            try:
                if cmd == "cancel" or not ENGINE.generating:
                    handle(nxt)
                else:
                    exclusive_q.append(nxt)
            except Exception as exc:
                emit_err(nxt, exc)

    ENGINE.poll_control = service_control
    threading.Thread(target=memory_watchdog, name="mlx-progress", daemon=True).start()
    split_batch = _setting("AQD_SPLIT_BATCH") not in ("0", "false", "no")

    def gather_split(first: dict) -> list[dict]:
        """Split rounds of other jobs already waiting on stdin join `first` (their callers are blocked on replies,
        so whatever has arrived is all there is): one stacked forward pass serves them all. Anything else read
        here waits in exclusive_q, in order."""
        cmd, group, seen = first.get("cmd"), [first], {first.get("job_id")}
        while True:
            try:
                nxt = read_req(block=False)
            except Exception as exc:
                emit_err({"id": None}, exc)
                break
            if nxt is None:
                break
            if nxt.get("cmd") == "_eof":
                ENGINE.stop_requested = True
                break
            if nxt.get("cmd") == cmd and nxt.get("job_id") not in seen:
                group.append(nxt)
                seen.add(nxt.get("job_id"))
            else:
                exclusive_q.append(nxt)
        return group

    trace = {"n": 0, "reqs": 0, "single": 0} if os.environ.get("AQD_SPLIT_TRACE") else None

    def trace_split(size: int) -> None:  # AQD_SPLIT_TRACE=1: how many requests each forward pass served
        if trace is None:
            return
        trace["n"] += 1
        trace["reqs"] += size
        trace["single"] += size == 1
        if trace["n"] % 64 == 0:
            log_mlx(f"split batching: {trace['reqs'] / trace['n']:.2f} requests per pass, "
                    f"{trace['single'] / trace['n']:.0%} alone (last 64)")
            trace.update(n=0, reqs=0, single=0)

    def handle_split_group(group: list[dict]) -> None:
        trace_split(len(group))
        try:
            run_split_group(group)
        except Exception as exc:  # every caller is blocked on its reply
            for r in group:
                emit_err(r, exc)

    def run_split_group(group: list[dict]) -> None:
        if group[0].get("cmd") == "split_round":
            outs = ENGINE.split_rounds([
                (_unb64(r["handoff_b64"]) if r.get("handoff_b64") else None, r.get("sampling") or {},
                 int(r.get("max_new") or 1), r.get("job_id")) for r in group])
        else:
            outs = ENGINE.decode_rows_many([
                ([int(t) for t in r["tokens"]], int(r["pos"]), r.get("job_id")) for r in group])
        for r, out in zip(group, outs):
            if isinstance(out, tuple):
                exc, trace = out
                if is_memory_error(exc):
                    log_mlx(f"out of memory: {exc}")
                    clear_metal_cache()
                emit({"id": r.get("id"), "ok": False, "error": str(exc), "trace": trace})
            elif r.get("cmd") == "split_round":
                emit({"id": r.get("id"), "ok": True, **ENGINE.split_tool_pass(r, out)})
            else:
                emit({"id": r.get("id"), "ok": True, "handoff_b64": _b64(out)})

    while True:
        if ENGINE.stop_requested:
            break
        busy = ENGINE.has_batch_jobs()
        if not busy and not exclusive_q and pending.find(b"\n") < 0 and not stdin_eof:
            pool = getattr(ENGINE, "prefix_pool", None)
            if pool is not None and pool.has_unflushed():
                ready, _, _ = select.select([stdin_fd], [], [], 2.0)
                if not ready:
                    t0 = time.perf_counter()
                    pool.flush_one()
                    log_mlx(f"prefix pool flushed to disk in {time.perf_counter() - t0:.2f}s")
                    continue
        # Never block on stdin while queued commands wait: their callers are blocked on the
        # reply, so nothing new may arrive and the queue would never drain (deadlock).
        req = read_req(block=not busy and not exclusive_q)
        if req is not None and req.get("cmd") == "_eof":
            break
        if req is not None:
            cmd = req.get("cmd")
            try:
                # tokenize is pure CPU and runs between batch steps. Queuing it made every new
                # request wait for all in-flight generations to finish before it could start.
                # tokenize is pure CPU and runs between batch steps. Queuing it made every new
                # request wait for all in-flight generations to finish before it could start.
                if busy and cmd not in {"generate", "cancel", "tokenize", None}:
                    exclusive_q.append(req)
                elif split_batch and cmd in ("split_round", "decode_rows") and len(group := gather_split(req)) > 1:
                    handle_split_group(group)
                else:
                    if cmd in ("split_round", "decode_rows"):
                        trace_split(1)
                    handle(req)
                    if _TIMING:
                        log_mlx(f"timing handled cmd={cmd} t={time.time():.4f}")
            except Exception as exc:
                if is_memory_error(exc):
                    log_mlx(f"out of memory: {exc}")
                    clear_metal_cache()
                emit_err(req, exc)
        if ENGINE.has_batch_jobs():
            try:
                if _TIMING:
                    _tp = time.perf_counter()
                    ENGINE.pump()
                    log_mlx(f"timing pump {(time.perf_counter() - _tp) * 1e3:.1f} ms jobs={len(ENGINE.jobs)} spec={ENGINE.spec is not None}")
                else:
                    ENGINE.pump()
            except Exception as exc:
                if is_memory_error(exc):
                    log_mlx(f"out of memory: {exc}")
                    clear_metal_cache()
                for job in list(ENGINE.jobs.values()):
                    emit(
                        {
                            "id": job.get("req_id"),
                            "ok": False,
                            "error": str(exc),
                            "trace": traceback.format_exc(),
                        }
                    )
                ENGINE.jobs.clear()
        elif exclusive_q:
            queued = exclusive_q.pop(0)
            try:
                handle(queued)
            except Exception as exc:
                emit_err(queued, exc)

if __name__ == "__main__":
    main()
