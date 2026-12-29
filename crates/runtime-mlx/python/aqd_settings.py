"""For tools and tests that import mlx_engine without aqd: set every tuning setting the way aqd does at launch.

aqd passes each setting as AQD_<KEY> (the profile's value, else the default from crates/profile/defaults.toml); the
engine holds no defaults. Without aqd, the model-independent defaults; a setting already in the environment wins.
Import this before mlx_engine.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

_DEFAULTS = Path(__file__).resolve().parents[2] / "profile" / "defaults.toml"


def _render(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, list):
        return ",".join(_render(v) for v in value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


for _key, _entry in tomllib.loads(_DEFAULTS.read_text(encoding="utf-8")).items():
    _value = _entry.get("mlx", _entry.get("default"))
    if _value is None or _value == "computed":
        continue
    os.environ.setdefault("AQD_" + _key.upper(), _render(_value))
