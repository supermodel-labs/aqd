#!/usr/bin/env bash
# Bundle a relocatable CPython + mlx-lm next to the aqd binary so MLX serving
# does not require a user-installed Python.
#
# Usage: scripts/bundle-mlx-sidecar.sh [dest]
# Default dest: $REPO/target/release/mlx-sidecar
# For release builds (`cargo run -p aqd --release`): scripts/bundle-mlx-sidecar.sh target/release/mlx-sidecar
# For debug builds (`cargo run -p aqd`): scripts/bundle-mlx-sidecar.sh target/debug/mlx-sidecar
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/target/release/mlx-sidecar}"

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "MLX sidecar is macOS-only; skipping bundle" >&2
  exit 0
fi
if [[ "$(uname -m)" != "arm64" ]]; then
  echo "MLX sidecar requires Apple Silicon; skipping bundle" >&2
  exit 0
fi

STANDALONE_TAG="20260310"
PY_VERSION="3.12.13"
ARCHIVE="cpython-${PY_VERSION}+${STANDALONE_TAG}-aarch64-apple-darwin-install_only_stripped.tar.gz"
URL="https://github.com/astral-sh/python-build-standalone/releases/download/${STANDALONE_TAG}/${ARCHIVE}"
REQ="$ROOT/crates/runtime-mlx/python/requirements-runtime.txt"
ENGINE="$ROOT/crates/runtime-mlx/python/mlx_engine.py"

if [[ ! -f "$REQ" || ! -f "$ENGINE" ]]; then
  echo "missing MLX sidecar sources under crates/runtime-mlx/python" >&2
  exit 1
fi

WORKDIR="$(mktemp -d)"
trap 'rm -rf "$WORKDIR"' EXIT

echo "Downloading relocatable CPython ${PY_VERSION} (${STANDALONE_TAG})..."
curl -L --fail --retry 3 -o "$WORKDIR/$ARCHIVE" "$URL"
mkdir -p "$WORKDIR/extract"
tar -xzf "$WORKDIR/$ARCHIVE" -C "$WORKDIR/extract"
SRC="$WORKDIR/extract/python"
if [[ ! -x "$SRC/bin/python3" ]]; then
  echo "unexpected python-build-standalone layout (missing bin/python3)" >&2
  exit 1
fi

mkdir -p "$(dirname "$DEST")"
rm -rf "$DEST"
cp -a "$SRC" "$DEST"
# Absolute from here on: the import check below runs from inside DEST, and callers often pass a relative path.
DEST="$(cd "$DEST" && pwd)"

PYTHON="$DEST/bin/python3"
echo "Installing MLX runtime into $DEST..."
"$PYTHON" -m pip install --upgrade pip
"$PYTHON" -m pip install -r "$REQ"
cp "$ENGINE" "$DEST/mlx_engine.py"
# Modules the engine imports from its own folder: split geometry (Inkling splits) and packed quantization.
cp "$ROOT/crates/runtime-mlx/python/mlx_split.py" "$ROOT/crates/runtime-mlx/python/mlx_quant.py" "$DEST/"

(cd "$DEST" && "$PYTHON" -c "import numpy, mlx, mlx_lm, mlx_split, mlx_quant; print('mlx sidecar ok')")
# Stamp last, once the install works: aqd compares it with its own requirements and updates a stale sidecar.
cp "$REQ" "$DEST/requirements-runtime.txt"
echo "Bundled MLX sidecar -> $DEST"
