# Contributing to `aqd`

Thanks for helping. This guide covers building aqd from source, running the tests, and what a pull request needs.

## Before you start

- For anything larger than a small fix, open an issue first so we can agree on the approach.
- Security problems go through [SECURITY.md](SECURITY.md), not a public issue.
- By contributing you agree that your contribution is licensed under this repository's [LICENSE](LICENSE).

## Bugs and feature requests

[Open an issue](https://github.com/supermodel-labs/aqd/issues/new) for bug reports and technical improvements. Search the existing issues first. If one already covers it, add your details there.

For a bug, include:

- What you ran and what happened, with the full output (set `RUST_LOG=debug` for more detail).
- What you expected instead.
- `aqd --version`, your OS and machine (for example, macOS 26 on an M4 Max with 64 GB).
- The model and its format (GGUF or MLX), and whether it ran locally, on a LAN or split.

For a feature request, describe the problem you want solved and how you would use the feature, not just the change you have in mind.

## Build from source

You need:

- Rust, stable (`rustup` recommended).
- An Apple silicon Mac with macOS 15 or later. aqd does not build for other platforms yet.
- CMake and the Xcode Command Line Tools (`xcode-select --install`), for llama.cpp.
- For MLX models: `curl` and network access, to fetch a standalone Python and the MLX packages.

```bash
git clone https://github.com/supermodel-labs/aqd.git
cd aqd
cargo build -p aqd --release          # target/release/aqd
```

The llama.cpp engine builds with Metal.

MLX models need the MLX runtime next to the binary. Bundle it once per build folder:

```bash
scripts/bundle-mlx-sidecar.sh target/release/mlx-sidecar     # or target/debug/mlx-sidecar for debug builds
```

aqd looks for `mlx-sidecar/` beside its own binary and says where it looked if it is missing.

## Run the tests

```bash
cargo test --workspace
```

The MLX engine's Python tests run with the bundled Python:

```bash
cd crates/runtime-mlx/python
for t in test_mlx_engine_config test_mlx_split test_mlx_quant test_mlx_chat test_mlx_convert test_mlx_mtp test_mlx_split_parity test_mlx_mtp_lossless; do
  ../../../target/release/mlx-sidecar/bin/python3 -m unittest -q "$t"
done
```

`test_mlx_split_parity` and `test_mlx_mtp_lossless` run every architecture the engine serves, from the tiny random packages in `tiny_models.py`: a split must decode exactly like the whole model, and drafting must not change the output. Supporting a new architecture means adding it to `tiny_models.ARCHS`.

Changes to inference also need a real run. Serve a small model (see [docs/getting-started.md](docs/getting-started.md)) and send it a few requests; for split changes, run an `aqd lan` gateway with two `--split` workers on one machine.

## Development builds

`cargo build -p aqd --features dev-overrides` lets `AQD_*` tuning variables override a machine's profile, and turns on the development switches. Use it for benchmarking and experiments, never for releases.

## Pull requests

- Keep each pull request to one change, with a short description of what it changes and why.
- `cargo test --workspace` passes, and `cargo build -p aqd --release` builds without warnings.
- Add or update tests for behaviour you change.
- User-facing text (messages, `--help`, docs) is short and plain, and names no internal systems.
- Add a line under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for anything a user would notice.

## Vendored code

`third-party/` holds patched copies of llama.cpp, llama-cpp-rs and iroh-base. [third-party/README.md](third-party/README.md) lists each patch. Change those files only when the patch requires it, and update that list.

## Releases

Maintainers release by tagging `vX.Y.Z` on `main`. The release workflow builds the macOS archive and publishes it with a `SHA256SUMS` file.
