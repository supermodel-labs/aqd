<div align="center">

<h1 align="center"><img src="docs/assets/aquaduck-logo.png" alt="Aquaduck logo" width="48" height="48" align="absmiddle"> Aquaduck CLI</h1>

The official CLI for Aquaduck

[Quickstart](#quickstart) • [Install](#install) • [About](#about) • [Repository layout](#repository-layout) • [Contributing](#contributing) • [License](#license)

[![docs: online](https://img.shields.io/badge/docs-online-blue)](docs/getting-started.md) [![release](https://img.shields.io/github/v/release/supermodel-labs/aqd)](https://github.com/supermodel-labs/aqd/releases) [![tuning: 70 settings](https://img.shields.io/badge/tuning-70%20settings-blueviolet)](crates/profile/defaults.toml) [![Discord](https://img.shields.io/badge/discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/KAFeZhT4vG)

</div>

## Quickstart

```bash
aqd models download aquaduck/Ornith-1.5-9B-GGUF
aqd join --model ornith-ai/ornith-1.5-9b
```

Then, from another terminal:

```bash
curl http://127.0.0.1:3716/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"ornith-ai/ornith-1.5-9b","messages":[{"role":"user","content":"Hello"}]}'
```

[docs/getting-started.md](docs/getting-started.md) covers GGUF models, LANs, Aquaduck networks and tuning.

## Install

On an Apple silicon Mac with macOS 15 or later:

```bash
curl -fsSL https://aquaduck.ai/install.sh | sh
```

It installs the latest release. Running it again upgrades `aqd`. Or download the archive for your platform from [Releases](https://github.com/supermodel-labs/aqd/releases):

| Platform | Archive |
| --- | --- |
| macOS 15+, Apple silicon | `aqd-aarch64-apple-darwin.tar.gz` (includes `mlx-sidecar/`, the MLX runtime) |

Extract it and keep `mlx-sidecar/` in the same folder as `aqd`. To build from source, see [CONTRIBUTING.md](CONTRIBUTING.md).

## About

aqd runs language models on your own machines and serves them through an OpenAI-compatible API. One command serves a model on this machine. The same command can join a LAN of your own machines or an Aquaduck network, and a model too large for one machine can be split across two.

- **Local**: `aqd join --model <id>` serves `/v1/chat/completions` on `127.0.0.1:3716`.
- **LAN**: `aqd lan` starts a gateway. Other machines join it with the key it prints, and callers use one API key.
- **Aquaduck networks**: after `aqd login`, `aqd join --target public` (or `team`, or `env`) serves to that network. 
- **Engines**: [llama.cpp](https://github.com/ggml-org/llama.cpp) for GGUF models, and [MLX](https://github.com/ml-explore/mlx) for MLX models.
- **Split models**: a model packaged in two halves runs as two pipeline stages on two machines (`--split 0` and `--split 1`).
- **Tuning**: `aqd profile` measures and tunes engine settings for this machine and model.

## Repository layout

| Path | What it is |
| --- | --- |
| `aqd/` | The `aqd` command |
| `crates/worker` | The worker that `aqd join` runs: enrollment, jobs, the local `/v1` server |
| `crates/coordinator` | Planning, admission and scheduling; `aqd lan` runs it as a LAN gateway |
| `crates/runtime-llama`, `crates/runtime-mlx` | The llama.cpp and MLX engines |
| `crates/model-package` | Model package manifests (`model-package.json`) and weight hashes |
| `crates/gguf-shard` | Splits a GGUF into layer slices |
| `crates/profile`, `crates/hardware` | Tuning profiles and machine detection |
| `crates/proto`, `crates/crypto`, `crates/control-wire`, `crates/stage-wire` | Wire types, signing and identities, and the transports between gateway, workers and stages |
| `third-party/` | Patched llama.cpp, llama-cpp-rs and iroh-base (see [third-party/README.md](third-party/README.md)) |

## Contributing

Bug reports, fixes and improvements are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) covers building from source, running the tests and opening a pull request.

> [!TIP]
> If aqd is useful to you, please ⭐ star the repository. It helps others find it.

## License

aqd is licensed under [MITNC-1.0](LICENSE). Third-party code in `third-party/` keeps its own licenses; see [NOTICE](NOTICE).
