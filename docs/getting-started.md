# Getting started with `aqd`

This guide installs aqd, serves a model on one machine, then shows a LAN of your own machines, Aquaduck networks and tuning. Every command takes `--help`.

## 1. Install

aqd runs on Apple silicon Macs with macOS 15 or later, with Linux and Windows support coming soon (see our [Contributing](../CONTRIBUTING.md) guide to help). Install the latest release:

```bash
curl -fsSL https://aquaduck.ai/install.sh | sh
aqd --version
```

The script installs aqd with an `aqd` command in `~/.local/bin`, and adds that folder to your PATH if needed. Run it again to upgrade. [scripts/install.sh](../scripts/install.sh) lists its other settings.

To install by hand instead, download `aqd-aarch64-apple-darwin.tar.gz` from [Releases](https://github.com/supermodel-labs/aqd/releases) and extract it:

```bash
mkdir -p ~/aqd && tar -xzf aqd-aarch64-apple-darwin.tar.gz -C ~/aqd
export PATH="$HOME/aqd:$PATH"   # add this line to your shell profile
aqd --version
```

The archive holds `aqd` and `mlx-sidecar/`, the Python runtime for MLX models. Keep them in the same folder. If macOS blocks a binary downloaded from the browser, clear the quarantine flag with `xattr -dr com.apple.quarantine ~/aqd`.

aqd keeps its data in `~/.aqd` (models, identity, logins, tuning profiles). Set `AQD_HOME` to use another folder.

## 2. Serve a model on this machine

Download a model. This one is Ornith 1.5 9B as GGUF (llama.cpp), about 5.6 GB:

```bash
aqd models download aquaduck/Ornith-1.5-9B-GGUF
```

aqd downloads the format the repo publishes: MLX when it has MLX weights (on a Mac), GGUF otherwise. For GGUF it takes the full model. A repo with several quantizations needs `--file-name <file>` or `--tag <quantization>`, and `--format` picks a format explicitly.

Check what is installed and how much memory aqd can use:

```bash
aqd models installed
aqd memory
```

Serve it:

```bash
aqd join --model ornith-ai/ornith-1.5-9b
```

With no `--target`, aqd serves only this machine, on an OpenAI-compatible API at `http://127.0.0.1:3716/v1` (`--local-listen` changes the address). Any OpenAI client works:

```bash
curl http://127.0.0.1:3716/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"model":"ornith-ai/ornith-1.5-9b","messages":[{"role":"user","content":"Write a haiku about rivers."}],"stream":true}'
```

`--model` also takes a path to a GGUF file or an MLX package folder. With both packages installed, `--gguf` picks the GGUF one.

Press Ctrl+C to stop; a second Ctrl+C within a few seconds forces it.

## 3. Serve across your own machines (LAN)

Pick one machine to run the LAN gateway:

```bash
aqd lan
```

It prints, among other lines:

- `lan_key=aqd_lan_…`: the key other machines join with.
- `api_key=aqd_lan_api_…`: the key callers send. It is printed only on the first run (or with `--rotate-key`); aqd keeps just its hash, so save it now.
- `OpenAI base URL: http://<this machine's LAN address>:8080/v1`.

On each machine that serves a model (the gateway machine can serve too):

```bash
aqd join --target lan --lan aqd_lan_… --model ornith-ai/ornith-1.5-9b
```

Callers send requests to the gateway with the API key:

```bash
curl http://192.168.1.20:8080/v1/chat/completions \
  -H "Authorization: Bearer aqd_lan_api_…" \
  -H 'content-type: application/json' \
  -d '{"model":"ornith-ai/ornith-1.5-9b","messages":[{"role":"user","content":"Hello"}]}'
```

To see what the gateway is serving:

```bash
aqd models list --source lan --lan-addr 192.168.1.20:8080 --lan-api-key aqd_lan_api_…
```

### Split a model across two machines

A model whose package lists two layer slices can run as two stages on two machines: each downloads and serves one half. With a LAN gateway running:

```bash
# machine A
aqd models download aquaduck/Ornith-1.5-9B-GGUF --file-name Ornith-1.5-9B-Q4_K_M-layers-0-16.gguf
aqd join --target lan --lan aqd_lan_… --model ornith-ai/ornith-1.5-9b --split 0

# machine B
aqd models download aquaduck/Ornith-1.5-9B-GGUF --file-name Ornith-1.5-9B-Q4_K_M-layers-16-32.gguf
aqd join --target lan --lan aqd_lan_… --model ornith-ai/ornith-1.5-9b --split 1
```

The gateway sends each request through both stages. MLX packages split the same way: name each slice's folder, for example `--file-name layers-0-16/model.safetensors`.

## 4. Serve to an Aquaduck network

Sign in once. `aqd login` opens a browser (alternatively, use `aqd login --device`):

```bash
aqd login
aqd whoami
```

Then serve to the public network, your team, or an environment you manage (configure in the [Aquaduck Console](https://console.aquaduck.ai)):

```bash
aqd join --target public --model ornith-ai/ornith-1.5-9b
aqd join --target team --team acme --model ornith-ai/ornith-1.5-9b
aqd envs                                    # lists your environments and their slugs
aqd join --target env --env my-env --model ornith-ai/ornith-1.5-9b
```

`--target` repeats, so `--target public --target local` serves the network and keeps the local API on this machine. `lan` and `env` combine only with `local`.

`aqd models list` shows what is being served right now on the networks you can use.

## 5. Tune this machine

aqd reads a tuning profile for each model from `~/.aqd/profiles`. Without one, it runs engine defaults.

```bash
aqd profile show --model ornith-ai/ornith-1.5-9b    # current values and where each comes from
aqd profile pull --model ornith-ai/ornith-1.5-9b    # the closest published profile for this machine
aqd profile verify --model ornith-ai/ornith-1.5-9b  # measure; keep the profile if it meets its targets
aqd profile tune --model ornith-ai/ornith-1.5-9b    # search for faster settings (takes a while)
```

Measurements want a quiet machine on AC power: `verify` and `tune` wait out a cooldown first, refuse to run on battery (`--allow-battery` overrides) or while the GPU is busy (`--force` measures anyway). `pull` needs `aqd login`; `verify` and `tune` publish their results unless you pass `--disable-publish`.

## Logs

aqd logs at `info`. Set `RUST_LOG` for more, for example `RUST_LOG=aqd_worker=debug aqd join …`.
