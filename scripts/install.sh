#!/bin/sh
# Install the aqd CLI on an Apple silicon Mac with macOS 15 or later:
#
#   curl -fsSL https://aquaduck.ai/install.sh | sh
#
# Downloads the latest release from GitHub, checks it against the release's SHA256SUMS, and installs it for this user
# (no sudo). Running it again upgrades aqd in place.
#
# Settings (environment variables):
#   AQD_VERSION=v0.4.0     install this release instead of the latest
#   AQD_INSTALL_DIR=<dir>  where aqd and its MLX runtime go (default ~/.local/share/aqd)
#   AQD_BIN_DIR=<dir>      where the aqd command goes (default ~/.local/bin)
#   AQD_NO_MODIFY_PATH=1   don't add AQD_BIN_DIR to your shell profile
#   AQD_RELEASES_URL=<url> download from this mirror of the GitHub releases page
#
# Everything runs from main, called on the last line, so a partly downloaded script does nothing.

set -eu

ASSET="aqd-aarch64-apple-darwin.tar.gz"
DOCS_URL="https://github.com/supermodel-labs/aqd/blob/main/docs/getting-started.md"

say() {
  printf '%s\n' "$*"
}

die() {
  printf 'aqd install: %s\n' "$*" >&2
  exit 1
}

check_machine() {
  [ "$(uname -s)" = "Darwin" ] || die "aqd runs on Apple silicon Macs for now. Linux and Windows are coming soon."
  # uname -m says x86_64 in a terminal running under Rosetta; this asks the hardware.
  [ "$(sysctl -n hw.optional.arm64 2>/dev/null || true)" = "1" ] || die "aqd needs an Apple silicon Mac (M1 or later)."
  macos=$(sw_vers -productVersion 2>/dev/null || echo 0)
  [ "${macos%%.*}" -ge 15 ] 2>/dev/null || die "aqd needs macOS 15 or later (this Mac has macOS $macos)."
  command -v curl >/dev/null 2>&1 || die "curl is required."
  command -v shasum >/dev/null 2>&1 || die "shasum is required."
}

# Add bin_dir to PATH in the shell's startup file, once.
add_to_path() {
  bin_dir=$1
  # Write the line with $HOME rather than the expanded path when the folder is under it.
  case "$bin_dir" in
    "$HOME"/*) shown="\$HOME${bin_dir#"$HOME"}" ;;
    *) shown=$bin_dir ;;
  esac
  case "${SHELL:-}" in
    */zsh) profile="$HOME/.zshrc" line="export PATH=\"$shown:\$PATH\"" ;;
    */bash) profile="$HOME/.bash_profile" line="export PATH=\"$shown:\$PATH\"" ;;
    */fish) profile="$HOME/.config/fish/conf.d/aqd.fish" line="fish_add_path \"$shown\"" ;;
    *) profile="$HOME/.profile" line="export PATH=\"$shown:\$PATH\"" ;;
  esac
  if [ -n "${AQD_NO_MODIFY_PATH:-}" ]; then
    say ""
    say "$bin_dir is not on your PATH. Add it with:"
    say "  $line"
    return
  fi
  marker="# aqd (added by install.sh)"
  if [ -f "$profile" ] && grep -qF "$marker" "$profile"; then
    return
  fi
  mkdir -p "$(dirname "$profile")"
  printf '\n%s\n%s\n' "$marker" "$line" >>"$profile"
  say ""
  say "Added $bin_dir to your PATH in $profile. Open a new terminal, or run:"
  say "  $line"
}

main() {
  check_machine

  releases=${AQD_RELEASES_URL:-https://github.com/supermodel-labs/aqd/releases}
  install_dir=${AQD_INSTALL_DIR:-$HOME/.local/share/aqd}
  bin_dir=${AQD_BIN_DIR:-$HOME/.local/bin}
  if [ -n "${AQD_VERSION:-}" ]; then
    base="$releases/download/$AQD_VERSION"
    label=$AQD_VERSION
  else
    base="$releases/latest/download"
    label="the latest release"
  fi

  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  trap 'exit 130' INT TERM

  say "Downloading aqd ($label)..."
  curl -fSL --progress-bar -o "$tmp/$ASSET" "$base/$ASSET" || die "could not download $base/$ASSET"
  curl -fsSL -o "$tmp/SHA256SUMS" "$base/SHA256SUMS" || die "could not download $base/SHA256SUMS"

  grep "  $ASSET\$" "$tmp/SHA256SUMS" >"$tmp/expected" || die "SHA256SUMS has no entry for $ASSET"
  (cd "$tmp" && shasum -a 256 -c expected >/dev/null 2>&1) || die "checksum mismatch for $ASSET; not installing it"

  mkdir "$tmp/aqd"
  tar -xzf "$tmp/$ASSET" -C "$tmp/aqd" || die "could not unpack $ASSET"
  [ -x "$tmp/aqd/aqd" ] || die "$ASSET has no aqd binary"
  version=$("$tmp/aqd/aqd" --version </dev/null 2>/dev/null) || die "the downloaded aqd does not run on this Mac"

  # Stage next to the destination, then swap, so a failed upgrade leaves the current install working.
  mkdir -p "$(dirname "$install_dir")" "$bin_dir"
  rm -rf "$install_dir.new" "$install_dir.old"
  mv "$tmp/aqd" "$install_dir.new"
  if [ -e "$install_dir" ]; then
    mv "$install_dir" "$install_dir.old"
  fi
  mv "$install_dir.new" "$install_dir"
  rm -rf "$install_dir.old"

  # A wrapper, not a symlink: aqd finds its MLX runtime (mlx-sidecar/) next to the path it was started from.
  cat >"$bin_dir/aqd" <<EOF
#!/bin/sh
# Installed by aqd's install.sh; runs aqd from $install_dir.
exec "$install_dir/aqd" "\$@"
EOF
  chmod 755 "$bin_dir/aqd"

  say ""
  say "Installed $version to $install_dir"

  case ":$PATH:" in
    *":$bin_dir:"*)
      found=$(command -v aqd 2>/dev/null || true)
      if [ -n "$found" ] && [ "$found" != "$bin_dir/aqd" ]; then
        say ""
        say "Note: $found comes first on your PATH, so 'aqd' runs that one, not this install."
      fi
      ;;
    *) add_to_path "$bin_dir" ;;
  esac

  say ""
  say "Get started:"
  say "  aqd models download aquaduck/Ornith-1.5-9B-GGUF"
  say "  aqd join --model ornith-ai/ornith-1.5-9b"
  say ""
  say "Guide: $DOCS_URL"
}

main "$@"
