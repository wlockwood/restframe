#!/usr/bin/env bash
#
# Build Restframe and assemble/install the .ofx.bundle on macOS or Linux.
#
# OFX hosts scan for directories named *.ofx.bundle and load
# Contents/<Arch>/<Name>.ofx from inside them. The .ofx file is an ordinary
# shared object (.dylib / .so) with a different extension.
#
#   macOS   Contents/MacOS/Restframe.ofx            (+ Contents/Info.plist, required)
#   Linux   Contents/Linux-x86-64/Restframe.ofx
#
# Usage:
#   ./packaging/install.sh                  # system-wide, if you can write there
#   ./packaging/install.sh ~/OFX            # per-user; then set OFX_PLUGIN_PATH
#   SKIP_BUILD=1 ./packaging/install.sh     # reuse an existing target/release build

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUNDLE="Restframe.ofx.bundle"

case "$(uname -s)" in
  Darwin)
    ARCH_DIR="MacOS"
    LIB="librestframe.dylib"
    DEFAULT_DEST="/Library/OFX/Plugins"
    NEEDS_PLIST=1
    ;;
  Linux)
    case "$(uname -m)" in
      x86_64)          ARCH_DIR="Linux-x86-64" ;;
      aarch64|arm64)   ARCH_DIR="Linux-arm-64" ;;
      *) echo "Unsupported Linux architecture: $(uname -m)" >&2; exit 1 ;;
    esac
    LIB="librestframe.so"
    DEFAULT_DEST="/usr/OFX/Plugins"
    NEEDS_PLIST=0
    ;;
  *)
    echo "Unsupported platform: $(uname -s). Use packaging/install.ps1 on Windows." >&2
    exit 1
    ;;
esac

DEST="${1:-$DEFAULT_DEST}"

UNIVERSAL=0
BUILT="$ROOT/target/release/$LIB"
if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "arm64" ]]; then
  UNIVERSAL=1
  BUILT="$ROOT/target/universal-$LIB"
fi

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  echo "==> Building release cdylib"
  cd "$ROOT"
  # The plugin only does border fill, so it leaves out the default ML feature.
  if [[ "$UNIVERSAL" == "1" ]]; then
    # A universal binary keeps one bundle working on both Apple Silicon and
    # Intel hosts. Drop the x86_64 half if you only ship to your own machine.
    rustup target add x86_64-apple-darwin aarch64-apple-darwin >/dev/null 2>&1 || true
    cargo build --release --no-default-features --target aarch64-apple-darwin
    cargo build --release --no-default-features --target x86_64-apple-darwin
    lipo -create -output "$BUILT" \
      "$ROOT/target/aarch64-apple-darwin/release/$LIB" \
      "$ROOT/target/x86_64-apple-darwin/release/$LIB"
  else
    # x86-64-v2 (SSE4.2) is a safe floor for any machine running Resolve and
    # lets LLVM widen the bilinear kernels. Use target-cpu=native for a
    # machine-local build.
    if [[ "$(uname -m)" == "x86_64" ]]; then
      export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=x86-64-v2}"
    fi
    cargo build --release --no-default-features
  fi
fi

[[ -f "$BUILT" ]] || { echo "Not found: $BUILT" >&2; exit 1; }

# --- Assemble -----------------------------------------------------------------
STAGE="$ROOT/target/bundle/$BUNDLE"
rm -rf "$STAGE"
mkdir -p "$STAGE/Contents/$ARCH_DIR"
cp "$BUILT" "$STAGE/Contents/$ARCH_DIR/Restframe.ofx"
if [[ "$NEEDS_PLIST" == "1" ]]; then
  cp "$ROOT/packaging/Info.plist" "$STAGE/Contents/Info.plist"
fi
echo "==> Staged $STAGE"

# --- Install ------------------------------------------------------------------
if ! mkdir -p "$DEST" 2>/dev/null || [[ ! -w "$DEST" ]]; then
  cat >&2 <<EOF

Cannot write to $DEST.

The plugin is built. Either copy it there with sudo:
    sudo mkdir -p "$DEST" && sudo cp -R "$STAGE" "$DEST/"
or install per-user and point the host at it:
    SKIP_BUILD=1 ./packaging/install.sh "\$HOME/OFX"
    export OFX_PLUGIN_PATH="\$HOME/OFX"
EOF
  exit 1
fi

rm -rf "${DEST:?}/$BUNDLE"
cp -R "$STAGE" "$DEST/$BUNDLE"

if [[ "$(uname -s)" == "Darwin" ]]; then
  # Resolve refuses to load an unsigned bundle that carries a stale signature or
  # a quarantine flag from a download.
  xattr -dr com.apple.quarantine "$DEST/$BUNDLE" 2>/dev/null || true
  codesign --force --deep --sign - "$DEST/$BUNDLE" 2>/dev/null \
    || echo "note: ad-hoc codesign skipped (codesign unavailable)"
fi

echo
echo "==> Installed to $DEST/$BUNDLE"
echo "Restart DaVinci Resolve; the effect appears in the OpenFX library under 'Restframe'."
