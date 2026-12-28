#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# This workspace carries a local Rust/Node toolchain and compile-time metadata
# stubs because the host does not provide the GTK/WebKit development packages.
if [[ -d "$ROOT/.tools/rustup" ]]; then
  export RUSTUP_HOME="$ROOT/.tools/rustup"
  export CARGO_HOME="$ROOT/.tools/cargo"
  TOOLCHAIN_BIN="$ROOT/.tools/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin"
  if [[ -d "$TOOLCHAIN_BIN" ]]; then
    export PATH="$TOOLCHAIN_BIN:$PATH"
  fi
fi

if [[ -d "$ROOT/.tools/link-libs" ]]; then
  export LIBRARY_PATH="$ROOT/.tools/link-libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$ROOT/.tools/link-libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Tauri's GStreamer bundling plugin shells out to patchelf, but linuxdeploy's
# embedded copy is not on PATH. Prefer the system tool, then the workspace-local
# copy used by this host.
if [[ "${1:-}" != "--check-versions" ]] && ! command -v patchelf >/dev/null 2>&1; then
  if [[ -x "$ROOT/.tools/patchelf/usr/bin/patchelf" ]]; then
    export PATH="$ROOT/.tools/patchelf/usr/bin:$PATH"
  else
    echo "patchelf is required to bundle GStreamer plugins; install it or place it in .tools/patchelf/usr/bin" >&2
    exit 1
  fi
fi

# linuxdeploy's GTK plugin resolves runtime directories through pkg-config.
# The local stubs intentionally carry no install paths, so put corrected
# multiarch metadata ahead of them for the bundling step. On a normal build
# host such as the Ubuntu 22.04 CI runner, the system metadata is already
# correct and must not be shadowed by these stubs.
if [[ -d "$ROOT/.tools/pkgconfig" ]]; then
  export PKG_CONFIG_PATH="$ROOT/scripts/appimage-pkgconfig:$ROOT/.tools/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
fi

GTK_LIBDIR="/usr/lib/x86_64-linux-gnu"
if [[ -d "$GTK_LIBDIR/gtk-3.0" ]]; then
  export LD_GTK_LIBRARY_PATH="$GTK_LIBDIR"
fi

# Keep every release version in lockstep before spending time on a build. The
# desktop label comes from the AppImage filename, Settings and the updater
# comparison come from different manifests, and Cargo.lock only catches up after
# `cargo check`. This is in the tracked build script so a release cannot silently
# ship as 0.2.2 while one manifest still says 0.2.0.
TAURI_VERSION="$(node -p 'require("./src-tauri/tauri.conf.json").version')"
PACKAGE_VERSION="$(node -p 'require("./package.json").version')"
PACKAGE_LOCK_VERSION="$(node -p 'require("./package-lock.json").version')"
PACKAGE_LOCK_ROOT_VERSION="$(node -p 'require("./package-lock.json").packages[""].version')"
CARGO_VERSION="$(awk '/^\[package\]/{package=1} package && /^version[[:space:]]*=[[:space:]]*"/{gsub(/"/,"",$3); print $3; exit}' src-tauri/Cargo.toml)"
CARGO_LOCK_VERSION="$(awk '/^name = "janas-studio"$/{package=1} package && /^version[[:space:]]*=[[:space:]]*"/{gsub(/"/,"",$3); print $3; exit}' src-tauri/Cargo.lock)"
VERSION="$TAURI_VERSION"
VERSIONS=(
  "package.json:$PACKAGE_VERSION"
  "package-lock.json:$PACKAGE_LOCK_VERSION"
  "package-lock.json packages[\"\"]:$PACKAGE_LOCK_ROOT_VERSION"
  "src-tauri/Cargo.toml:$CARGO_VERSION"
  "src-tauri/Cargo.lock:$CARGO_LOCK_VERSION"
  "src-tauri/tauri.conf.json:$TAURI_VERSION"
)
for entry in "${VERSIONS[@]}"; do
  file="${entry%%:*}"
  value="${entry#*:}"
  printf '  %-10s %s\n' "$value" "$file"
  if [[ "$value" != "$TAURI_VERSION" ]]; then
    echo "Release versions disagree ($file is $value, tauri.conf.json is $TAURI_VERSION). Bump every manifest together." >&2
    exit 1
  fi
done
if [[ "${1:-}" == "--check-versions" ]]; then
  exit 0
fi

BUNDLE_DIR="$ROOT/src-tauri/target/release/bundle/appimage"
APPDIR="$BUNDLE_DIR/MikroTitan.AppDir"
ARTIFACT="$BUNDLE_DIR/MikroTitan_${VERSION}_amd64.AppImage"

# The fake server is a test-only binary. Remove stale Cargo/bundle copies left
# by older builds so Tauri cannot mistake one for a production binary.
rm -rf "$APPDIR"
rm -rf "$ROOT/src-tauri/target/release/bundle/appimage_deb"
rm -f "$ROOT/src-tauri/target/release/fake-llama-server" \
      "$ROOT/src-tauri/target/release/fake-llama-server.d"
rm -rf "$ROOT/src-tauri/target/release/deps"/fake_llama_server-*
rm -rf "$ROOT/src-tauri/target/release/.fingerprint"/*/bin-fake-llama-server* \
      "$ROOT/src-tauri/target/release/.fingerprint"/*/dep-bin-fake-llama-server
rm -rf "$ROOT/src-tauri/target/debug/deps"/fake_llama_server-*
rm -rf "$ROOT/src-tauri/target/debug/.fingerprint"/*/test-bin-fake-llama-server* \
      "$ROOT/src-tauri/target/debug/.fingerprint"/*/dep-test-bin-fake-llama-server

"$ROOT/node_modules/.bin/tauri" build --bundles appimage

if [[ ! -f "$ARTIFACT" ]]; then
  echo "AppImage was not produced at $ARTIFACT" >&2
  exit 1
fi

if [[ -e "$APPDIR/usr/bin/fake-llama-server" ]]; then
  echo "Refusing to leave the test-only fake-llama-server in the AppDir" >&2
  exit 1
fi

# The tray loads libappindicator at runtime. A build host without the
# AppIndicator library still links, so check the finished payload explicitly.
TRAY_CHECK="$(mktemp -d)"
(
  cd "$TRAY_CHECK"
  "$ARTIFACT" --appimage-extract >/dev/null
)
if ! find "$TRAY_CHECK/squashfs-root" -type f \
    -name 'lib*appindicator3.so*' -print -quit | grep -q .; then
  rm -rf "$TRAY_CHECK"
  echo "AppImage is missing the AppIndicator tray library (libayatana-appindicator3). Install libayatana-appindicator3-dev before building." >&2
  exit 1
fi
rm -rf "$TRAY_CHECK"

# A build on a newer distribution raises the AppImage's glibc requirement,
# which makes it unusable on older supported systems. Refuse to hand back an
# artifact that cannot run on the Ubuntu 22.04 baseline.
bash "$ROOT/scripts/check-appimage-glibc.sh" "$ARTIFACT"

echo
echo "AppImage built successfully:"
echo "  $ARTIFACT"
