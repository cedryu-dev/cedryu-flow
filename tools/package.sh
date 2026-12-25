#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT"

VER="$(grep -m1 '^version = ' Cargo.toml | cut -d'"' -f2)"
ARCH="$(uname -m)"
DIST="${ROOT}/dist"
rm -rf "$DIST"
mkdir -p "$DIST"

cargo build --release --workspace

TAR_NAME="cedryu-flow-${VER}-linux-${ARCH}"
TAR_DIR="${DIST}/${TAR_NAME}"
mkdir -p "$TAR_DIR"
cp -r crates/cedryu-ui "$TAR_DIR/ui-assets"
cp -r assets "$TAR_DIR/assets"
cp -r packaging "$TAR_DIR/packaging"
cp target/release/libcedryu_layer.so target/release/cedryu-bench target/release/cedryud tools/cedryu-run \
   install.sh uninstall.sh README.md LICENSE THIRD_PARTY_NOTICES.md DISCLAIMER.md config/cedryuflow.default.toml "$TAR_DIR/"
tar -C "$DIST" -czf "${DIST}/${TAR_NAME}.tar.gz" "$TAR_NAME"
rm -rf "$TAR_DIR"
echo "[OK] Built ${DIST}/${TAR_NAME}.tar.gz"

if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_ARCH="amd64"
  if [[ "$ARCH" == "aarch64" ]]; then DEB_ARCH="arm64"; fi
  DEB_NAME="cedryu-flow_${VER}_${DEB_ARCH}"
  DEB_ROOT="${DIST}/${DEB_NAME}"
  mkdir -p "${DEB_ROOT}/DEBIAN"
  ./install.sh --prefix /usr --destdir "$DEB_ROOT" --skip-build >/dev/null
  cat <<CTRL> "${DEB_ROOT}/DEBIAN/control"
Package: cedryu-flow
Version: ${VER}
Section: graphics
Priority: optional
Architecture: ${DEB_ARCH}
Maintainer: Cedryu Flow Contributors
Depends: libc6, libvulkan1
Recommends: gamescope, vulkan-tools
Homepage: https://github.com/cedryu-dev/cedryu-flow
Description: Low-VRAM open-source Vulkan frame generation layer
 Pure Apache-2.0 Vulkan implicit layer providing 2x compute frame generation
 with zero proprietary binary dependencies, native 8/10/16-bit swapchain
 passthrough, gamescope integration, and dual-GPU lock support.
CTRL
  dpkg-deb --root-owner-group --build "$DEB_ROOT" "${DIST}/${DEB_NAME}.deb" >/dev/null
  rm -rf "$DEB_ROOT"
  echo "[OK] Built ${DIST}/${DEB_NAME}.deb"
fi

(cd "$DIST" && sha256sum *.tar.gz *.deb 2>/dev/null > SHA256SUMS.txt || sha256sum *.tar.gz > SHA256SUMS.txt)
ls -lh "$DIST"
