#!/usr/bin/env bash
set -euo pipefail

PREFIX="${HOME}/.local"
LAYER_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="${2:?missing path}"; shift 2 ;;
    --layer-dir) LAYER_DIR="${2:?missing path}"; shift 2 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PREFIX="${PREFIX%/}"
LAYER_DIR="${LAYER_DIR:-${PREFIX}/share/vulkan/implicit_layer.d}"

rm -f "${PREFIX}/lib/cedryu-flow/libcedryu_layer.so" \
      "${PREFIX}/bin/cedryu-run" \
      "${PREFIX}/bin/cedryu-bench" \
      "${PREFIX}/bin/cedryud" \
      "${LAYER_DIR}/VkLayer_cedryu_flow.json"
rm -rf "${PREFIX}/share/licenses/cedryu-flow"
rm -rf "${PREFIX}/share/doc/cedryu-flow" "${PREFIX}/share/cedryu-flow"
rm -f "${PREFIX}/share/applications/cedryu-flow.desktop" \
      "${PREFIX}/share/icons/hicolor/scalable/apps/cedryu-flow.svg"
for s in 16 32 64 128 256 512; do
  rm -f "${PREFIX}/share/icons/hicolor/${s}x${s}/apps/cedryu-flow.png"
done
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "${PREFIX}/share/icons/hicolor" >/dev/null 2>&1 || true
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${PREFIX}/share/applications" >/dev/null 2>&1 || true
rmdir "${PREFIX}/lib/cedryu-flow" 2>/dev/null || true

echo "[OK] Removed Cedryu Flow from ${PREFIX}"
