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
      "${LAYER_DIR}/VkLayer_cedryu_flow.json"
rm -rf "${PREFIX}/share/licenses/cedryu-flow"
rm -rf "${PREFIX}/share/doc/cedryu-flow"
rmdir "${PREFIX}/lib/cedryu-flow" 2>/dev/null || true

echo "[OK] Removed Cedryu Flow from ${PREFIX}"
