#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PREFIX="${HOME}/.local"
DESTDIR=""
LAYER_DIR=""
SKIP_BUILD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix) PREFIX="${2:?missing path}"; shift 2 ;;
    --destdir) DESTDIR="${2:?missing path}"; shift 2 ;;
    --layer-dir) LAYER_DIR="${2:?missing path}"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)
      echo "Usage: ./install.sh [--prefix PATH] [--destdir DIR] [--layer-dir DIR] [--skip-build]"
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

PREFIX="${PREFIX%/}"
RUNTIME_PREFIX="$PREFIX"
STAGING_PREFIX="${DESTDIR}${PREFIX}"
RUNTIME_LAYER_DIR="${LAYER_DIR:-${RUNTIME_PREFIX}/share/vulkan/implicit_layer.d}"
STAGING_LAYER_DIR="${DESTDIR}${RUNTIME_LAYER_DIR}"

if [[ -f "${SCRIPT_DIR}/libcedryu_layer.so" ]]; then
  LIB_SRC="${SCRIPT_DIR}/libcedryu_layer.so"
  BENCH_SRC="${SCRIPT_DIR}/cedryu-bench"
  DAEMON_SRC="${SCRIPT_DIR}/cedryud"
  UI_SRC="${SCRIPT_DIR}/ui-assets"
  RUN_SRC="${SCRIPT_DIR}/cedryu-run"
else
  if [[ "$SKIP_BUILD" -eq 0 ]]; then
    cargo build --release --workspace
  fi
  LIB_SRC="${SCRIPT_DIR}/target/release/libcedryu_layer.so"
  BENCH_SRC="${SCRIPT_DIR}/target/release/cedryu-bench"
  DAEMON_SRC="${SCRIPT_DIR}/target/release/cedryud"
  UI_SRC="${SCRIPT_DIR}/crates/cedryu-ui"
  RUN_SRC="${SCRIPT_DIR}/tools/cedryu-run"
fi

test -f "$LIB_SRC" || { echo "Missing $LIB_SRC" >&2; exit 1; }
test -f "$RUN_SRC" || { echo "Missing $RUN_SRC" >&2; exit 1; }

install -Dm755 "$LIB_SRC" "${STAGING_PREFIX}/lib/cedryu-flow/libcedryu_layer.so"
install -Dm755 "$RUN_SRC" "${STAGING_PREFIX}/bin/cedryu-run"
if [[ -f "$BENCH_SRC" ]]; then
  install -Dm755 "$BENCH_SRC" "${STAGING_PREFIX}/bin/cedryu-bench"
fi
if [[ -f "$DAEMON_SRC" ]]; then
  install -Dm755 "$DAEMON_SRC" "${STAGING_PREFIX}/bin/cedryud"
fi
if [[ -d "$UI_SRC/ui" && -d "$UI_SRC/locales" ]]; then
  mkdir -p "${STAGING_PREFIX}/share/cedryu-flow/ui"
  cp -r "$UI_SRC/ui" "$UI_SRC/locales" "${STAGING_PREFIX}/share/cedryu-flow/ui/"
fi
if [[ -f "${SCRIPT_DIR}/assets/weights/micro_refiner_fp16.bin" ]]; then
  install -Dm644 "${SCRIPT_DIR}/assets/weights/micro_refiner_fp16.bin"     "${STAGING_PREFIX}/share/cedryu-flow/weights/micro_refiner_fp16.bin"
fi

ICON_SVG_SRC="${SCRIPT_DIR}/assets/cedryu-flow-icon.svg"
ICON_PNG_DIR="${SCRIPT_DIR}/assets/icons"
if [[ -f "$ICON_SVG_SRC" ]]; then
  install -Dm644 "$ICON_SVG_SRC" "${STAGING_PREFIX}/share/icons/hicolor/scalable/apps/cedryu-flow.svg"
fi
for s in 16 32 64 128 256 512; do
  if [[ -f "${ICON_PNG_DIR}/cedryu-flow-${s}.png" ]]; then
    install -Dm644 "${ICON_PNG_DIR}/cedryu-flow-${s}.png" \
      "${STAGING_PREFIX}/share/icons/hicolor/${s}x${s}/apps/cedryu-flow.png"
  fi
done

if [[ -f "$DAEMON_SRC" ]]; then
  mkdir -p "${STAGING_PREFIX}/share/applications"
  cat <<DESKTOP> "${STAGING_PREFIX}/share/applications/cedryu-flow.desktop"
[Desktop Entry]
Type=Application
Name=Cedryu Flow
Comment=Low-VRAM Vulkan frame-generation control panel
Exec="${RUNTIME_PREFIX}/bin/cedryud" --app
Icon=cedryu-flow
Terminal=false
Categories=Utility;Graphics;
DESKTOP
  chmod 644 "${STAGING_PREFIX}/share/applications/cedryu-flow.desktop"
fi

mkdir -p "$STAGING_LAYER_DIR"
cat <<JSON> "${STAGING_LAYER_DIR}/VkLayer_cedryu_flow.json"
{
  "file_format_version": "1.2.1",
  "layer": {
    "name": "VK_LAYER_CEDRYU_flow",
    "type": "GLOBAL",
    "library_path": "${RUNTIME_PREFIX}/lib/cedryu-flow/libcedryu_layer.so",
    "api_version": "1.3.0",
    "implementation_version": "1",
    "description": "Cedryu Flow low-VRAM compute frame generation layer (gamescope-ready)",
    "functions": {
      "vkNegotiateLoaderLayerInterfaceVersion": "cedryu_NegotiateLoaderLayerInterfaceVersion"
    },
    "enable_environment": {
      "ENABLE_CEDRYU": "1"
    },
    "disable_environment": {
      "DISABLE_CEDRYU": "1"
    }
  }
}
JSON
chmod 644 "${STAGING_LAYER_DIR}/VkLayer_cedryu_flow.json"

for doc in LICENSE THIRD_PARTY_NOTICES.md DISCLAIMER.md; do
  if [[ -f "${SCRIPT_DIR}/${doc}" ]]; then
    install -Dm644 "${SCRIPT_DIR}/${doc}" "${STAGING_PREFIX}/share/licenses/cedryu-flow/${doc}"
  fi
done

for cfg in "${SCRIPT_DIR}/config/cedryuflow.default.toml" "${SCRIPT_DIR}/cedryuflow.default.toml"; do
  if [[ -f "$cfg" ]]; then
    install -Dm644 "$cfg" "${STAGING_PREFIX}/share/doc/cedryu-flow/cedryuflow.default.toml"
    break
  fi
done

echo "[OK] Installed Cedryu Flow to ${STAGING_PREFIX}"
echo "     Layer manifest: ${STAGING_LAYER_DIR}/VkLayer_cedryu_flow.json"
if [[ -z "$DESTDIR" ]]; then
  command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "${STAGING_PREFIX}/share/icons/hicolor" >/dev/null 2>&1 || true
  command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "${STAGING_PREFIX}/share/applications" >/dev/null 2>&1 || true
fi
echo "     Library path  : ${RUNTIME_PREFIX}/lib/cedryu-flow/libcedryu_layer.so"
if [[ -f "${STAGING_PREFIX}/share/applications/cedryu-flow.desktop" ]]; then
  echo "     Desktop entry : ${STAGING_PREFIX}/share/applications/cedryu-flow.desktop"
fi
