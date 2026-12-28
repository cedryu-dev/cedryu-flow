<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cedryu-flow-lockup-dark.outlined.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/cedryu-flow-lockup-light.outlined.svg" />
  <img src="assets/cedryu-flow-lockup-light.outlined.svg" width="320" alt="Cedryu Flow" />
</picture>

# Cedryu Flow

**Open-source (`Apache-2.0`) 2x Vulkan frame generation for low-VRAM GPUs, laptops, and Linux handhelds — no proprietary DLL extraction, zero game process injection.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) [![Vulkan Compute](https://img.shields.io/badge/Vulkan-Compute_1.2%2B-AC162C.svg)](#) [![Platform](https://img.shields.io/badge/Platform-Linux_%7C_Steam_Deck-FCC624.svg)](#) [![Language: Rust](https://img.shields.io/badge/Built_with-Rust-dea584.svg)](#) [![Zero Injection](https://img.shields.io/badge/Game_Injection-Zero-success.svg)](#)

Cedryu Flow is a lightweight Vulkan implicit layer written in Rust that provides 2x optical-flow frame generation on Linux with no external proprietary binaries required. It targets constrained GPUs, laptops, and handheld/SteamOS-class environments where memory footprint and predictable frame pacing matter.

## Key Engineering Characteristics

- **Tiny VRAM footprint:** `18.18 MB` private VRAM at `1280×720` (`FlowScale: 0.50`) and `43.53 MB` at `1920×1080`.
- **Zero-blit native swapchain passthrough (`blit=false`):** Verified directly on `VK_FORMAT_B8G8R8A8_UNORM`, `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (10-bit), and `VK_FORMAT_R16G16B16A16_SFLOAT` (FP16).
- **Half-frame pacing without feedback loops:** Integrates `cedryu-pacer` (`TriModePacer`) for `MAILBOX` / `IMMEDIATE` workloads while delegating `FIFO` directly to VBlank. Subtracts prior sleep duration so pacing never snowballs into halved framerates.
- **Vulkan 1.0–1.3 compatibility:** Includes automatic `vkCmdPipelineBarrier` fallback (`cmd_barrier_compat`) when `vkCmdPipelineBarrier2` is unavailable, plus subgroup capability inference for Vulkan 1.0 instances on NVIDIA drivers.
- **Dual-GPU safe launching:** `cedryu-run` detects multi-GPU Optimus/hybrid setups and locks both `gamescope` and the target app to the same physical GPU to eliminate cross-GPU PCIe copies.
- **Clean licensing:** Pure `Apache-2.0` — no Steam/Windows DLL extraction required.

## Verified Reference Measurements (NVIDIA GeForce MX330, 64-bit GDDR5)

Test environment: Linux dual-GPU laptop (NVIDIA GeForce MX330 `10de:1d16` + Intel Iris Xe), `gamescope 3.16.20`, `vkmark 2025.01`, `mpv 0.41.0`, `FlowScale: 0.50`, `NVIDIA (Warp32 / Shuffle Zero-Barrier)` profile.

### `cedryu-bench` (1920×1080 → 1920×1080, 43.53 MB VRAM)

| Barrier Path | New Frame (Pass 1+2+3) | VBlank Interp (Pass 3) | 2x Avg GPU Cost / Out | Max Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `sync2` (default) | `15.912 ms` | `9.428 ms` | `12.670 ms` | `79 FPS` |
| Barrier v1 (`CEDRYU_FORCE_BARRIER_V1=1`) | `15.827 ms` | `9.424 ms` | `12.625 ms` | `79 FPS` |

### Real-World Layer Runs (1280×720, 18.18 MB VRAM, `blit=false`)

| Workload | Swapchain Format | Present Mode | Result | Fallbacks |
| :--- | :--- | :--- | :--- | :---: |
| `vkcube` (16,680-frame soak) | `B8G8R8A8_UNORM` | `FIFO` | `30.0 → 60.0 FPS` | `0` |
| `vkmark` (`texture:duration=10`) | `R16G16B16A16_SFLOAT` | `MAILBOX` | `94.0–99.4 → 188.1–198.7 FPS` steady (`pace=3.33–3.94 ms`; native no-FG baseline: `841 FPS`) | `0` |
| `mpv --vo=gpu-next --gpu-api=vulkan` | `A2B10G10R10_UNORM_PACK32` | `FIFO` | `30.0 → 60.0 FPS` (480 frames, hard-cut/crosshair torture clip) | `0` |

## Installation

### From Source (user-local, SteamOS-friendly)

```bash
./install.sh
```

Installs into `~/.local/` (`libcedryu_layer.so`, `cedryu-run`, `cedryu-bench`, and `~/.local/share/vulkan/implicit_layer.d/VkLayer_cedryu_flow.json`). Add `~/.local/bin` to your `PATH` if needed.

> Building from source requires **Rust / Cargo `1.88+`** (`slice::as_chunks`, `Cargo.lock` format v4). If you switch between the user-local install and the `.deb` package, run `./uninstall.sh` first so `VK_LAYER_CEDRYU_flow` is not registered twice.

### Prebuilt Release Archives

- **Portable tarball (SteamOS / Arch / Fedora / Ubuntu):**
  ```bash
  tar -xzf cedryu-flow-0.2.1-linux-x86_64.tar.gz
  cd cedryu-flow-0.2.1-linux-x86_64
  ./install.sh --skip-build
  ```
- **Debian / Ubuntu / Mint `.deb`:**
  ```bash
  sudo apt install ./cedryu-flow_0.2.1_amd64.deb
  ```

Uninstall with `./uninstall.sh` (or `sudo apt remove cedryu-flow`).

## Usage

```bash
# Gamescope-wrapped 30 -> 60 FPS video test (no Steam required)
cedryu-run --res 1280x720 --fps 60 -- \
  mpv --vo=gpu-next --gpu-api=vulkan --loop /path/to/30fps_clip.mp4

# 3D Vulkan benchmark (native FP16)
cedryu-run --res 1280x720 --fps 60 -- vkmark -s 1280x720 --present-mode fifo

# Steam Launch Options (720p render -> 1080p output)
cedryu-run --res 1280x720 --out 1920x1080 --fps 60 -- %command%

# Direct layer injection without gamescope
cedryu-run --no-gamescope --debug -- vkcube
```

### Environment Variables

| Variable | Effect |
| :--- | :--- |
| `ENABLE_CEDRYU=1` | Enables `VK_LAYER_CEDRYU_flow` |
| `DISABLE_CEDRYU=1` | Force-disables the layer |
| `CEDRYU_DEBUG_LAYER=1` | Prints swapchain format, pacing, and FPS stats to stderr |
| `CEDRYU_FLOW_SCALE=<0.25-1.0>` | Optical-flow working resolution scale (default: `0.50`) |
| `CEDRYU_GPU=auto\|nvidia\|amd\|intel\|VID:DID` | Selects GPU lock policy (auto-locks only on multi-GPU systems) |
| `CEDRYU_PACE_ALL=1` | Forces half-frame pacing even in `FIFO` mode |
| `CEDRYU_NO_PACER=1` | Disables software half-frame pacing |
| `CEDRYU_FORCE_BARRIER_V1=1` | Forces Vulkan 1.0 `vkCmdPipelineBarrier` fallback |
| `CEDRYU_FLAGS=<bitmask>` | Debug/runtime visualization flags (e.g. `4` for HUD mask overlay) |

## Reproducible HUD & Hard-Cut Torture Test

```bash
ffmpeg -y -f lavfi -i "testsrc2=size=1280x720:rate=30:duration=15" \
  -vf "scroll=h=0.015,negate=enable='gt(mod(t,4),2)',drawbox=x=40:y=40:w=240:h=48:color=black@0.85:t=fill,drawbox=x=40:y=40:w=240:h=48:color=white:t=2,drawbox=x=639:y=340:w=2:h=40:color=lime:t=fill,drawbox=x=620:y=359:w=40:h=2:color=lime:t=fill" \
  -c:v libx264 -pix_fmt yuv420p /tmp/cedryu_torture.mp4

cedryu-run --res 1280x720 --fps 60 --debug -- \
  mpv --vo=gpu-next --gpu-api=vulkan --loop /tmp/cedryu_torture.mp4
```

## Known Limitations & Call for Testers

- **Single-GPU Frame Budget & Headroom:** Frame generation trades spare GPU headroom for 2x output smoothness. On bandwidth-constrained entry GPUs (e.g., MX330: ~9 ms/pair overhead at 720p `vkmark` MAILBOX, ~25.3 ms/pair at 1080p `cedryu-bench` vs. a 33.3 ms 30 FPS budget), enabling single-GPU interpolation on an already GPU-saturated 3D game can lower native base FPS and add input latency. Best suited for **720p/800p handhelds**, **30-FPS-capped / CPU-bound titles & media**, or **dual-GPU offload** where spare compute headroom exists.
- **Hardware validation scope:** All numbers above were measured on an NVIDIA GeForce MX330 + Intel Iris Xe dual-GPU system. **AMD RADV / Steam Deck (800p) and Intel Arc test reports are actively welcome** — the AMD Wave32/Wave64 and Intel Xe shader profiles are implemented and ready for hardware verification.
- **Vulkan 1.0 validation warnings:** While synchronization barriers report zero validation errors, Vulkan 1.0 applications using the NVIDIA Warp32 profile trigger SPIR-V subgroup capability validation messages (modern Vulkan 1.1–1.3 games and DXVK/VKD3D are unaffected).
- **High-frequency repeating geometry:** Thin repeating edges (such as fast-rotating gear teeth) at `FlowScale: 0.50` can soften under large inter-frame displacement.
- **Experimental Decky plugin:** `plugins/cedryu-deck` is currently an early stub placeholder and is not yet part of the `v0.2.x` runtime release.
- **Daemon & TOML template scope:** `cedryud` and `crates/cedryu-ui` are not bundled in the default package yet; `config/cedryuflow.default.toml` is installed as a reference template under `share/doc/cedryu-flow/`. The standalone layer is configured via environment variables and `~/.config/cedryu-flow/config.env`.

## SteamOS, Arch Linux & Debian Installation

### SteamOS (Steam Deck — Update-Safe, No `steamos-readonly disable`)
SteamOS uses an immutable root filesystem. Installing into `~/.local` keeps the Vulkan implicit layer intact across SteamOS updates without touching `/usr`:

```bash
tar -xzf cedryu-flow-0.2.1-linux-x86_64.tar.gz
cd cedryu-flow-0.2.1-linux-x86_64
./install.sh
```

- **Vulkan Layer Path:** `~/.local/share/vulkan/implicit_layer.d/VkLayer_cedryu_flow.json` (discovered automatically by the Vulkan loader in both Gaming Mode / Gamescope and Desktop Mode).
- **Steam Launch Options:** `~/.local/bin/cedryu-run -- %command%`
- **Optional Background Daemon (`systemd --user`):**
  ```bash
  install -Dm644 packaging/systemd/cedryud.service ~/.config/systemd/user/cedryud.service
  systemctl --user enable --now cedryud
  ```

### Arch Linux (Desktop / CachyOS / EndeavourOS)
A standard Arch `PKGBUILD` is provided in `packaging/arch/PKGBUILD` (installs system-wide to `/usr` with `vulkan-icd-loader` dependency and a user systemd unit):

```bash
cd packaging/arch
makepkg -si
```

### Debian / Ubuntu (System-Wide `.deb`)
```bash
sudo apt install ./cedryu-flow_0.2.1_amd64.deb
```
*(If upgrading from a user-local `~/.local` install, run `./uninstall.sh` first so only a single `VkLayer_cedryu_flow.json` manifest is registered.)*

### Gamescope Compositor-Isolated Mode (Default on Desktop)
On nested desktop Gamescope sessions, `cedryu-run` defaults to compositor-isolated mode (`--compositor`), attaching `libcedryu_layer.so` exclusively to `gamescope` while scrubbing `ENABLE_CEDRYU` and setting `DISABLE_CEDRYU=1` on the game process (zero game-process injection). Inside embedded SteamOS Gaming Mode (`GAMESCOPE_WAYLAND_DISPLAY`), it automatically falls back to `--in-process`:

```bash
cedryu-run --res 1280x720 --fps 60 --scale 0.50 -- %command%
# Explicit overrides: --compositor (force nested gamescope isolation) | --in-process (legacy)
```

- **Scope & Anti-Cheat Note:** Default mode is an opt-in Vulkan implicit layer (`ENABLE_CEDRYU=1`); do not use with anti-cheat protected multiplayer games. `--compositor-hook` validates zero game-process injection in nested desktop Gamescope (`18.18 MB` VRAM, `0` fallbacks, `30.0 -> 60.0 FPS` on MX330), whereas embedded SteamOS Gaming Mode (DRM/KMS) requires compositor-native integration rather than a `VkSwapchainKHR` layer.

### Control Panel, QAM Mode & Gamepad Navigation (Source Build / Experimental)

> **Note:** `cedryud` and `cedryu-ui` are currently experimental workspace crates and are **not** bundled in the minimal `v0.2.1` release archive. To try the panel commands below, build from source first (`cargo build --release --workspace`).
- Launch the zero-Electron control panel via `cedryud --app` (or `cedryu-run --panel`), or from your desktop application menu (**Cedryu Flow**).
- **Compact QAM Mode:** Click **QAM**, press `Alt+Q`, or open with `?mode=qam` for a Steam Deck Quick Access Menu-sized single-column layout (`<= 440px`).
- **Native Gamepad Navigation:** Plug in any controller (browser Gamepad API) to navigate with D-Pad / Left Stick, `A` to toggle/select, `B` to back out, `LB`/`RB` to switch Simple/Expert, and `View` to toggle QAM.
- **Zero-GC Frame Pacing Diagnostics:** Uses a fixed `Float32Array` ring buffer to track Output Frametime (Avg / P99 / 1% Low FPS), half-frame pace, and fallback spikes, with one-click Markdown/JSON diagnostic export and `GET /api/capabilities` discovery.


## License

Licensed under **Apache-2.0**. See `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `DISCLAIMER.md`.
