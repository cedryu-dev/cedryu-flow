<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/cedryu-flow-lockup-dark.outlined.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/cedryu-flow-lockup-light.outlined.svg" />
  <img src="assets/cedryu-flow-lockup-light.outlined.svg" width="320" alt="Cedryu Flow" />
</picture>

# Cedryu Flow

**Open-source (`Apache-2.0`) 2x Vulkan frame generation for low-VRAM GPUs, hybrid laptops, and Linux handhelds — no proprietary DLL extraction, zero game process injection on desktop Gamescope.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) [![Release: v0.3.2](https://img.shields.io/badge/Release-v0.3.2-00b894.svg)](https://github.com/cedryu-dev/cedryu-flow/releases/tag/v0.3.2) [![Vulkan Compute](https://img.shields.io/badge/Vulkan-Compute_1.2%2B-AC162C.svg)](#) [![Platform](https://img.shields.io/badge/Platform-Linux_%7C_SteamOS_%7C_Bazzite-FCC624.svg)](#) [![Language: Rust](https://img.shields.io/badge/Built_with-Rust-dea584.svg)](#)

Cedryu Flow is a lightweight Vulkan implicit layer written in Rust that provides 2x optical-flow compute frame generation (`CNFG`) on Linux with no external proprietary binaries required. It targets constrained GPUs, dual-GPU laptops, and handheld/SteamOS-class systems where memory footprint and predictable frame pacing matter.

## Key Engineering Characteristics

- **Tiny VRAM footprint:** `18.18 MB` private VRAM at `1280×720` (`FlowScale: 0.50`, Stage 1–3) and `25.59 MB` with Pass 7A/7B sparse neural micro-refinement enabled (`43.53 MB` Stage 1–3 at `1920×1080`).
- **Stage 3 distilled Pass 7B Sparse Micro-Refiner (`v0.3.2`):** Ships an embedded `28.51 KiB` (`14,596`-parameter FP16) residual micro-refiner distilled on real Vulkan Stage 3 residuals (`+0.35 dB` occlusion PSNR gain on 3A parallax/HUD/fence stress triplets), dispatched sparsely via `vkCmdDispatchIndirect` on disoccluded tiles with no manual weight path setup required.
- **Cross-GPU DMA-BUF Offload (`dGPU -> iGPU`):** `cedryu-run --offload` renders the game on the primary dGPU while offloading CNFG compute and presentation to a secondary iGPU/GPU. When the secondary GPU supports native fast FP16 and has at least `512 MB` available VRAM, `v0.3.2` unlocks a `48 MB` compute budget and enables Pass 7B micro-refinement by default.
- **Zero-blit native swapchain passthrough (`blit=false`):** Verified on `VK_FORMAT_B8G8R8A8_UNORM`, `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (10-bit), and `VK_FORMAT_R16G16B16A16_SFLOAT` (FP16).
- **Half-frame pacing without feedback loops:** Integrates `cedryu-pacer` (`TriModePacer`) for `MAILBOX` / `IMMEDIATE` workloads while delegating `FIFO` to VBlank. Subtracts prior sleep duration to prevent pacing feedback loops.
- **Vulkan 1.0–1.3 compatibility:** Automatic `vkCmdPipelineBarrier` fallback (`cmd_barrier_compat`) when `vkCmdPipelineBarrier2` is unavailable, plus subgroup capability inference for Vulkan 1.0 instances on NVIDIA drivers.
- **Clean licensing:** Pure `Apache-2.0` — no Steam/Windows DLL extraction required.

## Verified Reference Measurements (NVIDIA GeForce MX330 + Intel Iris Xe)

Test environment: Linux dual-GPU laptop (NVIDIA GeForce MX330 `10de:1d16` + Intel Iris Xe `8086:9a49`), `gamescope 3.16.20`, `vkmark 2025.01`, `mpv 0.41.0`, `FlowScale: 0.50`.

### `cedryu-bench` Single-GPU Baseline (MX330, 1920×1080 → 1920×1080, 43.53 MB VRAM)

| Barrier Path | New Frame (Pass 1+2+3) | VBlank Interp (Pass 3) | 2x Avg GPU Cost / Out | Max Throughput |
| :--- | :---: | :---: | :---: | :---: |
| `sync2` (default) | `15.912 ms` | `9.428 ms` | `12.670 ms` | `79 FPS` |
| Barrier v1 (`CEDRYU_FORCE_BARRIER_V1=1`) | `15.827 ms` | `9.424 ms` | `12.625 ms` | `79 FPS` |

### `cedryu-bench` 720p Latency & Power Efficiency (1280×720 → 1280×720, `FlowScale: 0.50`, `--frames 120`)

| Configuration | Private VRAM | New Frame (Pass 1+2+3) | VBlank Interp (Pass 3) | 2x Avg GPU Cost / Out | Max Throughput | Power & FPS/W (`rapl:package-0`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Intel Iris Xe** (Stage 1–3) | `18.34 MB` | `7.381 ms` | `4.897 ms` | `6.139 ms` | `163 FPS` | `20.72 W` (`7.9` max / `2.9` @60 / `4.3` @90, SoC pkg incl. iGPU) |
| **Intel Iris Xe** (Offload + Pass 7B) | `25.59 MB` | `7.393 ms` | `6.789 ms` | `7.091 ms` | `141 FPS` | `21.07 W` (`6.7` max / `2.8` @60 / `4.3` @90, SoC pkg incl. iGPU) |
| **NVIDIA MX330** (Stage 1–3) | `18.18 MB` | `7.331 ms` | `4.918 ms` | `6.124 ms` | `163 FPS` | `N/A` for dGPU (`nvidia-smi` reports `[N/A]`; RAPL `10.16 W` covers CPU/SoC only) |

> **Power Measurement Scope:** On this Intel TGL laptop, `/sys/class/powercap/intel-rapl:0/energy_uj` measures the Intel CPU/SoC package (requires read permission / `sudo`; includes the integrated **Iris Xe** iGPU, excludes the discrete **MX330**). Enabling Offload + Pass 7B on Iris Xe adds `+0.35 W` (`+1.7%`), `+1.892 ms` VBlank synthesis (`+0.952 ms` per 2x output frame), and `+7.25 MB` VRAM. `cedryu-bench` and `cedryud` suppress `FPS/W` when `rapl:package-0` is paired with a non-Intel discrete GPU.

### Real-World Layer Runs (1280×720, `blit=false`)

| Workload | Mode / Profile | Swapchain Format | Present Mode | Result | Fallbacks |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `vkcube` (16,680-frame soak) | Single-GPU (`18.18 MB`) | `B8G8R8A8_UNORM` | `FIFO` | `30.0 → 60.0 FPS` | `0` |
| `vkmark` (`texture:duration=10`) | Single-GPU (`18.18 MB`) | `R16G16B16A16_SFLOAT` | `MAILBOX` | `94.0–99.4 → 188.1–198.7 FPS` steady (`pace=3.33–3.94 ms`) | `0` |
| `mpv --vo=gpu-next --gpu-api=vulkan` | Single-GPU (`18.18 MB`) | `A2B10G10R10_UNORM_PACK32` | `FIFO` | `30.0 → 60.0 FPS` (480 frames, hard-cut/crosshair torture clip) | `0` |
| `supertuxkart` (3D gameplay) | Offload `MX330 -> Iris Xe` + Pass 7B (`25.59 MB`) | `B8G8R8A8_UNORM` | `FIFO` / `--no-pacer` | `60 FPS` locked output with active-tile neural refinement | `0` |

## Installation (`v0.3.2`)

> **Binary Compatibility Note:** Official `v0.3.2` prebuilt binaries (`x86_64` and `aarch64`) are built on Ubuntu 24.04 and require **`glibc 2.39+`** (compatible with SteamOS, Arch Linux, Fedora, Bazzite, and Ubuntu 24.04+). On Ubuntu 22.04 or Debian 12, build from source with `./install.sh`.
>
> If switching between a user-local `~/.local` install and a system package (`.deb` / `.pkg.tar.zst` / `.rpm`), run `./uninstall.sh` first so `VK_LAYER_CEDRYU_flow` is not registered twice.

### 1. SteamOS / Portable Tarball (`x86_64` & `aarch64` — Update-Safe, No `steamos-readonly disable`)

Installs into `~/.local/` (`libcedryu_layer.so`, `cedryu-run`, `cedryu-bench`, `cedryud`, `ui`, `micro_refiner_fp16.bin`, and `~/.local/share/vulkan/implicit_layer.d/VkLayer_cedryu_flow.json`), surviving SteamOS system updates without modifying `/usr`:

```bash
tar -xzf cedryu-flow-0.3.2-linux-x86_64.tar.gz
cd cedryu-flow-0.3.2-linux-x86_64
./install.sh --prefix "$HOME/.local" --skip-build
```

### 2. Bazzite & Fedora / Nobara (`.rpm` — `x86_64` & `aarch64`)

- **Bazzite (Atomic / `rpm-ostree`, persistent across image updates):**
  ```bash
  rpm-ostree install ./cedryu-flow-0.3.2-1.*.x86_64.rpm
  systemctl reboot
  ```
- **Fedora / Nobara Workstation (`dnf`):**
  ```bash
  sudo dnf install ./cedryu-flow-0.3.2-1.*.x86_64.rpm
  ```

### 3. Arch Linux / CachyOS / EndeavourOS (`.pkg.tar.zst` — `x86_64`)

```bash
sudo pacman -U ./cedryu-flow-0.3.2-1-x86_64.pkg.tar.zst
# Or build from local PKGBUILD: cd packaging/arch && makepkg -si
```

### 4. Debian Testing / Ubuntu 24.04+ / Mint 22+ (`.deb` — `amd64` & `arm64`)

```bash
sudo apt install ./cedryu-flow_0.3.2_amd64.deb
```

### 5. Build From Source (Rust / Cargo `1.88+`)

```bash
./install.sh
```

Uninstall user-local files with `./uninstall.sh` (or remove system packages via `apt remove`, `pacman -R`, `dnf remove`, or `rpm-ostree uninstall cedryu-flow`).

## Usage

```bash
# Dual-GPU laptop offload (NVIDIA renders game -> Intel iGPU runs CNFG + Pass 7B micro-refiner)
cedryu-run --gpu nvidia --offload --cnfg-gpu intel --no-pacer --scale 0.50 --fps 60 -- supertuxkart

# Persist preferred defaults once in ~/.config/cedryu-flow/config.env (or via `cedryud --app`),
# then launch desktop games or Steam titles with a single command:
cedryu-run --fps 60 -- %command%

# SteamOS / Bazzite Gaming Mode (already inside top-level gamescope; avoid nested gamescope):
cedryu-run --no-gamescope -- %command%
# (For user-local SteamOS install: /home/deck/.local/bin/cedryu-run --no-gamescope -- %command%)

# Per-game overrides (disable cross-GPU offload or Pass 7B neural micro-refiner for one launch)
cedryu-run --no-offload --no-refiner --fps 60 -- %command%

# Gamescope-wrapped 30 -> 60 FPS video test
cedryu-run --res 1280x720 --fps 60 -- \
  mpv --vo=gpu-next --gpu-api=vulkan --loop /path/to/30fps_clip.mp4
```

### Post-Install Verification

```bash
# Verify dynamic library linkage & Vulkan implicit layer discovery
ENABLE_CEDRYU=1 vulkaninfo --summary 2>&1 | grep -i -C 1 cedryu

# Run standalone Vulkan compute pipeline smoke test
cedryu-bench --profile universal --width 1280 --height 720 --frames 30
```

### Environment Variables

| Variable | Effect |
| :--- | :--- |
| `ENABLE_CEDRYU=1` | Enables `VK_LAYER_CEDRYU_flow` |
| `DISABLE_CEDRYU=1` | Force-disables the layer |
| `CEDRYU_DEBUG_LAYER=1` | Prints active tier, VRAM cap, offload state, swapchain format, and FPS stats to stderr |
| `CEDRYU_FLOW_SCALE=<0.25-1.0>` | Optical-flow working resolution scale (default: `0.50`) |
| `CEDRYU_GPU=auto\|nvidia\|amd\|intel\|VID:DID` | Primary render GPU lock policy |
| `CEDRYU_OFFLOAD=0\|1` | Enables cross-GPU DMA-BUF offload in `cedryu-run` (`config.env` friendly) |
| `CEDRYU_CNFG_GPU=auto\|intel\|amd\|nvidia\|VID:DID` | Secondary GPU target for CNFG compute under `--offload` |
| `CEDRYU_MICRO_REFINER=0\|1` | Enables/disables Pass 7B sparse neural micro-refiner (default: `1` when tier permits) |
| `CEDRYU_FORCE_REFINER_MODE=1` | Forces Pass 7B `SubgroupFp16Fallback` on single-GPU low-VRAM profiles (e.g. handheld testing) |
| `CEDRYU_REFINER_WEIGHTS=<path>` | Overrides embedded/system `micro_refiner_fp16.bin` with a custom `29,192`-byte FP16 weight file |
| `CEDRYU_PACE_ALL=1` | Forces half-frame pacing even in `FIFO` mode |
| `CEDRYU_NO_PACER=1` | Disables software half-frame pacing |
| `CEDRYU_FORCE_BARRIER_V1=1` | Forces Vulkan 1.0 `vkCmdPipelineBarrier` fallback |
| `CEDRYU_FLAGS=<bitmask>` | Debug/runtime visualization flags (e.g. `2` flow debug, `4` HUD mask overlay) |

## Control Panel, QAM Mode & Gamepad Navigation

All `v0.3.2` release packages bundle `cedryud`, `crates/cedryu-ui`, and `/usr/share/cedryu-flow/weights/micro_refiner_fp16.bin`:

- Launch the zero-Electron control panel via `cedryud --app` (or from your desktop application menu under **Cedryu Flow**).
- Configure **Frame Generation**, **Optical Flow Scale**, **GPU Lock**, **Cross-GPU Offload (`--cnfg-gpu`)**, and **Pass 7B Neural Micro-Refiner**, persisted atomically to `~/.config/cedryu-flow/config.env` with live Steam Launch Options preview.
- **Compact QAM Mode:** Click **QAM**, press `Alt+Q`, or open `?mode=qam` for a Steam Deck Quick Access Menu single-column layout (`<= 440px`).
- **Native Gamepad Navigation:** Navigate with D-Pad / Left Stick, `A` to toggle/select, `B` to back out, `LB`/`RB` to switch Simple/Expert, and `View` to toggle QAM.
- **Optional Background Daemon (`systemd --user`):**
  ```bash
  install -Dm644 packaging/systemd/cedryud.service ~/.config/systemd/user/cedryud.service
  systemctl --user enable --now cedryud
  ```

## Reproducible HUD & Hard-Cut Torture Test

```bash
ffmpeg -y -f lavfi -i "testsrc2=size=1280x720:rate=30:duration=15" \
  -vf "scroll=h=0.015,negate=enable='gt(mod(t,4),2)',drawbox=x=40:y=40:w=240:h=48:color=black@0.85:t=fill,drawbox=x=40:y=40:w=240:h=48:color=white:t=2,drawbox=x=639:y=340:w=2:h=40:color=lime:t=fill,drawbox=x=620:y=359:w=40:h=2:color=lime:t=fill" \
  -c:v libx264 -pix_fmt yuv420p /tmp/cedryu_torture.mp4

cedryu-run --res 1280x720 --fps 60 --debug -- \
  mpv --vo=gpu-next --gpu-api=vulkan --loop /tmp/cedryu_torture.mp4
```

## Gamescope Compositor-Isolated Mode & Safety Notes

- On desktop sessions, `cedryu-run` defaults to `--compositor`, attaching `libcedryu_layer.so` to nested `gamescope` while setting `DISABLE_CEDRYU=1` on the game process (zero game-process injection). Inside embedded SteamOS/Bazzite Gaming Mode (`GAMESCOPE_WAYLAND_DISPLAY`), use `--no-gamescope` (or automatic `--in-process` fallback).
- **Anti-Cheat Notice:** Do not use in-process Vulkan layer injection with anti-cheat protected multiplayer games.
- **Single-GPU Headroom vs. Offload:** External optical-flow frame generation has no access to engine depth buffers or motion vectors and trades spare compute headroom for 2x output smoothness. On GPU-saturated single-GPU systems, prefer **720p/800p caps**, **60 → 120 Hz** targets, or **dual-GPU `--offload`**.
- **Hardware Validation Scope:** Reference measurements were validated on NVIDIA GeForce MX330 + Intel Iris Xe. AMD RADV / Steam Deck (800p) and Intel Arc test reports are welcome.

## License

Licensed under **Apache-2.0**. See `LICENSE`, `THIRD_PARTY_NOTICES.md`, and `DISCLAIMER.md`.
