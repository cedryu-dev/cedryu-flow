# Cedryu Flow (`v0.1.0`)

**Ultra-Low-VRAM Out-of-Process Frame Interpolation & Spatial Upscaling Engine Built with Vulkan 1.3**

`Cedryu Flow` is a clean-room, Apache-2.0 licensed frame generation and upscaling architecture engineered for **4 GB low-VRAM laptops**, **integrated GPUs**, and **Linux / SteamOS Wayland gaming**. By decoupling precomputed hardware-cached bidirectional optical flow (`BiFlowTex`) from a zero-bank-conflict `RGB9E5 [18][19]` LDS synthesis pass, `Cedryu Flow` locks private compute VRAM under **`< 28 MB`** (`18.18 – 18.34 MB` measured at `720p -> 1080p`) while remaining **100% physically isolated** from game process memory.

---

## Validated Hardware Benchmarks (`v0.1.0`, `720p -> 1080p` 2x)

| GPU Platform | Active Profile (`FlowScale 0.50` + `NES v3.0`) | New Frame (Pass 1+2) | VBlank Interp (Pass 3) | Private VRAM | Dynamic Edge PSNR / SSIM | Static HUD MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Intel Iris Xe (TGL GT2)** | `IntelXeLowGrf` | `8.86 ms` | **`6.26 ms`** (`122 FPS`) | **`18.34 MB`** | **`35.35 dB` / `0.9902`** (`34.63 dB` Full) | **`0.0000`** |
| **NVIDIA GeForce MX330 (2 GB)** | `LiteFusedTinyVram` | `8.71 ms` | **`6.91 ms`** (`118 FPS`) | **`18.18 MB`** | **`35.32 dB` / `0.9903`** (`34.66 dB` Full) | **`0.0000`** |

*(Native `720p -> 720p` on NVIDIA MX330 achieves **`2.18 ms`** VBlank synthesis latency / **`187 FPS (38.56 dB PSNR)`** max engine throughput.)*

---

## Workspace Architecture

```text
cedryu-flow/
├── Cargo.toml                  # Pure Rust Edition 2021 Virtual Workspace (Apache-2.0)
├── docs/ARCHITECTURE.md        # Master Engineering Specification (v0.1.0)
├── config/                     # Default configuration (cedryuflow.default.toml)
├── shaders/
│   ├── common/                 # 64B Push Constants, calibrated HDR soft-knee Oklab & Weber-Fechner Census
│   ├── lite/                   # Retinal-BiFlow + Hardware BiFlowTex + RGB9E5 [18][19] zero-conflict LDS RCAS
│   └── deep/                   # 8-Pass DeepQuality pipeline & Neural Extension Slot (NES)
├── crates/
│   ├── cedryu-core/            # Vulkan 1.3 compute engine, 6-tier probe, dual rings, VkPipelineCache & cedryu-bench
│   ├── cedryu-proxy/           # GamescopeNested (WAYLAND_DISPLAY=cedryu-0), PipeWire Window-Cast & DRM Syncobj
│   ├── cedryu-pacer/           # Tri-Mode Pacer, Asymmetric Dual-Speed VRR & Anti-Lag Watchdog Dam
│   ├── cedryu-governor/        # Zero-stall EMA GPU load governor
│   ├── cedryu-ipc/             # 64-Byte Cache-Line Atomic SeqLock SHM, Unix Socket & 4-Tier Adaptive i18n
│   ├── cedryud/                # <10 MB control-plane daemon & Super+F11 zero-latency toggle
│   └── cedryu-ui/              # On-demand SteamOS frosted-glass UI (5 offline locales, destroyed on close)
├── plugins/cedryu-deck/        # BSD-3-Clause SteamOS QAM plugin boundary
└── tools/                      # Quantitative PSNR/SSIM evaluator & interactive browser visual verifier
```

---

## Quick Start

```bash
# Run all workspace unit tests & build release binaries
cargo test --workspace
cargo build --release --workspace

# Launch lightweight control-plane daemon
./target/release/cedryud

# Run real GPU interpolation benchmark & launch interactive visual inspection UI
./target/release/cedryu-bench --width 1280 --height 720 --dst-width 1920 --dst-height 1080
python3 tools/interactive_verify.py
```

---

## License & Clean-Room Compliance

Licensed under the **Apache License, Version 2.0** (`LICENSE`). See `DISCLAIMER.md`, `THIRD_PARTY_NOTICES.md`, and `OFL.txt` for non-intrusive out-of-process design and third-party open-source attributions.
