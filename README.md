# cedryu-flow

Lightweight Vulkan 1.3 optical-flow 2x frame generation engine built as a native `dlopen`-ready shared library (`libcedryuflow.so`) for Gamescope and low-overhead compositors.

## Pipeline Overview

1. **Pass 1 (`stage1_spd_pyramid.comp`)** — Single-Pass Downsample (SPD) OkLab + Census feature pyramid generation.
2. **Pass 2 (`stage2_flow_refine.comp`)** — Coarse-to-fine optical flow search (L2 -> L1 -> L0) with temporal prior regularization and single-pass Lucas-Kanade subpixel refinement.
3. **Pass 3 (`stage3_synth_easu_osd.comp`)** — 8x8 workgroup bidirectional frame synthesis, 2-tier EASU upscaling (zero-branch passthrough when `dst == src`), and optional OSD overlay.

## Multi-GPU SPIR-V Profiles

`build.rs` compiles and embeds four shader variants selected automatically at runtime:

| Variant | Target | Subgroup | `spirv-opt` |
| :--- | :--- | :---: | :---: |
| `nvidia` | NVIDIA (Warp32) | Enabled | Enabled |
| `amd` | AMD (Wave64/32) | Enabled | Disabled |
| `universal_sg` | Intel / Mesa / Others (Vulkan 1.3 Subgroup) | Enabled | Disabled |
| `universal` | Fallback for devices without subgroup arithmetic | Disabled | Disabled |

## Build & Benchmark

Requires Rust (2021 edition), Vulkan 1.3 loader/driver, and `glslangValidator` (or `glslc`) + optional `spirv-opt`.

```bash
cargo build --release

# Built-in synthetic benchmark
./target/release/cedryu-bench --dst-width 1920 --dst-height 1080 --flow-scale 0.40 --no-osd

# External PPM sequence benchmark (force Intel ICD via VK_ICD_FILENAMES if needed)
./target/release/cedryu-bench \
  --input-seq tests/real_sim/m3.ppm,tests/real_sim/m2.ppm,tests/real_sim/m1.ppm,tests/real_sim/f0.ppm,tests/real_sim/f1.ppm \
  --dst-width 1920 --dst-height 1080 --flow-scale 0.40 --sharpness 0.0 --no-osd
```

## Verified Performance (`flow-scale 0.40`, 5-run median)

| GPU | Output | VRAM | VBlank Interp (Pass 3) | 2x Avg / Frame | Throughput | PSNR (`real_sim`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| NVIDIA GeForce MX330 | 720p | 13.05 MB | 1.124 ms | 1.879 ms | 532 FPS | 37.316 dB |
| NVIDIA GeForce MX330 | 1080p | 13.05 MB | 3.460 ms | 3.237 ms | 309 FPS | 33.801 dB |
| Intel Iris Xe (TGL GT2) | 720p | 11.53 MB | 1.377 ms | 2.948 ms | 339 FPS | 37.325 dB |
| Intel Iris Xe (TGL GT2) | 1080p | 11.53 MB | 2.886 ms | 3.294 ms | 304 FPS | 33.818 dB |

## License

Apache-2.0
