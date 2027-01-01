#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-video AAA stress triplet generator + real Vulkan Stage 3 (.ppm) dumper."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image


def write_ppm_p6(path: Path, rgb_u8: np.ndarray) -> None:
    h, w, _ = rgb_u8.shape
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + np.ascontiguousarray(rgb_u8).tobytes())


def load_real_textures(src_dir: Path, rng: np.random.Generator, max_imgs: int = 16) -> list[np.ndarray]:
    if not src_dir.is_dir():
        return []
    files = sorted(src_dir.glob("*.png"))
    if not files:
        return []
    idxs = np.linspace(0, len(files) - 1, num=min(max_imgs, len(files)), dtype=int)
    texs = []
    for idx in idxs:
        arr = np.asarray(Image.open(files[idx]).convert("RGB"), dtype=np.float32) / 255.0
        texs.append(arr)
    return texs


def make_procedural_bg(h: int, w: int, rng: np.random.Generator, real_texs: list[np.ndarray]) -> np.ndarray:
    """Create a rich, tileable background (mix of real game textures + multi-freq procedural PBR)."""
    if real_texs and rng.random() < 0.55:
        src = real_texs[int(rng.integers(0, len(real_texs)))]
        im = Image.fromarray(np.clip(src * 255.0, 0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)
        bg = np.asarray(im, dtype=np.float32) / 255.0
        perm = rng.permutation(3)
        bg = bg[..., perm]
        gamma = float(rng.uniform(0.75, 1.55))
        gain = float(rng.uniform(0.55, 1.15))
        bg = np.clip((bg ** gamma) * gain, 0.0, 1.0)
        return bg

    yy, xx = np.meshgrid(np.linspace(0, 1, h, dtype=np.float32), np.linspace(0, 1, w, dtype=np.float32), indexing="ij")
    c0 = rng.uniform(0.03, 0.55, size=(1, 1, 3)).astype(np.float32)
    c1 = rng.uniform(0.10, 0.85, size=(1, 1, 3)).astype(np.float32)
    bg = c0 * (1.0 - yy[..., None]) + c1 * yy[..., None]

    for freq in (4.0, 11.0, 27.0):
        ang = float(rng.uniform(0.0, np.pi))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        wave = 0.5 + 0.5 * np.sin((xx * np.cos(ang) + yy * np.sin(ang)) * freq * 2.0 * np.pi + ph)
        tint = rng.uniform(-0.18, 0.22, size=(1, 1, 3)).astype(np.float32)
        bg = bg + (wave[..., None] - 0.5) * tint

    for _ in range(18):
        bh_lo = min(8, max(1, h // 6))
        bw_lo = min(8, max(1, w // 6))
        bh = int(rng.integers(bh_lo, max(bh_lo + 1, h // 4)))
        bw = int(rng.integers(bw_lo, max(bw_lo + 1, w // 4)))
        y0 = int(rng.integers(0, max(1, h - bh)))
        x0 = int(rng.integers(0, max(1, w - bw)))
        col = rng.uniform(0.02, 0.95, size=(1, 1, 3)).astype(np.float32)
        bg[y0 : y0 + bh, x0 : x0 + bw] = 0.35 * bg[y0 : y0 + bh, x0 : x0 + bw] + 0.65 * col

    return np.clip(bg, 0.0, 1.0)


def shift_layer(img: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Subpixel bilinear wrap shift for exact t=0, 0.5, 1.0 ground-truth motion."""
    h, w, _ = img.shape
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    sx = (xx - dx) % w
    sy = (yy - dy) % h
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    fx = (sx - x0)[..., None]
    fy = (sy - y0)[..., None]
    return (
        img[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + img[y0, x1] * fx * (1.0 - fy)
        + img[y1, x0] * (1.0 - fx) * fy
        + img[y1, x1] * fx * fy
    )


def render_triplet(h: int, w: int, rng: np.random.Generator, real_texs: list[np.ndarray]) -> list[np.ndarray]:
    bg = make_procedural_bg(h, w, rng, real_texs)

    bg_vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(4.0, 14.0))
    bg_vy = float(rng.uniform(-4.5, 4.5))

    n_occ = int(rng.integers(3, 6))
    occluders = []
    for _ in range(n_occ):
        ow = int(rng.integers(48, 150))
        oh = int(rng.integers(48, 140))
        x0 = float(rng.uniform(40, w - ow - 40))
        y0 = float(rng.uniform(40, h - oh - 40))
        vx = float(rng.uniform(-16.0, 16.0))
        vy = float(rng.uniform(-6.0, 6.0))
        if abs(vx - bg_vx) < 5.0:
            vx = -bg_vx * float(rng.uniform(0.6, 1.3))
        tex = make_procedural_bg(oh, ow, rng, real_texs if rng.random() < 0.4 else [])
        rim = rng.uniform(0.0, 1.0, size=(3,)).astype(np.float32)
        tex[:2, :] = rim
        tex[-2:, :] = rim
        tex[:, :2] = rim
        tex[:, -2:] = rim
        occluders.append((x0, y0, ow, oh, vx, vy, tex))

    has_fence = rng.random() < 0.70
    fence_vx = float(rng.choice([-1.0, 1.0]) * rng.uniform(6.0, 16.0))
    fence_step = int(rng.integers(14, 28))
    fence_w = int(rng.integers(1, 4))
    fence_col = rng.uniform(0.05, 0.92, size=(3,)).astype(np.float32)
    fence_y0 = int(rng.integers(h // 4, h // 2))
    fence_y1 = int(rng.integers(h * 3 // 4, h - 16))

    has_refl = rng.random() < 0.60
    refl_vx = -bg_vx * float(rng.uniform(0.5, 1.2))
    refl_alpha = float(rng.uniform(0.12, 0.26))
    refl_col = rng.uniform(0.6, 1.0, size=(1, 1, 3)).astype(np.float32)

    hud_col = np.array([0.95, 0.96, 0.98], dtype=np.float32)
    hud_bar_col = np.array([0.92, 0.18, 0.18], dtype=np.float32)
    cx, cy = w // 2, h // 2

    frames = []
    for t in (0.0, 0.5, 1.0):
        canvas = shift_layer(bg, bg_vx * t, bg_vy * t)

        if has_refl:
            yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
            band = 0.5 + 0.5 * np.sin(((xx - refl_vx * t) * 0.045 + yy * 0.02))
            mask = np.clip((band - 0.65) / 0.35, 0.0, 1.0)[..., None] * refl_alpha
            canvas = canvas * (1.0 - mask) + refl_col * mask

        for x0, y0, ow, oh, vx, vy, tex in occluders:
            xi = int(round(x0 + vx * t))
            yi = int(round(y0 + vy * t))
            sx0, sy0 = max(0, xi), max(0, yi)
            sx1, sy1 = min(w, xi + ow), min(h, yi + oh)
            if sx1 > sx0 and sy1 > sy0:
                canvas[sy0:sy1, sx0:sx1] = tex[sy0 - yi : sy1 - yi, sx0 - xi : sx1 - xi]

        if has_fence:
            offset = int(round(fence_vx * t)) % fence_step
            for bx in range(offset, w, fence_step):
                canvas[fence_y0:fence_y1, bx : min(w, bx + fence_w)] = fence_col
            canvas[fence_y0 : fence_y0 + 2, :] = fence_col
            canvas[fence_y1 - 2 : fence_y1, :] = fence_col

        canvas[cy - 1 : cy + 1, cx - 12 : cx - 3] = hud_col
        canvas[cy - 1 : cy + 1, cx + 4 : cx + 13] = hud_col
        canvas[cy - 12 : cy - 3, cx - 1 : cx + 1] = hud_col
        canvas[cy + 4 : cy + 13, cx - 1 : cx + 1] = hud_col
        canvas[20:34, 24:184] = 0.08
        canvas[22:32, 26:142] = hud_bar_col
        canvas[h - 110 : h - 20, w - 120 : w - 118] = hud_col
        canvas[h - 110 : h - 20, w - 22 : w - 20] = hud_col
        canvas[h - 110 : h - 108, w - 120 : w - 20] = hud_col
        canvas[h - 22 : h - 20, w - 120 : w - 20] = hud_col

        grain = rng.normal(0.0, 0.004, size=canvas.shape).astype(np.float32)
        frames.append(np.clip((canvas + grain) * 255.0, 0, 255).astype(np.uint8))
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--triplets", type=int, default=80)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--height", type=int, default=432)
    ap.add_argument("--profile", type=str, default="intel")
    ap.add_argument("--flow-scale", type=str, default="0.50")
    ap.add_argument("--frames-dir", type=Path, default=Path("demo_out/aaa_stage3_frames"))
    ap.add_argument("--stage3-dir", type=Path, default=Path("demo_out/aaa_stage3_ppm"))
    ap.add_argument("--real-tex-dir", type=Path, default=Path("demo_out/train_frames_60fps"))
    ap.add_argument("--bench-bin", type=Path, default=Path("target/release/cedryu-bench"))
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    args.frames_dir.mkdir(parents=True, exist_ok=True)
    args.stage3_dir.mkdir(parents=True, exist_ok=True)
    for old in list(args.frames_dir.glob("*.png")) + list(args.stage3_dir.glob("s3_*.ppm")):
        old.unlink()

    rng = np.random.default_rng(args.seed)
    real_texs = load_real_textures(args.real_tex_dir, rng)
    print(f"[gen] Generating {args.triplets} AAA stress triplets ({args.width}x{args.height}), real textures={len(real_texs)}")

    env = os.environ.copy()
    env["CEDRYU_MICRO_REFINER"] = "0"
    env["CEDRYU_FORCE_REFINER_MODE"] = "0"

    tmp_f0 = Path("/tmp/cedryu_aaa_f0.ppm")
    tmp_f1 = Path("/tmp/cedryu_aaa_f1.ppm")

    for k in range(args.triplets):
        idx = k * 3
        f0, fm, f1 = render_triplet(args.height, args.width, rng, real_texs)
        Image.fromarray(f0).save(args.frames_dir / f"frame_{idx:05d}.png")
        Image.fromarray(fm).save(args.frames_dir / f"frame_{idx + 1:05d}.png")
        Image.fromarray(f1).save(args.frames_dir / f"frame_{idx + 2:05d}.png")

        write_ppm_p6(tmp_f0, f0)
        write_ppm_p6(tmp_f1, f1)
        out_ppm = args.stage3_dir / f"s3_{idx:05d}.ppm"

        cmd = [
            str(args.bench_bin),
            "--profile", args.profile,
            "--width", str(args.width),
            "--height", str(args.height),
            "--dst-width", str(args.width),
            "--dst-height", str(args.height),
            "--flow-scale", args.flow_scale,
            "--alpha", "0.5",
            "--no-osd",
            "--dump-ppm",
            "--input-f0", str(tmp_f0),
            "--input-f1", str(tmp_f1),
            "--out-ppm", str(out_ppm),
        ]
        res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0 or not out_ppm.is_file() or out_ppm.stat().st_size == 0:
            print(f"[ERROR] cedryu-bench failed at triplet {k}:\n{res.stdout}", file=sys.stderr)
            return 1
        if (k + 1) % 20 == 0 or (k + 1) == args.triplets:
            print(f"[gen] Vulkan Stage 3 dumped {k + 1}/{args.triplets} ({out_ppm.name})")

    tmp_f0.unlink(missing_ok=True)
    tmp_f1.unlink(missing_ok=True)
    print(f"[OK] Ready: {args.triplets} triplets in {args.frames_dir} + {args.stage3_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
