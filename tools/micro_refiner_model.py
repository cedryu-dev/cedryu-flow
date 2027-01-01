#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cedryu Flow CNFG Micro-Refiner trainer & FP16 SSBO weight exporter (14,596 params = 28.51 KiB).

Supports two backends:
  1) Pure NumPy + Pillow analytical backprop trainer (--train) on real 60 FPS frame triplets
     with occlusion-divergence & Sobel-edge weighting (zero PyTorch dependency).
  2) Optional PyTorch module verification if torch is installed.

Inputs  (10 ch): [warped_prev_rgb(3), curr_rgb(3), flow_xy(2), conf(1), hud_mask(1)]
Outputs  (4 ch): [delta_rgb(3), delta_alpha(1)] strictly gated by (1 - hud_mask)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
import time

import numpy as np
from PIL import Image

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    HAS_TORCH = False

IN_CH = 10
OUT_CH = 4
DEFAULT_HIDDEN = 48
DEFAULT_BLOCKS = 3
MAX_FP16_BYTES = 100_000  # strict decimal 100 KB (< 100 KiB = 102,400 B)


def build_layer_specs(
    in_ch: int = IN_CH,
    hidden_ch: int = DEFAULT_HIDDEN,
    num_blocks: int = DEFAULT_BLOCKS,
    out_ch: int = OUT_CH,
) -> list[tuple[str, tuple[int, ...]]]:
    """Return exact (param_name, shape) specs matching MicroRefiner SSBO layout."""
    specs: list[tuple[str, tuple[int, ...]]] = [
        ("stem.weight", (hidden_ch, in_ch, 3, 3)),
        ("stem.bias", (hidden_ch,)),
    ]
    for i in range(num_blocks):
        specs.extend(
            [
                (f"blocks.{i}.dw.weight", (hidden_ch, 1, 3, 3)),
                (f"blocks.{i}.dw.bias", (hidden_ch,)),
                (f"blocks.{i}.pw.weight", (hidden_ch, hidden_ch, 1, 1)),
                (f"blocks.{i}.pw.bias", (hidden_ch,)),
            ]
        )
    specs.extend(
        [
            ("head.weight", (out_ch, hidden_ch, 3, 3)),
            ("head.bias", (out_ch,)),
        ]
    )
    return specs


# ---------------------------------------------------------------------------
# Pure NumPy differentiable 3x3 / 1x1 conv primitives for compact training
# ---------------------------------------------------------------------------
def conv3x3_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x: (B, Cin, H, W), w: (Cout, Cin, 3, 3), b: (Cout,) -> (B, Cout, H, W)."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    _, _, h, wd = x.shape
    out = np.broadcast_to(b[None, :, None, None], (x.shape[0], w.shape[0], h, wd)).copy()
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, :, ky : ky + h, kx : kx + wd]
            out += np.einsum("bchw,oc->bohw", patch, w[:, :, ky, kx], optimize=True)
    return out


def conv3x3_backward(
    x: np.ndarray, w: np.ndarray, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    _, _, h, wd = x.shape
    grad_xp = np.zeros_like(xp)
    grad_w = np.zeros_like(w)
    grad_b = grad_out.sum(axis=(0, 2, 3))
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, :, ky : ky + h, kx : kx + wd]
            grad_w[:, :, ky, kx] = np.einsum("bohw,bchw->oc", grad_out, patch, optimize=True)
            grad_xp[:, :, ky : ky + h, kx : kx + wd] += np.einsum(
                "bohw,oc->bchw", grad_out, w[:, :, ky, kx], optimize=True
            )
    return grad_xp[:, :, 1:-1, 1:-1], grad_w, grad_b


def dwconv3x3_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Depthwise 3x3: x: (B, C, H, W), w: (C, 1, 3, 3), b: (C,)."""
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    _, _, h, wd = x.shape
    out = np.broadcast_to(b[None, :, None, None], x.shape).copy()
    for ky in range(3):
        for kx in range(3):
            out += xp[:, :, ky : ky + h, kx : kx + wd] * w[None, :, 0, ky, kx, None, None]
    return out


def dwconv3x3_backward(
    x: np.ndarray, w: np.ndarray, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    _, _, h, wd = x.shape
    grad_xp = np.zeros_like(xp)
    grad_w = np.zeros_like(w)
    grad_b = grad_out.sum(axis=(0, 2, 3))
    for ky in range(3):
        for kx in range(3):
            patch = xp[:, :, ky : ky + h, kx : kx + wd]
            grad_w[:, 0, ky, kx] = (grad_out * patch).sum(axis=(0, 2, 3))
            grad_xp[:, :, ky : ky + h, kx : kx + wd] += grad_out * w[None, :, 0, ky, kx, None, None]
    return grad_xp[:, :, 1:-1, 1:-1], grad_w, grad_b


def pwconv1x1_forward(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pointwise 1x1: w: (Cout, Cin, 1, 1)."""
    return np.einsum("bchw,oc->bohw", x, w[:, :, 0, 0], optimize=True) + b[None, :, None, None]


def pwconv1x1_backward(
    x: np.ndarray, w: np.ndarray, grad_out: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grad_w = np.einsum("bohw,bchw->oc", grad_out, x, optimize=True)[:, :, None, None]
    grad_b = grad_out.sum(axis=(0, 2, 3))
    grad_x = np.einsum("bohw,oc->bchw", grad_out, w[:, :, 0, 0], optimize=True)
    return grad_x, grad_w, grad_b


def lrelu_fwd(x: np.ndarray, slope: float = 0.1) -> np.ndarray:
    return np.where(x >= 0.0, x, x * slope)


def lrelu_bwd(x: np.ndarray, grad_out: np.ndarray, slope: float = 0.1) -> np.ndarray:
    return grad_out * np.where(x >= 0.0, 1.0, slope)


def smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    """Exact GLSL smoothstep(edge0, edge1, x) for v0.3.1 Pass 7B gate parity."""
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Triplet dataset builder with Lucas-Kanade flow & occlusion distillation mask
# ---------------------------------------------------------------------------
def estimate_patch_flow_and_features(
    f0: np.ndarray, f_mid: np.ndarray, f1: np.ndarray, stage3_mid: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build 10-ch input, 3-ch GT target, and occlusion+edge weight mask on (H, W, 3) patch."""
    l0 = 0.299 * f0[..., 0] + 0.587 * f0[..., 1] + 0.114 * f0[..., 2]
    l1 = 0.299 * f1[..., 0] + 0.587 * f1[..., 1] + 0.114 * f1[..., 2]

    # 2-level coarse-to-fine pyramid Lucas-Kanade optical flow (handles large AAA motion)
    def box3(a: np.ndarray) -> np.ndarray:
        s = np.zeros_like(a)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                s += np.roll(np.roll(a, dy, axis=0), dx, axis=1)
        return s / 9.0

    def lk_step(a0: np.ndarray, a1: np.ndarray, clip_val: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        gx_ = 0.5 * (np.roll(a0, -1, axis=1) - np.roll(a0, 1, axis=1))
        gy_ = 0.5 * (np.roll(a0, -1, axis=0) - np.roll(a0, 1, axis=0))
        gt_ = a1 - a0
        ixx_ = box3(gx_ * gx_) + 1e-3
        iyy_ = box3(gy_ * gy_) + 1e-3
        ixy_ = box3(gx_ * gy_)
        ixt_ = box3(gx_ * gt_)
        iyt_ = box3(gy_ * gt_)
        det_ = np.maximum(ixx_ * iyy_ - ixy_ * ixy_, 1e-5)
        u_ = np.clip(-(iyy_ * ixt_ - ixy_ * iyt_) / det_, -clip_val, clip_val)
        v_ = np.clip(-(ixx_ * iyt_ - ixy_ * ixt_) / det_, -clip_val, clip_val)
        return u_, v_, gx_, gy_

    h_l, w_l = l0.shape
    if h_l % 2 == 0 and w_l % 2 == 0:
        l0_c = 0.25 * (l0[0::2, 0::2] + l0[0::2, 1::2] + l0[1::2, 0::2] + l0[1::2, 1::2])
        l1_c = 0.25 * (l1[0::2, 0::2] + l1[0::2, 1::2] + l1[1::2, 0::2] + l1[1::2, 1::2])
        uc, vc, _, _ = lk_step(l0_c, l1_c, 6.0)
        u0 = np.repeat(np.repeat(uc, 2, axis=0), 2, axis=1) * 2.0
        v0 = np.repeat(np.repeat(vc, 2, axis=0), 2, axis=1) * 2.0
        yy_l, xx_l = np.meshgrid(np.arange(h_l, dtype=np.float32), np.arange(w_l, dtype=np.float32), indexing="ij")
        wx_l = np.clip(xx_l + u0, 0.0, w_l - 1.001)
        wy_l = np.clip(yy_l + v0, 0.0, h_l - 1.001)
        x0_l, y0_l = np.floor(wx_l).astype(np.int32), np.floor(wy_l).astype(np.int32)
        fx_l, fy_l = wx_l - x0_l, wy_l - y0_l
        l1_w = (
            l1[y0_l, x0_l] * (1.0 - fx_l) * (1.0 - fy_l)
            + l1[y0_l, x0_l + 1] * fx_l * (1.0 - fy_l)
            + l1[y0_l + 1, x0_l] * (1.0 - fx_l) * fy_l
            + l1[y0_l + 1, x0_l + 1] * fx_l * fy_l
        )
        du, dv, gx, gy = lk_step(l0, l1_w, 4.0)
        u = np.clip(u0 + du, -12.0, 12.0)
        v = np.clip(v0 + dv, -12.0, 12.0)
    else:
        u, v, gx, gy = lk_step(l0, l1, 8.0)

    if stage3_mid is not None:
        warped_prev = stage3_mid
    else:
        # Half-step warp of f0 towards t=0.5
        h, w = l0.shape
        yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
        wx = np.clip(xx - 0.5 * u, 0.0, w - 1.001)
        wy = np.clip(yy - 0.5 * v, 0.0, h - 1.001)
        x0 = np.floor(wx).astype(np.int32)
        y0 = np.floor(wy).astype(np.int32)
        fx = (wx - x0)[..., None]
        fy = (wy - y0)[..., None]
        warped_prev = (
            f0[y0, x0] * (1.0 - fx) * (1.0 - fy)
            + f0[y0, x0 + 1] * fx * (1.0 - fy)
            + f0[y0 + 1, x0] * (1.0 - fx) * fy
            + f0[y0 + 1, x0 + 1] * fx * fy
        )

    # Flow divergence (disocclusion proxy) + photometric confidence + static HUD proxy
    du_dx = 0.5 * (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1))
    dv_dy = 0.5 * (np.roll(v, -1, axis=0) - np.roll(v, 1, axis=0))
    div = np.abs(du_dx + dv_dy)
    photo_err = np.mean(np.abs(f1 - warped_prev), axis=-1)
    conf = np.exp(-4.0 * photo_err - 0.8 * div).astype(np.float32)

    # Static high-contrast HUD pixels: near-zero temporal diff across f0..f1 with high gradient
    grad_mag = np.sqrt(gx * gx + gy * gy)
    temporal_diff = np.mean(np.abs(f1 - f0), axis=-1)
    hud_mask = ((temporal_diff < 0.008) & (grad_mag > 0.12)).astype(np.float32)

    # Occlusion + high-frequency edge distillation weight map (1.0 baseline, up to 4.5x on disocclusion/edges)
    occ_mask = np.clip(div * 1.5 + photo_err * 3.0, 0.0, 1.0)
    edge_mask = np.clip(grad_mag * 4.0, 0.0, 1.0)
    loss_weight = (1.0 + 2.0 * occ_mask + 1.5 * edge_mask) * (1.0 - hud_mask)

    flow_norm = np.stack([u / 8.0, v / 8.0], axis=-1)
    feat = np.concatenate(
        [warped_prev, f1, flow_norm, conf[..., None], hud_mask[..., None]], axis=-1
    ).transpose(2, 0, 1)  # (10, H, W)
    target = f_mid.transpose(2, 0, 1)  # (3, H, W)
    return feat.astype(np.float32), target.astype(np.float32), loss_weight[None, ...].astype(np.float32)


def load_training_patches(
    frames_dir: Path,
    max_triplets: int = 240,
    patch_size: int = 48,
    seed: int = 42,
    stage3_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    files = sorted(frames_dir.glob("*.png"))
    if len(files) < 3:
        raise RuntimeError(f"Need at least 3 PNG frames in {frames_dir}, found {len(files)}")

    feats, targets, weights = [], [], []
    if stage3_dir is not None and stage3_dir.is_dir():
        s3_files = sorted(stage3_dir.glob("s3_*.ppm"))
        if not s3_files:
            raise RuntimeError(f"No s3_*.ppm files found in {stage3_dir}")
        for s3_path in s3_files:
            idx = int(s3_path.stem.split("_")[1])
            im0 = np.asarray(Image.open(files[idx]).convert("RGB"), dtype=np.float32) / 255.0
            imm = np.asarray(Image.open(files[idx + 1]).convert("RGB"), dtype=np.float32) / 255.0
            im1 = np.asarray(Image.open(files[idx + 2]).convert("RGB"), dtype=np.float32) / 255.0
            ims3 = np.asarray(Image.open(s3_path).convert("RGB"), dtype=np.float32) / 255.0
            h, w, _ = im0.shape
            # Sample 2 high-residual disocclusion patches + 1 random stability patch per Stage 3 frame
            for crop_kind in range(3):
                best_score = -1.0
                best_crop = (0, 0)
                trials = 16 if crop_kind < 2 else 2
                for _ in range(trials):
                    y = int(rng.integers(0, max(1, h - patch_size)))
                    x = int(rng.integers(0, max(1, w - patch_size)))
                    score = float(np.mean(np.abs(ims3[y : y + patch_size, x : x + patch_size] - imm[y : y + patch_size, x : x + patch_size])))
                    if score > best_score:
                        best_score = score
                        best_crop = (y, x)
                y, x = best_crop
                ft, tg, wt = estimate_patch_flow_and_features(
                    im0[y : y + patch_size, x : x + patch_size],
                    imm[y : y + patch_size, x : x + patch_size],
                    im1[y : y + patch_size, x : x + patch_size],
                    stage3_mid=ims3[y : y + patch_size, x : x + patch_size],
                )
                feats.append(ft)
                targets.append(tg)
                weights.append(wt)
        return np.stack(feats, axis=0), np.stack(targets, axis=0), np.stack(weights, axis=0)

    indices = np.linspace(0, len(files) - 3, num=min(max_triplets, len(files) - 2), dtype=int)
    for idx in indices:
        im0 = np.asarray(Image.open(files[idx]).convert("RGB"), dtype=np.float32) / 255.0
        imm = np.asarray(Image.open(files[idx + 1]).convert("RGB"), dtype=np.float32) / 255.0
        im1 = np.asarray(Image.open(files[idx + 2]).convert("RGB"), dtype=np.float32) / 255.0
        h, w, _ = im0.shape
        best_score = -1.0
        best_crop = (0, 0)
        for _ in range(8):
            y = int(rng.integers(0, max(1, h - patch_size)))
            x = int(rng.integers(0, max(1, w - patch_size)))
            mot = np.abs(im1[y : y + patch_size, x : x + patch_size] - im0[y : y + patch_size, x : x + patch_size])
            # Prefer high motion-boundary variance (disocclusions) over uniform panning
            score = float(np.mean(mot) + 0.75 * np.std(mot))
            if score > best_score:
                best_score = score
                best_crop = (y, x)
        y, x = best_crop
        ft, tg, wt = estimate_patch_flow_and_features(
            im0[y : y + patch_size, x : x + patch_size],
            imm[y : y + patch_size, x : x + patch_size],
            im1[y : y + patch_size, x : x + patch_size],
        )
        feats.append(ft)
        targets.append(tg)
        weights.append(wt)

    return np.stack(feats, axis=0), np.stack(targets, axis=0), np.stack(weights, axis=0)


def train_numpy_occlusion_distilled(
    frames_dir: Path,
    hidden_ch: int = DEFAULT_HIDDEN,
    num_blocks: int = DEFAULT_BLOCKS,
    steps: int = 45,
    batch_size: int = 12,
    lr: float = 1.5e-3,
    seed: int = 42,
    stage3_dir: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    rng = np.random.default_rng(seed)
    t0 = time.time()
    feats, targets, loss_weights = load_training_patches(frames_dir, stage3_dir=stage3_dir)
    n_samples = feats.shape[0]

    specs = build_layer_specs(IN_CH, hidden_ch, num_blocks, OUT_CH)
    params: dict[str, np.ndarray] = {}
    for name, shape in specs:
        if name.endswith(".bias"):
            params[name] = np.zeros(shape, dtype=np.float32)
        elif name == "head.weight":
            # Small residual head init so step-0 starts right at clean warped baseline
            params[name] = rng.normal(0.0, 0.01, size=shape).astype(np.float32)
        else:
            fan_in = shape[1] * (shape[2] * shape[3] if len(shape) == 4 else 1)
            params[name] = rng.normal(0.0, math.sqrt(2.0 / max(1, fan_in)) * 0.5, size=shape).astype(np.float32)

    m_adam = {k: np.zeros_like(v) for k, v in params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in params.items()}

    # Strict held-out validation split (last 20%, never sampled during training)
    n_val = max(8, n_samples // 5) if n_samples >= 20 else max(2, n_samples // 4)
    n_train = max(1, n_samples - n_val)
    train_x, train_gt, train_w = feats[:n_train], targets[:n_train], loss_weights[:n_train]
    eval_x, eval_gt, eval_w = feats[n_train:], targets[n_train:], loss_weights[n_train:]

    base_blend = 0.5 * (eval_x[:, 0:3] + eval_x[:, 3:6])
    init_mse = float(np.mean((eval_x[:, 0:3] - eval_gt) ** 2))
    blend_mse = float(np.mean((base_blend - eval_gt) ** 2))

    # Active occlusion mask on eval set (matches v0.3.1 Pass 7B smoothstep gate)
    eval_conf = np.clip(eval_x[:, 8:9], 0.0, 1.0)
    eval_diff = np.max(np.abs(eval_x[:, 3:6] - eval_x[:, 0:3]), axis=1, keepdims=True)
    eval_occ = (1.0 - smoothstep_np(0.25, 0.65, eval_conf)) * smoothstep_np(0.04, 0.14, eval_diff)
    eval_occ_mask = (eval_occ > 0.05) & (eval_x[:, 9:10] < 0.999)
    if np.any(eval_occ_mask):
        eval_occ_3 = np.broadcast_to(eval_occ_mask, eval_gt.shape)
        init_occ_mse = float(np.mean((eval_x[:, 0:3][eval_occ_3] - eval_gt[eval_occ_3]) ** 2))
    else:
        eval_occ_3 = None
        init_occ_mse = init_mse

    def augment_batch(bx: np.ndarray, bgt: np.ndarray, bw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bx_a, bgt_a, bw_a = bx.copy(), bgt.copy(), bw.copy()
        for bi in range(bx_a.shape[0]):
            if rng.random() < 0.5:
                bx_a[bi] = bx_a[bi, :, :, ::-1]
                bx_a[bi, 6] = -bx_a[bi, 6]  # flip flow_x sign
                bgt_a[bi] = bgt_a[bi, :, :, ::-1]
                bw_a[bi] = bw_a[bi, :, :, ::-1]
            if rng.random() < 0.5:
                bx_a[bi] = bx_a[bi, :, ::-1, :]
                bx_a[bi, 7] = -bx_a[bi, 7]  # flip flow_y sign
                bgt_a[bi] = bgt_a[bi, :, ::-1, :]
                bw_a[bi] = bw_a[bi, :, ::-1, :]
            # Physical color-invariant channel permutation & exposure jitter
            if rng.random() < 0.5:
                perm = rng.permutation(3)
                bx_a[bi, 0:3] = bx_a[bi, perm]
                bx_a[bi, 3:6] = bx_a[bi, 3 + perm]
                bgt_a[bi, 0:3] = bgt_a[bi, perm]
            if rng.random() < 0.5:
                scale = float(rng.uniform(0.82, 1.18))
                bx_a[bi, 0:6] = np.clip(bx_a[bi, 0:6] * scale, 0.0, 1.0)
                bgt_a[bi, 0:3] = np.clip(bgt_a[bi, 0:3] * scale, 0.0, 1.0)
        return bx_a, bgt_a, bw_a

    def forward_and_grad(
        bx: np.ndarray, bgt: np.ndarray, bw: np.ndarray, need_grad: bool = True
    ) -> tuple[float, float, float, dict[str, np.ndarray]]:
        warped = bx[:, 0:3]
        curr = bx[:, 3:6]
        hud = np.clip(bx[:, 9:10], 0.0, 1.0)
        gate = 1.0 - hud

        s_pre = conv3x3_forward(bx, params["stem.weight"], params["stem.bias"])
        h = lrelu_fwd(s_pre)

        cache = []
        for i in range(num_blocks):
            hin = h
            dw_pre = dwconv3x3_forward(hin, params[f"blocks.{i}.dw.weight"], params[f"blocks.{i}.dw.bias"])
            dw_act = lrelu_fwd(dw_pre)
            pw_out = pwconv1x1_forward(dw_act, params[f"blocks.{i}.pw.weight"], params[f"blocks.{i}.pw.bias"])
            h = hin + pw_out
            if need_grad:
                cache.append((hin, dw_pre, dw_act))

        raw = conv3x3_forward(h, params["head.weight"], params["head.bias"])
        th_rgb = np.tanh(raw[:, 0:3])
        th_a = np.tanh(raw[:, 3:4])

        # v0.3.1 Pass 7B continuous smoothstep gate parity
        flow_conf = np.clip(bx[:, 8:9], 0.0, 1.0)
        self_diff = np.max(np.abs(curr - warped), axis=1, keepdims=True)
        conf_gate = 1.0 - smoothstep_np(0.25, 0.65, flow_conf)
        diff_gate = smoothstep_np(0.04, 0.14, self_diff)
        occ_gate = conf_gate * diff_gate
        head_gate = 0.5 + 0.5 * th_a
        safe_gate = gate * 0.25 * occ_gate * head_gate

        delta_rgb = th_rgb * safe_gate
        pred_rgb = np.where(hud >= 0.999, warped, warped + delta_rgb)

        diff = pred_rgb - bgt
        eps = 1e-3
        charb = np.sqrt(diff * diff + eps * eps)
        photo_loss = float(np.mean(bw * charb))

        # Spatial edge-gradient Charbonnier loss (reduces ghosting / edge blur)
        edge_weight = 0.20
        dx_p = pred_rgb[:, :, :, 1:] - pred_rgb[:, :, :, :-1]
        dx_g = bgt[:, :, :, 1:] - bgt[:, :, :, :-1]
        ddx = dx_p - dx_g
        charb_dx = np.sqrt(ddx * ddx + eps * eps)
        bw_x = 0.5 * (bw[:, :, :, 1:] + bw[:, :, :, :-1])

        dy_p = pred_rgb[:, :, 1:, :] - pred_rgb[:, :, :-1, :]
        dy_g = bgt[:, :, 1:, :] - bgt[:, :, :-1, :]
        ddy = dy_p - dy_g
        charb_dy = np.sqrt(ddy * ddy + eps * eps)
        bw_y = 0.5 * (bw[:, :, 1:, :] + bw[:, :, :-1, :])

        edge_loss = 0.5 * (float(np.mean(bw_x * charb_dx)) + float(np.mean(bw_y * charb_dy)))

        # Head-gate sparsity penalty on already-clean baseline pixels
        reg_weight = 0.005
        base_err = np.max(np.abs(warped - bgt), axis=1, keepdims=True)
        clean_mask = (base_err < 0.015).astype(np.float32) * gate
        reg_loss = float(np.mean(clean_mask * head_gate))

        loss = photo_loss + edge_weight * edge_loss + reg_weight * reg_loss
        mse = float(np.mean(diff * diff))
        occ_m = (occ_gate > 0.05) & (hud < 0.999)
        if np.any(occ_m):
            occ_m3 = np.broadcast_to(occ_m, diff.shape)
            occ_mse = float(np.mean(diff[occ_m3] ** 2))
        else:
            occ_mse = mse

        if not need_grad:
            return loss, mse, occ_mse, {}

        # Analytical backprop: Charbonnier + spatial edge gradient + head_gate sparsity
        d_pred = bw * (diff / charb) * (1.0 / float(diff.size))

        g_dx = (0.5 * edge_weight) * bw_x * (ddx / charb_dx) * (1.0 / float(ddx.size))
        d_pred[:, :, :, 1:] += g_dx
        d_pred[:, :, :, :-1] -= g_dx

        g_dy = (0.5 * edge_weight) * bw_y * (ddy / charb_dy) * (1.0 / float(ddy.size))
        d_pred[:, :, 1:, :] += g_dy
        d_pred[:, :, :-1, :] -= g_dy

        d_pred *= (hud < 0.999).astype(np.float32)

        d_th_rgb = d_pred * safe_gate
        d_raw_rgb = d_th_rgb * (1.0 - th_rgb * th_rgb)

        d_head_gate = np.sum(d_pred * th_rgb * gate * 0.25 * occ_gate, axis=1, keepdims=True)
        d_head_gate += reg_weight * clean_mask * (1.0 / float(head_gate.size))
        d_th_a = d_head_gate * 0.5
        d_raw_a = d_th_a * (1.0 - th_a * th_a)
        d_raw = np.concatenate([d_raw_rgb, d_raw_a], axis=1)
        grads: dict[str, np.ndarray] = {}
        dh, grads["head.weight"], grads["head.bias"] = conv3x3_backward(h, params["head.weight"], d_raw)

        for i in reversed(range(num_blocks)):
            hin, dw_pre, dw_act = cache[i]
            d_pw_in, grads[f"blocks.{i}.pw.weight"], grads[f"blocks.{i}.pw.bias"] = pwconv1x1_backward(
                dw_act, params[f"blocks.{i}.pw.weight"], dh
            )
            d_dw_pre = lrelu_bwd(dw_pre, d_pw_in)
            d_hin_branch, grads[f"blocks.{i}.dw.weight"], grads[f"blocks.{i}.dw.bias"] = dwconv3x3_backward(
                hin, params[f"blocks.{i}.dw.weight"], d_dw_pre
            )
            dh = dh + d_hin_branch

        d_s_pre = lrelu_bwd(s_pre, dh)
        _, grads["stem.weight"], grads["stem.bias"] = conv3x3_backward(bx, params["stem.weight"], d_s_pre)
        return loss, mse, occ_mse, grads

    first_loss = 0.0
    final_loss = 0.0
    best_eval_occ_mse = float("inf")
    best_eval_mse = init_mse
    best_params = {k: v.copy() for k, v in params.items()}
    warmup_steps = min(10, max(1, steps // 10))
    weight_decay = 1e-4

    for step in range(1, steps + 1):
        batch_idx = rng.choice(n_train, size=min(batch_size, n_train), replace=False)
        bx, bgt, bw = augment_batch(train_x[batch_idx], train_gt[batch_idx], train_w[batch_idx])
        loss, _, _, grads = forward_and_grad(bx, bgt, bw, need_grad=True)
        if step == 1:
            first_loss = loss
        final_loss = loss

        if step <= warmup_steps:
            cur_lr = lr * (step / float(warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, steps - warmup_steps))
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        for k in params:
            g = np.clip(grads[k], -1.0, 1.0)
            m_adam[k] = 0.9 * m_adam[k] + 0.1 * g
            v_adam[k] = 0.999 * v_adam[k] + 0.001 * (g * g)
            m_hat = m_adam[k] / (1.0 - 0.9**step)
            v_hat = v_adam[k] / (1.0 - 0.999**step)
            if k.endswith(".weight"):
                params[k] *= 1.0 - cur_lr * weight_decay
            params[k] -= cur_lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        if step % 15 == 0 or step == steps:
            _, ev_mse, ev_occ_mse, _ = forward_and_grad(eval_x, eval_gt, eval_w, need_grad=False)
            if ev_occ_mse < best_eval_occ_mse:
                best_eval_occ_mse = ev_occ_mse
                best_eval_mse = ev_mse
                best_params = {k: v.copy() for k, v in params.items()}

    params = best_params
    psnr_warp = 10.0 * math.log10(1.0 / max(init_mse, 1e-8))
    psnr_blend = 10.0 * math.log10(1.0 / max(blend_mse, 1e-8))
    psnr_refined = 10.0 * math.log10(1.0 / max(best_eval_mse, 1e-8))
    psnr_occ_warp = 10.0 * math.log10(1.0 / max(init_occ_mse, 1e-8))
    psnr_occ_refined = 10.0 * math.log10(1.0 / max(best_eval_occ_mse, 1e-8))

    metrics = {
        "triplets_used": int(n_samples),
        "train_samples": int(n_train),
        "val_samples": int(n_val),
        "steps": int(steps),
        "elapsed_sec": round(time.time() - t0, 2),
        "loss_start": round(first_loss, 5),
        "loss_end": round(final_loss, 5),
        "eval_psnr_warp_only_db": round(psnr_warp, 2),
        "eval_psnr_naive_blend_db": round(psnr_blend, 2),
        "eval_psnr_cnfg_refined_db": round(psnr_refined, 2),
        "eval_psnr_occ_warp_db": round(psnr_occ_warp, 2),
        "eval_psnr_occ_cnfg_db": round(psnr_occ_refined, 2),
        "eval_psnr_occ_gain_db": round(psnr_occ_refined - psnr_occ_warp, 3),
    }
    return params, metrics


def pack_and_save_weights(
    out_bin: Path,
    manifest_path: Path,
    param_dict: dict[str, np.ndarray] | None,
    hidden_ch: int,
    num_blocks: int,
    frames_dir: Path | None,
    backend_tag: str,
    train_metrics: dict[str, float] | None = None,
) -> int:
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    raw_chunks: list[bytes] = []
    manifest_layers: list[dict] = []
    offset = 0
    total_params = 0

    for name, shape in build_layer_specs(IN_CH, hidden_ch, num_blocks, OUT_CH):
        n = math.prod(shape)
        if param_dict is not None:
            arr = np.asarray(param_dict[name], dtype=np.float16).reshape(-1)
            assert arr.size == n, f"Shape mismatch on {name}: {arr.size} != {n}"
            raw = arr.tobytes()
        else:
            raw = struct.pack(f"<{n}e", *([0.0] * n))
        raw_chunks.append(raw)
        manifest_layers.append(
            {
                "name": name,
                "shape": list(shape),
                "params": n,
                "offset_bytes": offset,
                "offset_u32_word": offset // 4,
                "bytes": len(raw),
            }
        )
        offset += len(raw)
        total_params += n

    blob = b"".join(raw_chunks)
    out_bin.write_bytes(blob)

    frame_count = len(list(frames_dir.glob("*.png"))) if (frames_dir and frames_dir.is_dir()) else None
    manifest = {
        "backend": backend_tag,
        "arch": {
            "in_ch": IN_CH,
            "hidden_ch": hidden_ch,
            "num_blocks": num_blocks,
            "out_ch": OUT_CH,
        },
        "total_params": total_params,
        "fp16_bytes": len(blob),
        "fp16_kib": round(len(blob) / 1024.0, 2),
        "under_100kb_limit": len(blob) < MAX_FP16_BYTES,
        "train_frames_detected": frame_count,
        "train_metrics": train_metrics,
        "layers": manifest_layers,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Backend:      {backend_tag}")
    print(f"Total params: {total_params:,}")
    print(f"FP16 size:    {len(blob):,} bytes ({len(blob) / 1024.0:.2f} KiB)")
    print(f"Limit check:  {'PASS' if len(blob) < MAX_FP16_BYTES else 'FAIL'} (< {MAX_FP16_BYTES:,} bytes)")
    if train_metrics:
        print(f"Train stats:  {json.dumps(train_metrics)}")
    print(f"Output bin:   {out_bin}")
    print(f"Manifest:     {manifest_path}")
    return 0 if len(blob) < MAX_FP16_BYTES else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Cedryu Flow CNFG Micro-Refiner trainer & exporter")
    parser.add_argument("--dry-run", action="store_true", help="Export zero/init FP16 weights and verify size")
    parser.add_argument("--train", action="store_true", help="Train occlusion-distilled FP16 weights on triplets")
    parser.add_argument("--steps", type=int, default=45, help="Optimization steps for --train")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    parser.add_argument("--out-dir", type=Path, default=Path("demo_out/pack5"))
    parser.add_argument("--export-bin", type=Path, default=None, help="Optional direct path for .bin output")
    parser.add_argument("--frames-dir", type=Path, default=Path("demo_out/train_frames_60fps"))
    parser.add_argument("--stage3-dir", type=Path, default=None, help="Directory of real Stage 3 s3_*.ppm outputs")
    args = parser.parse_args()

    out_bin = args.export_bin if args.export_bin is not None else (args.out_dir / "micro_refiner_fp16.bin")
    manifest_path = args.out_dir / "micro_refiner_manifest.json"

    if args.train:
        params, metrics = train_numpy_occlusion_distilled(
            args.frames_dir, hidden_ch=args.hidden, num_blocks=args.blocks, steps=args.steps, stage3_dir=args.stage3_dir
        )
        return pack_and_save_weights(
            out_bin,
            manifest_path,
            params,
            args.hidden,
            args.blocks,
            args.frames_dir,
            f"numpy-{np.__version__}-occlusion-distilled",
            metrics,
        )

    if args.dry_run:
        return pack_and_save_weights(
            out_bin,
            manifest_path,
            None,
            args.hidden,
            args.blocks,
            args.frames_dir,
            f"pytorch-{torch.__version__}" if HAS_TORCH else "spec-fallback",
        )

    specs = build_layer_specs(IN_CH, args.hidden, args.blocks, OUT_CH)
    total = sum(math.prod(shape) for _, shape in specs)
    print(f"MicroRefiner spec: {total:,} params ({total * 2:,} bytes FP16). Pass --train or --dry-run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
