#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
End-to-End Differentiable Warping Co-Trainer for Cedryu Flow NES v3.0 (Co-Constructed Flow + Synthesis).
Jointly trains:
  1) NES-FlowRes (Stage 2c LDS 3x3 Curl/Div/Laplacian + Photometric Jacobian -> [dv_x, dv_y, d_occ]): 12 -> 12 -> 3
  2) NES-SynthRes (Stage 3 Sparse Warped Fusion + 3x3 LDS Edge Synthesis): 8 -> 8 -> 3 + 8 -> 8 -> 3
Zero external runtime dependency in Rust/Vulkan; exports compact vec4 constant matrices (< 1.6 KB).
"""
import os
import time
import numpy as np


def bilin_uv_and_grad(im, u, v):
    """Differentiable bilinear sampler returning (rgb, d_rgb/du_px, d_rgb/dv_px)."""
    h, w = im.shape[:2]
    x = np.clip(u * w - 0.5, 0.0, w - 1.0001)
    y = np.clip(v * h - 0.5, 0.0, h - 1.0001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    c00 = im[y0, x0]
    c10 = im[y0, x0 + 1]
    c01 = im[y0 + 1, x0]
    c11 = im[y0 + 1, x0 + 1]
    val = c00 * (1.0 - fx) * (1.0 - fy) + c10 * fx * (1.0 - fy) + c01 * (1.0 - fx) * fy + c11 * fx * fy
    gx = (c10 - c00) * (1.0 - fy) + (c11 - c01) * fy
    gy = (c01 - c00) * (1.0 - fx) + (c11 - c10) * fx
    return val, gx, gy


def bilin_uv(im, u, v):
    return bilin_uv_and_grad(im, u, v)[0]


def luma(c):
    return c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114


def luma_diff2(d):
    ld = luma(d)
    return np.sum(d * d, axis=-1) * 1.05 + ld * ld * 0.85


def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -14.0, 14.0)))


def silu_and_grad(z):
    s = sigmoid(z)
    return z * s, s * (1.0 + z * (1.0 - s))


class AdamW:
    def __init__(self, params, lr=0.02, wd=1e-4):
        self.params = params
        self.lr = lr
        self.wd = wd
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads, lr_scale=1.0):
        self.t += 1
        lr = self.lr * lr_scale
        b1, b2, eps = 0.9, 0.999, 1e-8
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * (g * g)
            mh = self.m[i] / (1.0 - b1 ** self.t)
            vh = self.v[i] / (1.0 - b2 ** self.t)
            p -= lr * (mh / (np.sqrt(vh) + eps) + self.wd * p)


def gen_hybrid_scene(rng, H=96, W=160, clean_mode=False):
    """Generates diverse procedural scenes with rotating gears/rings, spokes, periodic stripes & occluders."""
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    bvx, bvy = rng.uniform(-5.0, 5.0), rng.uniform(-3.0, 3.0)
    bg_freq = rng.uniform(0.09, 0.22)
    bg_col = rng.uniform(0.16, 0.44, size=3).astype(np.float32)
    grid_p = rng.uniform(14.0, 26.0)

    gcx, gcy = rng.uniform(W * 0.28, W * 0.72), rng.uniform(H * 0.28, H * 0.72)
    gvx, gvy = rng.uniform(-4.5, 4.5), rng.uniform(-2.5, 2.5)
    grot = rng.uniform(-0.08, 0.08) if clean_mode else rng.uniform(-0.18, 0.18)
    g_teeth = int(rng.integers(10, 18))
    g_rad = rng.uniform(18.0, 30.0)
    g_col = rng.uniform(0.45, 0.95, size=3).astype(np.float32)

    fcx, fcy = rng.uniform(W * 0.25, W * 0.75), rng.uniform(H * 0.25, H * 0.75)
    fvx, fvy = rng.uniform(-8.0, 8.0), rng.uniform(-4.0, 4.0)
    fw, fh = rng.uniform(16.0, 30.0), rng.uniform(16.0, 30.0)
    f_col1 = rng.uniform(0.10, 0.92, size=3).astype(np.float32)
    f_col2 = f_col1 if clean_mode else rng.uniform(0.10, 0.92, size=3).astype(np.float32)

    scx, scy = rng.uniform(W * 0.25, W * 0.75), rng.uniform(H * 0.25, H * 0.75)
    svx, svy = rng.uniform(-6.5, 6.5), rng.uniform(-3.0, 3.0)
    sw, sh = rng.uniform(22.0, 42.0), rng.uniform(16.0, 30.0)
    s_ang = rng.uniform(0.0, np.pi)
    s_per = rng.uniform(7.0, 13.0)
    s_col1 = rng.uniform(0.15, 0.90, size=3).astype(np.float32)
    s_col2 = rng.uniform(0.15, 0.90, size=3).astype(np.float32)

    def render(t):
        gx, gy = X - bvx * t, Y - bvy * t
        bg = bg_col + 0.06 * np.sin(gx * bg_freq)[..., None] * np.cos(gy * bg_freq)[..., None]
        grid = (np.abs((gx % grid_p) - grid_p * 0.5) < 0.6) | (np.abs((gy % grid_p) - grid_p * 0.5) < 0.6)
        img = bg + grid[..., None] * 0.18

        dx, dy = X - (gcx + gvx * t), Y - (gcy + gvy * t)
        r = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx) - grot * t
        teeth = g_rad + (0.0 if clean_mode else 4.2 * np.clip(np.cos(ang * g_teeth) * 3.5, -1.0, 1.0))
        spokes = (r < g_rad * 0.68) & (r > g_rad * 0.20) & (r * np.abs(np.sin(ang * 6.0)) < 1.1)
        gm = ((r <= teeth) & (r >= g_rad * 0.65)) | spokes
        gtex = 0.82 + 0.18 * np.sin(r * 0.45 + ang * g_teeth)
        img[gm] = (g_col * gtex[..., None])[gm]

        rx, ry = X - (scx + svx * t), Y - (scy + svy * t)
        rm = (np.abs(rx) <= sw * 0.5) & (np.abs(ry) <= sh * 0.5)
        st = np.sin((rx * np.cos(s_ang) + ry * np.sin(s_ang)) * (2.0 * np.pi / s_per)) > 0
        img[rm & st] = s_col1
        img[rm & ~st] = s_col2

        bx, by = X - (fcx + fvx * t), Y - (fcy + fvy * t)
        bm = (np.abs(bx) <= fw * 0.5) & (np.abs(by) <= fh * 0.5)
        chk = ((np.floor(bx / 2.5) + np.floor(by / 2.5)) % 2) == 0
        img[bm & chk] = f_col1
        img[bm & ~chk] = f_col2
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    return render(0.0), render(1.0), render(0.5)


def solve_analytic_midflow(s0, s1):
    """Simulates Cedryu Stage 2 + 2b + 2c analytic midpoint flow prior to NES-FlowRes refinement."""
    H, W = s0.shape[:2]
    FW, FH = W // 2, H // 2
    Yf, Xf = np.mgrid[0:FH, 0:FW].astype(np.float32)
    uf, vf = (Xf + 0.5) / FW, (Yf + 0.5) / FH
    i0, i1 = bilin_uv(s0, uf, vf), bilin_uv(s1, uf, vf)
    ft0 = np.stack([luma(i0), i0[..., 0] - i0[..., 1], i0[..., 2] - 0.5 * (i0[..., 0] + i0[..., 1])], axis=-1)
    ft1 = np.stack([luma(i1), i1[..., 0] - i1[..., 1], i1[..., 2] - 0.5 * (i1[..., 0] + i1[..., 1])], axis=-1)

    def pcost(sf, rf, vx, vy, sdir=1.0):
        c = np.mean(np.abs(sf - bilin_uv(rf, (Xf + sdir * vx + 0.5) / FW, (Yf + sdir * vy + 0.5) / FH)), axis=-1) * 2.0
        for ox, oy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sy = np.clip(Yf + oy, 0, FH - 1).astype(int)
            sx = np.clip(Xf + ox, 0, FW - 1).astype(int)
            c += np.mean(
                np.abs(sf[sy, sx] - bilin_uv(rf, (Xf + ox + sdir * vx + 0.5) / FW, (Yf + oy + sdir * vy + 0.5) / FH)),
                axis=-1,
            )
        return c / 6.0

    v1 = np.zeros((FH, FW, 2), dtype=np.float32)
    c1 = pcost(ft1, ft0, v1[..., 0], v1[..., 1], +1.0)
    for step in (4.0, 2.0, 1.0):
        for dy in (-step, 0.0, step):
            for dx in (-step, 0.0, step):
                if dx == 0.0 and dy == 0.0:
                    continue
                nvx, nvy = v1[..., 0] + dx, v1[..., 1] + dy
                nc = pcost(ft1, ft0, nvx, nvy, +1.0) + 0.0002 * np.hypot(nvx, nvy)
                m = nc < c1
                c1[m] = nc[m]
                v1[m, 0], v1[m, 1] = nvx[m], nvy[m]

    v0 = v1.copy()
    c0 = pcost(ft0, ft1, v0[..., 0], v0[..., 1], -1.0)
    for cv in [bilin_uv(v1, (Xf - v1[..., 0] + 0.5) / FW, (Yf - v1[..., 1] + 0.5) / FH), np.zeros_like(v1)] + [
        v1[np.clip(Yf + oy, 0, FH - 1).astype(int), np.clip(Xf + ox, 0, FW - 1).astype(int)]
        for ox, oy in ((4, 0), (-4, 0), (0, 4), (0, -4), (3, 3), (-3, 3), (3, -3), (-3, -3))
    ]:
        nc = pcost(ft0, ft1, cv[..., 0], cv[..., 1], -1.0)
        m = nc + 0.0004 < c0
        c0[m], v0[m] = nc[m], cv[m]

    def em(cv):
        up, vp_ = uf + 0.5 * cv[..., 0] / FW, vf + 0.5 * cv[..., 1] / FH
        uc, vc_ = uf - 0.5 * cv[..., 0] / FW, vf - 0.5 * cv[..., 1] / FH
        e2 = luma_diff2(bilin_uv(s0, up, vp_) - bilin_uv(s1, uc, vc_))
        ec = np.hypot(bilin_uv(v1, uc, vc_)[..., 0] - cv[..., 0], bilin_uv(v1, uc, vc_)[..., 1] - cv[..., 1])
        ep = np.hypot(bilin_uv(v0, up, vp_)[..., 0] - cv[..., 0], bilin_uv(v0, up, vp_)[..., 1] - cv[..., 1])
        return e2 + 0.0028 * np.minimum(ec, ep) + 0.0013 * np.maximum(ec, ep), e2, ec, ep

    vm = v1.copy()
    bsc, be2, bec, bep = em(vm)
    for cv in [
        v0,
        bilin_uv(v1, uf - 0.5 * v1[..., 0] / FW, vf - 0.5 * v1[..., 1] / FH),
        bilin_uv(v0, uf + 0.5 * v0[..., 0] / FW, vf + 0.5 * v0[..., 1] / FH),
    ] + [
        v1[np.clip(Yf + oy, 0, FH - 1).astype(int), np.clip(Xf + ox, 0, FW - 1).astype(int)]
        for ox, oy in ((2, 0), (-2, 0), (0, 2), (0, -2), (5, 0), (-5, 0), (0, 5), (0, -5))
    ]:
        sc, e2, ec, ep = em(cv)
        m = sc + 0.0001 < bsc
        bsc[m], be2[m], vm[m], bec[m], bep[m] = sc[m], e2[m], cv[m], ec[m], ep[m]

    asym = np.exp(-bec * 0.95) - np.exp(-bep * 0.95)
    occ = np.sign(asym) * np.clip((be2 - 0.0016) / 0.0074, 0.0, 1.0) * np.clip(np.abs(asym) / 0.16, 0.0, 1.0)
    conf = np.clip(np.maximum(np.exp(-bec * 0.55), np.exp(-bep * 0.55)), 0.15, 1.0)
    return s0, s1, vm, bec, bep, be2, conf, occ


def build_flownet_features(s0, s1, vm, bec, bep, be2, occ):
    """Exact 12-D kinematics + photometric Jacobian features matching Stage 2c LDS!"""
    FH, FW = vm.shape[:2]
    Yf, Xf = np.mgrid[0:FH, 0:FW].astype(np.float32)
    uf, vf = (Xf + 0.5) / FW, (Yf + 0.5) / FH

    vp = np.pad(vm, ((1, 1), (1, 1), (0, 0)), mode="edge")
    vn, vs, vw, ve = vp[:-2, 1:-1], vp[2:, 1:-1], vp[1:-1, :-2], vp[1:-1, 2:]
    v_avg4 = 0.25 * (vn + vs + vw + ve)
    lap_v = np.clip((v_avg4 - vm) * 0.25, -1.5, 1.5)  # Laplacian flow residual toward smooth surround
    curl = np.clip(((ve[..., 1] - vw[..., 1]) - (vs[..., 0] - vn[..., 0])) * 0.15, -1.5, 1.5)
    divg = np.clip(((ve[..., 0] - vw[..., 0]) + (vs[..., 1] - vn[..., 1])) * 0.15, -1.5, 1.5)
    shear = np.clip(
        np.maximum(np.linalg.norm(ve - vw, axis=-1), np.linalg.norm(vs - vn, axis=-1)) * 0.15, 0.0, 1.5
    )

    up, vp_ = np.clip(uf + 0.5 * vm[..., 0] / FW, 0.0, 1.0), np.clip(vf + 0.5 * vm[..., 1] / FH, 0.0, 1.0)
    uc, vc_ = np.clip(uf - 0.5 * vm[..., 0] / FW, 0.0, 1.0), np.clip(vf - 0.5 * vm[..., 1] / FH, 0.0, 1.0)
    cp, gpx, gpy = bilin_uv_and_grad(s0, up, vp_)
    cc, gcx, gcy = bilin_uv_and_grad(s1, uc, vc_)
    it_c = cp - cc
    # Convert src-pixel gradient to flow-pixel Jacobian (1 flow px = 2 src px -> * 2.0 * 0.5 = 1.0)
    gx_c = 0.5 * (gpx + gcx)
    gy_c = 0.5 * (gpy + gcy)
    j2 = np.sum(gx_c * gx_c + gy_c * gy_c, axis=-1) + 0.004
    lk_dx = np.clip(-np.sum(gx_c * it_c, axis=-1) / j2, -1.5, 1.5)
    lk_dy = np.clip(-np.sum(gy_c * it_c, axis=-1) / j2, -1.5, 1.5)

    f_gate = np.clip(
        np.maximum(smoothstep(0.0006, 0.012, be2), smoothstep(0.10, 0.45, shear)),
        0.0,
        1.0,
    )
    feat12 = np.stack(
        [
            lap_v[..., 0],
            lap_v[..., 1],
            lk_dx,
            lk_dy,
            curl,
            divg,
            shear,
            np.clip(np.sqrt(be2 + 1e-6), 0.0, 1.5),
            np.clip(bec * 0.25, 0.0, 1.5),
            np.clip(bep * 0.25, 0.0, 1.5),
            occ,
            np.clip(np.hypot(vm[..., 0], vm[..., 1]) * 0.06, 0.0, 1.5),
        ],
        axis=-1,
    )
    # Downsample GT to flow grid for differentiable warping flow supervision
    return feat12, f_gate


def fmt_vec4_arr(name, mat_rows):
    items = [f"vec4({r[0]:.6f}, {r[1]:.6f}, {r[2]:.6f}, {r[3]:.6f})" for r in mat_rows]
    return f"const vec4 {name}[{len(items)}] = vec4[{len(items)}]({', '.join(items)});\n"


def fmt_vec4(name, v):
    return f"const vec4 {name} = vec4({v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f}, {v[3]:.6f});\n"


def fmt_vec3(name, v):
    return f"const vec3 {name} = vec3({v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f});\n"


def main():
    t0 = time.time()
    rng = np.random.default_rng(202603)
    print("[NES v3.0 Co-Construct] Generating 20 hybrid train scenes + 8 unseen validation scenes...")
    tr_raw = [gen_hybrid_scene(rng, clean_mode=(i % 4 == 0)) for i in range(20)]
    va_raw = [gen_hybrid_scene(rng, clean_mode=(i % 3 == 0)) for i in range(8)]

    tr_mid = [(*solve_analytic_midflow(s0, s1), gt) for s0, s1, gt in tr_raw]
    va_mid = [(*solve_analytic_midflow(s0, s1), gt) for s0, s1, gt in va_raw]

    # ==========================================================================
    # PART 1: Train Frontend `NES-FlowRes` (12 -> 12 -> 3) via Differentiable Warping!
    # Predicts [dv_x, dv_y, d_occ] directly minimizing warped RGB Charbonnier + MSE against GT(t=0.5)!
    # ==========================================================================
    Wf1 = rng.normal(0.0, 0.16, size=(12, 12)).astype(np.float32)
    bf1 = np.zeros(12, dtype=np.float32)
    Wf2 = rng.normal(0.0, 0.02, size=(12, 3)).astype(np.float32)
    bf2 = np.zeros(3, dtype=np.float32)
    # Warm-start residual connection along Laplacian smoothness + LK step
    Wf1[0, 0] = 0.6
    Wf1[1, 1] = 0.6
    Wf1[2, 2] = 0.6
    Wf1[3, 3] = 0.6
    opt_f = AdamW([Wf1, bf1, Wf2, bf2], lr=0.015, wd=1e-4)

    pre_tr = []
    for s0, s1, vm, bec, bep, be2, conf, occ, gt in tr_mid:
        FH, FW = vm.shape[:2]
        Yf, Xf = np.mgrid[0:FH, 0:FW].astype(np.float32)
        uf, vf = (Xf + 0.5) / FW, (Yf + 0.5) / FH
        gt_f = bilin_uv(gt, uf, vf)
        f12, fg = build_flownet_features(s0, s1, vm, bec, bep, be2, occ)
        pre_tr.append((s0, s1, vm, occ, f12, fg, gt_f))

    pre_va = []
    for s0, s1, vm, bec, bep, be2, conf, occ, gt in va_mid:
        FH, FW = vm.shape[:2]
        Yf, Xf = np.mgrid[0:FH, 0:FW].astype(np.float32)
        uf, vf = (Xf + 0.5) / FW, (Yf + 0.5) / FH
        gt_f = bilin_uv(gt, uf, vf)
        f12, fg = build_flownet_features(s0, s1, vm, bec, bep, be2, occ)
        pre_va.append((s0, s1, vm, occ, f12, fg, gt_f))

    def eval_flow_warped_mse(pset, use_net=True):
        mses = []
        for s0, s1, vm, occ, f12, fg, gt_f in pset:
            FH, FW = vm.shape[:2]
            Yf, Xf = np.mgrid[0:FH, 0:FW].astype(np.float32)
            uf, vf = (Xf + 0.5) / FW, (Yf + 0.5) / FH
            if use_net:
                h, _ = silu_and_grad(f12.reshape(-1, 12) @ Wf1 + bf1)
                ro = np.tanh(h @ Wf2 + bf2).reshape(FH, FW, 3)
                v_use = vm + ro[..., :2] * 1.85 * fg[..., None]
                o_use = np.clip(occ + ro[..., 2] * 0.65 * fg, -1.0, 1.0)
            else:
                v_use, o_use = vm, occ
            cp = bilin_uv(s0, uf + 0.5 * v_use[..., 0] / FW, vf + 0.5 * v_use[..., 1] / FH)
            cc = bilin_uv(s1, uf - 0.5 * v_use[..., 0] / FW, vf - 0.5 * v_use[..., 1] / FH)
            dg = smoothstep(0.0018, 0.0085, luma_diff2(cp - cc))
            bw = 0.5 * (1.0 - np.abs(o_use) * dg) + np.where(o_use < 0.0, 0.0, 1.0) * np.abs(o_use) * dg
            pred = cp * (1.0 - bw[..., None]) + cc * bw[..., None]
            mses.append(np.mean((pred - gt_f) ** 2))
        return -10.0 * np.log10(np.mean(mses))

    p_f_base = eval_flow_warped_mse(pre_va, use_net=False)
    print(f"[NES v3.0] Stage 2c Analytic MidFlow Val PSNR      : {p_f_base:.3f} dB")

    for ep in range(75):
        lr_s = 0.5 * (1.0 + np.cos(np.pi * ep / 75.0))
        order = rng.permutation(len(pre_tr))
        for si in order:
            s0, s1, vm, occ, f12, fg, gt_f = pre_tr[si]
            FH, FW = vm.shape[:2]
            H0, W0 = s0.shape[:2]
            Yf, Xf = np.mgrid[0:FH, 0:FW].astype(np.float32)
            uf, vf = (Xf + 0.5) / FW, (Yf + 0.5) / FH

            X_flat = f12.reshape(-1, 12)
            z1 = X_flat @ Wf1 + bf1
            h1, dsilu = silu_and_grad(z1)
            y_raw = h1 @ Wf2 + bf2
            th = np.tanh(y_raw).reshape(FH, FW, 3)

            scale_v = 1.85 * fg[..., None]
            scale_o = 0.65 * fg
            v_ref = vm + th[..., :2] * scale_v
            o_raw = occ + th[..., 2] * scale_o
            o_ref = np.clip(o_raw, -1.0, 1.0)

            cp, gpx, gpy = bilin_uv_and_grad(s0, uf + 0.5 * v_ref[..., 0] / FW, vf + 0.5 * v_ref[..., 1] / FH)
            cc, gcx, gcy = bilin_uv_and_grad(s1, uf - 0.5 * v_ref[..., 0] / FW, vf - 0.5 * v_ref[..., 1] / FH)

            # Smooth differentiable occlusion blend weight `bw = 0.5 + 0.5 * o_ref * dg`
            dg = smoothstep(0.0018, 0.0085, luma_diff2(cp - cc))
            bw = np.clip(0.5 + 0.5 * o_ref * dg, 0.0, 1.0)
            pred = cp * (1.0 - bw[..., None]) + cc * bw[..., None]

            diff = pred - gt_f
            inv_n = 1.0 / (FH * FW * 3.0)
            g_pred = (2.0 * diff + 0.25 * diff / np.sqrt(diff * diff + 1e-4)) * inv_n

            # Exact backprop through differentiable warping `grid_sample`!
            # u_prev = uf + 0.5 * vx / FW -> x_src = u_prev * W0 - 0.5 -> dx_src / dvx = 0.5 * (W0 / FW) = 1.0!
            sx_r = 0.5 * (W0 / float(FW))
            sy_r = 0.5 * (H0 / float(FH))
            g_cp = g_pred * (1.0 - bw[..., None])
            g_cc = g_pred * bw[..., None]
            g_vx = np.sum(g_cp * gpx - g_cc * gcx, axis=-1) * sx_r
            g_vy = np.sum(g_cp * gpy - g_cc * gcy, axis=-1) * sy_r
            g_bw = np.sum(g_pred * (cc - cp), axis=-1)
            g_oref = g_bw * 0.5 * dg * ((o_raw > -1.0) & (o_raw < 1.0)).astype(np.float32)

            # Gentle TV smoothness regularizer on refined flow
            vp = np.pad(v_ref, ((1, 1), (1, 1), (0, 0)), mode="edge")
            v_lap = v_ref - 0.25 * (vp[:-2, 1:-1] + vp[2:, 1:-1] + vp[1:-1, :-2] + vp[1:-1, 2:])
            g_vx += 0.0012 * v_lap[..., 0] * inv_n
            g_vy += 0.0012 * v_lap[..., 1] * inv_n

            g_th0 = g_vx * (1.85 * fg) * (1.0 - th[..., 0] ** 2)
            g_th1 = g_vy * (1.85 * fg) * (1.0 - th[..., 1] ** 2)
            g_th2 = g_oref * scale_o * (1.0 - th[..., 2] ** 2)
            g_y = np.stack([g_th0, g_th1, g_th2], axis=-1).reshape(-1, 3)

            g_Wf2 = h1.T @ g_y
            g_bf2 = np.sum(g_y, axis=0)
            g_z1 = (g_y @ Wf2.T) * dsilu
            g_Wf1 = X_flat.T @ g_z1
            g_bf1 = np.sum(g_z1, axis=0)
            opt_f.step([g_Wf1, g_bf1, g_Wf2, g_bf2], lr_scale=max(lr_s, 0.05))

    p_f_trained = eval_flow_warped_mse(pre_va, use_net=True)
    print(f"[NES v3.0] Co-Constructed NES-FlowRes Val PSNR     : {p_f_trained:.3f} dB (Flow Gain: {p_f_trained - p_f_base:+.3f} dB)")

    # ==========================================================================
    # PART 2: Co-Train Backend `NES-SynthRes` (Stage 3 Gate + 3x3 LDS Spatial) ON TOP OF `NES-FlowRes` Output!
    # Enforces `static_allow` (zero unwarped ghosting on moving gears/objects!)
    # ==========================================================================
    def extract_s3_from_flowres(mid_list):
        out_samples = []
        for (s0, s1, vm, bec, bep, be2, conf, occ, gt) in mid_list:
            H0, W0 = s0.shape[:2]
            FH, FW = vm.shape[:2]
            f12, fg = build_flownet_features(s0, s1, vm, bec, bep, be2, occ)
            h, _ = silu_and_grad(f12.reshape(-1, 12) @ Wf1 + bf1)
            ro = np.tanh(h @ Wf2 + bf2).reshape(FH, FW, 3)
            vm_r = vm + ro[..., :2] * 1.85 * fg[..., None]
            oc_r = np.clip(occ + ro[..., 2] * 0.65 * fg, -1.0, 1.0)
            mid_tex = np.concatenate([vm_r, conf[..., None], oc_r[..., None]], axis=-1)

            Ys, Xs = np.mgrid[0:H0, 0:W0].astype(np.float32)
            us, vs = (Xs + 0.5) / W0, (Ys + 0.5) / H0
            fx_g, fy_g = us * FW - 0.5, vs * FH - 0.5
            x0 = np.clip(np.floor(fx_g).astype(int), 0, FW - 1)
            x1 = np.clip(x0 + 1, 0, FW - 1)
            y0 = np.clip(np.floor(fy_g).astype(int), 0, FH - 1)
            y1 = np.clip(y0 + 1, 0, FH - 1)
            ffx, ffy = np.clip(fx_g - np.floor(fx_g), 0.0, 1.0), np.clip(fy_g - np.floor(fy_g), 0.0, 1.0)
            c00, c10, c01, c11 = mid_tex[y0, x0], mid_tex[y0, x1], mid_tex[y1, x0], mid_tex[y1, x1]
            fd = (
                c00 * ((1.0 - ffx) * (1.0 - ffy))[..., None]
                + c10 * (ffx * (1.0 - ffy))[..., None]
                + c01 * ((1.0 - ffx) * ffy)[..., None]
                + c11 * (ffx * ffy)[..., None]
            )
            spread = np.maximum(
                np.maximum(np.maximum(c00[..., 0], c10[..., 0]), np.maximum(c01[..., 0], c11[..., 0]))
                - np.minimum(np.minimum(c00[..., 0], c10[..., 0]), np.minimum(c01[..., 0], c11[..., 0])),
                np.maximum(np.maximum(c00[..., 1], c10[..., 1]), np.maximum(c01[..., 1], c11[..., 1]))
                - np.minimum(np.minimum(c00[..., 1], c10[..., 1]), np.minimum(c01[..., 1], c11[..., 1])),
            )
            du, dv = fd[..., 0] / FW, fd[..., 1] / FH
            cp = bilin_uv(s0, us + 0.5 * du, vs + 0.5 * dv)
            cc = bilin_uv(s1, us - 0.5 * du, vs - 0.5 * dv)
            fmag = np.hypot(fd[..., 0], fd[..., 1])
            st_allow = 1.0 - smoothstep(0.6, 1.8, fmag)
            out_samples.append((cp, cc, s0, s1, fd[..., 2], np.clip(fd[..., 3], -1.0, 1.0), np.clip(spread * 0.25, 0.0, 1.0), st_allow, gt))
        return out_samples

    s3_tr = extract_s3_from_flowres(tr_mid)
    s3_va = extract_s3_from_flowres(va_mid)

    def compute_s3_gate(dw, occ_s, cf, sp):
        oa = np.abs(occ_s)
        hr = smoothstep(0.11, 0.27, dw)
        un = 1.0 - oa * smoothstep(0.45, 0.80, cf)
        lcs = np.maximum(1.0 - smoothstep(0.28, 0.62, cf), smoothstep(0.26, 0.75, sp) * (1.0 - oa))
        return np.clip(hr * un * lcs, 0.0, 1.0)

    def s3_anchor(cp, cc, p0, c0, cf, oc, st_al):
        cd2 = luma_diff2(cp - cc)
        dg = smoothstep(0.0018, 0.0085, cd2)
        os_ = np.abs(oc) * dg
        amb = smoothstep(0.032, 0.10, cd2) * (1.0 - smoothstep(0.15, 0.38, cf)) * (1.0 - np.abs(oc))
        os_ *= (1.0 - 0.45 * amb)
        bw = 0.5 * (1.0 - os_) + np.where(oc < 0.0, 0.0, 1.0) * os_
        base = cp * (1.0 - bw[..., None]) + cc * bw[..., None]
        w_amb = 0.34 * amb * st_al
        return base, base * (1.0 - w_amb[..., None]) + 0.5 * (p0 + c0) * w_amb[..., None]

    W1 = rng.normal(0.0, 0.20, size=(8, 8)).astype(np.float32)
    b1 = np.zeros(8, dtype=np.float32)
    W2 = rng.normal(0.0, 0.04, size=(8, 3)).astype(np.float32)
    b2 = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    opt_g = AdamW([W1, b1, W2, b2], lr=0.02, wd=1e-4)

    Xs, CPs, CCs, P0s, C0s, BRs, Gs, STs, GTs = [], [], [], [], [], [], [], [], []
    for cp, cc, p0, c0, cf, oc, sp, st_al, gt in s3_tr:
        br, ba = s3_anchor(cp, cc, p0, c0, cf, oc, st_al)
        dw = np.clip(np.sqrt(luma_diff2(cp - cc) + 1e-6), 0.0, 1.5)
        dl = np.clip(np.sqrt(luma_diff2(p0 - c0) + 1e-6), 0.0, 1.5)
        dpl = np.clip(np.sqrt(luma_diff2(cp - p0) + 1e-6), 0.0, 1.5)
        dcl = np.clip(np.sqrt(luma_diff2(cc - c0) + 1e-6), 0.0, 1.5)
        gate = compute_s3_gate(dw, oc, cf, sp)
        m = gate.ravel() > 0.015
        feat = np.stack([dw, dl, dpl, dcl, oc, np.abs(oc), cf, sp], axis=-1).reshape(-1, 8)[m]
        Xs.append(feat)
        CPs.append(cp.reshape(-1, 3)[m])
        CCs.append(cc.reshape(-1, 3)[m])
        P0s.append(p0.reshape(-1, 3)[m])
        C0s.append(c0.reshape(-1, 3)[m])
        BRs.append(br.reshape(-1, 3)[m])
        Gs.append(gate.reshape(-1, 1)[m])
        STs.append(st_al.reshape(-1, 1)[m])
        GTs.append(gt.reshape(-1, 3)[m])

    Xg, CPg, CCg, P0g, C0g, BRg, Gg, STg, GTg = (np.concatenate(a, 0) for a in (Xs, CPs, CCs, P0s, C0s, BRs, Gs, STs, GTs))
    bs = 8192
    for ep in range(60):
        perm = rng.permutation(Xg.shape[0])
        lr_s = 0.5 * (1.0 + np.cos(np.pi * ep / 60.0))
        for i in range(0, Xg.shape[0], bs):
            idx = perm[i : i + bs]
            xb, cpb, ccb, p0b, c0b, brb, gb, stb, gtb = Xg[idx], CPg[idx], CCg[idx], P0g[idx], C0g[idx], BRg[idx], Gg[idx], STg[idx], GTg[idx]
            h1, dsilu = silu_and_grad(xb @ W1 + b1)
            pr = sigmoid(h1 @ W2 + b2)
            w_lin = pr[:, 1:2] * 0.55 * stb
            w_alt = (pr[:, 2:3] - 0.5) * 0.45
            wx = np.clip(0.5 + w_alt, 0.0, 1.0)
            wmix = cpb * (1.0 - wx) + ccb * wx
            chyp = wmix * (1.0 - w_lin) + 0.5 * (p0b + c0b) * w_lin
            out = brb * (1.0 - gb) + chyp * gb
            diff = out - gtb
            inv_n = 1.0 / (xb.shape[0] * 3.0)
            g_hyp = (2.0 * diff + 0.25 * diff / np.sqrt(diff * diff + 1e-4)) * inv_n * gb
            g_wlin = np.sum(g_hyp * (0.5 * (p0b + c0b) - wmix), axis=-1, keepdims=True)
            g_walt = np.sum(g_hyp * (1.0 - w_lin) * (ccb - cpb), axis=-1, keepdims=True) * ((wx > 0.0) & (wx < 1.0)).astype(np.float32)
            g_log = np.concatenate([
                np.zeros_like(g_wlin),
                g_wlin * 0.55 * stb * pr[:, 1:2] * (1.0 - pr[:, 1:2]),
                g_walt * 0.45 * pr[:, 2:3] * (1.0 - pr[:, 2:3]),
            ], axis=-1)
            opt_g.step([xb.T @ ((g_log @ W2.T) * dsilu), np.sum((g_log @ W2.T) * dsilu, 0), h1.T @ g_log, np.sum(g_log, 0)], lr_scale=max(lr_s, 0.05))

    # Stage 3 Spatial 3x3 LDS repair (8 -> 8 -> 3)
    def build_sp_set(samples):
        Xs_, C0_, CC_, CT_, AV_, MN_, MX_, G_, GT_ = [], [], [], [], [], [], [], [], []
        for cp, cc, p0, c0, cf, oc, sp, st_al, gt in samples:
            Hh, Ww = cp.shape[:2]
            br, ba = s3_anchor(cp, cc, p0, c0, cf, oc, st_al)
            dw = np.clip(np.sqrt(luma_diff2(cp - cc) + 1e-6), 0.0, 1.5)
            dl = np.clip(np.sqrt(luma_diff2(p0 - c0) + 1e-6), 0.0, 1.5)
            dpl = np.clip(np.sqrt(luma_diff2(cp - p0) + 1e-6), 0.0, 1.5)
            dcl = np.clip(np.sqrt(luma_diff2(cc - c0) + 1e-6), 0.0, 1.5)
            gate = compute_s3_gate(dw, oc, cf, sp)
            ge = np.where(gate > 0.015, gate, 0.0)
            feat = np.stack([dw, dl, dpl, dcl, oc, np.abs(oc), cf, sp], axis=-1).reshape(-1, 8)
            h1, _ = silu_and_grad(feat @ W1 + b1)
            pr = sigmoid(h1 @ W2 + b2).reshape(Hh, Ww, 3)
            w_lin = pr[..., 1:2] * 0.55 * st_al[..., None]
            wx = np.clip(0.5 + (pr[..., 2:3] - 0.5) * 0.45, 0.0, 1.0)
            chyp = (cp * (1.0 - wx) + cc * wx) * (1.0 - w_lin) + 0.5 * (p0 + c0) * w_lin
            cs1 = np.where((gate > 0.015)[..., None], br * (1.0 - ge[..., None]) + chyp * ge[..., None], ba)

            dwc, cfc = np.clip(dw, 0.0, 1.0), np.clip(cf, 0.0, 1.0)
            cpad = np.pad(cs1, ((1, 1), (1, 1), (0, 0)), mode="edge")
            dpad = np.pad(dwc, ((1, 1), (1, 1)), mode="edge")
            fpad = np.pad(cfc, ((1, 1), (1, 1)), mode="edge")
            n, s, w, e = cpad[:-2, 1:-1], cpad[2:, 1:-1], cpad[1:-1, :-2], cpad[1:-1, 2:]
            nw, ne, sw, se = cpad[:-2, :-2], cpad[:-2, 2:], cpad[2:, :-2], cpad[2:, 2:]
            nbs = [n, s, w, e, nw, ne, sw, se]
            nbd = [dpad[:-2, 1:-1], dpad[2:, 1:-1], dpad[1:-1, :-2], dpad[1:-1, 2:], dpad[:-2, :-2], dpad[:-2, 2:], dpad[2:, :-2], dpad[2:, 2:]]
            nbf = [fpad[:-2, 1:-1], fpad[2:, 1:-1], fpad[1:-1, :-2], fpad[1:-1, 2:], fpad[:-2, :-2], fpad[:-2, 2:], fpad[2:, :-2], fpad[2:, 2:]]
            acc_c, acc_w, dwm = np.zeros_like(cs1), np.full((Hh, Ww), 1e-5, np.float32), np.zeros((Hh, Ww), np.float32)
            for nbc, nd, nf in zip(nbs, nbd, nbf):
                wt = np.exp2(-nd * 8.0 + nf * 1.5)
                acc_c += nbc * wt[..., None]
                acc_w += wt
                dwm += nd
            c_cl = acc_c / acc_w[..., None]
            dwm *= 0.125

            gh, gv = np.abs(luma(w) - luma(e)), np.abs(luma(n) - luma(s))
            gd1, gd2 = np.abs(luma(nw) - luma(se)), np.abs(luma(ne) - luma(sw))
            gmin, gmax = np.minimum(np.minimum(gh, gv), np.minimum(gd1, gd2)), np.maximum(np.maximum(gh, gv), np.maximum(gd1, gd2))
            wth, wtv, wtd1, wtd2 = np.exp2(-(gh - gmin) * 18.0), np.exp2(-(gv - gmin) * 18.0), np.exp2(-(gd1 - gmin) * 18.0), np.exp2(-(gd2 - gmin) * 18.0)
            c_tg = (0.5 * (w + e) * wth[..., None] + 0.5 * (n + s) * wtv[..., None] + 0.5 * (nw + se) * wtd1[..., None] + 0.5 * (ne + sw) * wtd2[..., None]) / (wth + wtv + wtd1 + wtd2 + 1e-5)[..., None]

            mn5 = np.minimum(cs1, np.minimum(np.minimum(n, s), np.minimum(w, e)))
            mx5 = np.maximum(cs1, np.maximum(np.maximum(n, s), np.maximum(w, e)))
            ls = luma(cs1)
            sf = np.stack([dwc, dwm, np.clip(dwc - dwm, -1.0, 1.0), cfc, np.abs(ls - luma(c_cl)), np.abs(ls - luma(c_tg)), (gmax - gmin) / (gmax + 0.015), luma(mx5 - mn5)], axis=-1)
            Xs_.append(sf.reshape(-1, 8))
            C0_.append(cs1.reshape(-1, 3))
            CC_.append(c_cl.reshape(-1, 3))
            CT_.append(c_tg.reshape(-1, 3))
            AV_.append((0.25 * (n + s + w + e)).reshape(-1, 3))
            MN_.append(mn5.reshape(-1, 3))
            MX_.append(mx5.reshape(-1, 3))
            G_.append(ge.reshape(-1, 1))
            GT_.append(gt.reshape(-1, 3))
        return tuple(np.concatenate(a, 0) for a in (Xs_, C0_, CC_, CT_, AV_, MN_, MX_, G_, GT_))

    sp_tr_all = build_sp_set(s3_tr)
    am = sp_tr_all[7][:, 0] > 0.015
    sp_tr = tuple(a[am] for a in sp_tr_all)

    Ws1 = rng.normal(0.0, 0.20, size=(8, 8)).astype(np.float32)
    bs1 = np.zeros(8, dtype=np.float32)
    Ws2 = rng.normal(0.0, 0.04, size=(8, 3)).astype(np.float32)
    bs2 = np.array([-1.0, -1.0, 0.0], dtype=np.float32)
    opt_s = AdamW([Ws1, bs1, Ws2, bs2], lr=0.02, wd=1e-4)

    for ep in range(60):
        perm = rng.permutation(sp_tr[0].shape[0])
        lr_s = 0.5 * (1.0 + np.cos(np.pi * ep / 60.0))
        for i in range(0, sp_tr[0].shape[0], bs):
            idx = perm[i : i + bs]
            xb, c0b, ccb, ctb, avb, mnb, mxb, gb, gtb = (arr[idx] for arr in sp_tr)
            h1, dsilu = silu_and_grad(xb @ Ws1 + bs1)
            y = h1 @ Ws2 + bs2
            s0_, s1_, t2_ = sigmoid(y[:, 0:1]), sigmoid(y[:, 1:2]), np.tanh(y[:, 2:3])
            ac, at, ds = s0_ * 0.80 * gb, s1_ * 0.48 * gb, t2_ * 0.18 * gb
            c1 = (1.0 - ac) * c0b + ac * ccb
            c2 = (1.0 - at) * c1 + at * ctb
            lap = c2 - avb
            raw = c2 + ds * lap
            lo, hi = np.minimum(mnb, c2), np.maximum(mxb, c2)
            out = np.clip(raw, lo, hi)
            diff = out - gtb
            inv_n = 1.0 / (xb.shape[0] * 3.0)
            g_raw = (2.0 * diff + 0.25 * diff / np.sqrt(diff * diff + 1e-4)) * inv_n * ((raw >= lo) & (raw <= hi)).astype(np.float32)
            g_ds = np.sum(g_raw * lap, axis=-1, keepdims=True)
            g_c2 = g_raw * (1.0 + ds)
            g_at = np.sum(g_c2 * (ctb - c1), axis=-1, keepdims=True)
            g_ac = np.sum(g_c2 * (1.0 - at) * (ccb - c0b), axis=-1, keepdims=True)
            gy = np.concatenate([g_ac * 0.80 * gb * s0_ * (1.0 - s0_), g_at * 0.48 * gb * s1_ * (1.0 - s1_), g_ds * 0.18 * gb * (1.0 - t2_ * t2_)], axis=-1)
            opt_s.step([xb.T @ ((gy @ Ws2.T) * dsilu), np.sum((gy @ Ws2.T) * dsilu, 0), h1.T @ gy, np.sum(gy, 0)], lr_scale=max(lr_s, 0.05))

    sp_va = build_sp_set(s3_va)
    h1v, _ = silu_and_grad(sp_va[0] @ Ws1 + bs1)
    yv = h1v @ Ws2 + bs2
    acv, atv, dsv = sigmoid(yv[:, 0:1]) * 0.80 * sp_va[7], sigmoid(yv[:, 1:2]) * 0.48 * sp_va[7], np.tanh(yv[:, 2:3]) * 0.18 * sp_va[7]
    c1v = (1.0 - acv) * sp_va[1] + acv * sp_va[2]
    c2v = (1.0 - atv) * c1v + atv * sp_va[3]
    outv = np.where(sp_va[7] > 0.015, np.clip(c2v + dsv * (c2v - sp_va[4]), np.minimum(sp_va[5], c2v), np.maximum(sp_va[6], c2v)), sp_va[1])
    full_va_psnr = -10.0 * np.log10(np.mean((outv - sp_va[8]) ** 2))
    print(f"[NES v3.0] Full Co-Constructed Stage 2c+3 Val PSNR : {full_va_psnr:.3f} dB")

    # Export unified vec4 header (`NES_F_*` for Stage 2c FlowRes + `NES_G_*` / `NES_S_*` for Stage 3 SynthRes = 377 params, 1.51 KB!)
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "shaders/common/nes_weights.glsl")
    Wf1T, Wf2T = Wf1.T, Wf2.T
    W1T, W2T, Ws1T, Ws2T = W1.T, W2.T, Ws1.T, Ws2.T
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("// SPDX-License-Identifier: Apache-2.0\n")
        f.write("// Auto-generated by tools/train_nes.py — Co-Constructed NES v3.0 (FlowRes + SynthRes, 377 params, 1.51 KB)\n")
        f.write("#ifndef CEDRYU_NES_WEIGHTS_GLSL\n#define CEDRYU_NES_WEIGHTS_GLSL\n\n")
        f.write("// Frontend NES-FlowRes (Stage 2c: 12 -> 12 -> 3)\n")
        f.write(fmt_vec4_arr("NES_F_W1A", Wf1T[:, 0:4]))
        f.write(fmt_vec4_arr("NES_F_W1B", Wf1T[:, 4:8]))
        f.write(fmt_vec4_arr("NES_F_W1C", Wf1T[:, 8:12]))
        f.write(fmt_vec4("NES_F_B1A", bf1[0:4]))
        f.write(fmt_vec4("NES_F_B1B", bf1[4:8]))
        f.write(fmt_vec4("NES_F_B1C", bf1[8:12]))
        f.write(fmt_vec4_arr("NES_F_W2A", Wf2T[:, 0:4]))
        f.write(fmt_vec4_arr("NES_F_W2B", Wf2T[:, 4:8]))
        f.write(fmt_vec4_arr("NES_F_W2C", Wf2T[:, 8:12]))
        f.write(fmt_vec3("NES_F_B2", bf2))
        f.write("\n// Backend NES-SynthRes (Stage 3: Gate 8->8->3 + Spatial 8->8->3)\n")
        f.write(fmt_vec4_arr("NES_G_W1A", W1T[:, :4]))
        f.write(fmt_vec4_arr("NES_G_W1B", W1T[:, 4:]))
        f.write(fmt_vec4("NES_G_B1A", b1[:4]))
        f.write(fmt_vec4("NES_G_B1B", b1[4:]))
        f.write(fmt_vec4_arr("NES_G_W2A", W2T[:, :4]))
        f.write(fmt_vec4_arr("NES_G_W2B", W2T[:, 4:]))
        f.write(fmt_vec3("NES_G_B2", b2))
        f.write("\n")
        f.write(fmt_vec4_arr("NES_S_W1A", Ws1T[:, :4]))
        f.write(fmt_vec4_arr("NES_S_W1B", Ws1T[:, 4:]))
        f.write(fmt_vec4("NES_S_B1A", bs1[:4]))
        f.write(fmt_vec4("NES_S_B1B", bs1[4:]))
        f.write(fmt_vec4_arr("NES_S_W2A", Ws2T[:, :4]))
        f.write(fmt_vec4_arr("NES_S_W2B", Ws2T[:, 4:]))
        f.write(fmt_vec3("NES_S_B2", bs2))
        f.write("\n#endif\n")
    print(f"[OK] Exported Co-Constructed NES v3.0 weights (377 params, 1.51 KB) -> {out_path} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
