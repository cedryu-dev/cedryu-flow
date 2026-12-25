#!/usr/bin/env python3
import argparse, os
import numpy as np

def smooth_noise_2d(X, Y, cell, seed):
    rng = np.random.RandomState(seed)
    gw, gh = 160, 100
    grid = rng.rand(gh, gw).astype(np.float32)
    gx = (X / cell + 40.0) % (gw - 2)
    gy = (Y / cell + 30.0) % (gh - 2)
    x0 = np.floor(gx).astype(np.int32)
    y0 = np.floor(gy).astype(np.int32)
    fx = gx - x0
    fy = gy - y0
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    n00 = grid[y0, x0]
    n10 = grid[y0, x0 + 1]
    n01 = grid[y0 + 1, x0]
    n11 = grid[y0 + 1, x0 + 1]
    return (1 - sy) * ((1 - sx) * n00 + sx * n10) + sy * ((1 - sx) * n01 + sx * n11)

def fbm(X, Y, seed_base):
    v = (
        0.55 * smooth_noise_2d(X, Y, 64.0, seed_base + 1)
        + 0.30 * smooth_noise_2d(X, Y, 28.0, seed_base + 2)
        + 0.15 * smooth_noise_2d(X, Y, 12.0, seed_base + 3)
    )
    return v * 2.0 - 1.0

def render_frame(w, h, t):
    xs = (np.arange(w, dtype=np.float32) + 0.5) * (1280.0 / w)
    ys = (np.arange(h, dtype=np.float32) + 0.5) * (720.0 / h)
    X, Y = np.meshgrid(xs, ys)

    # [層 1] 非週期多階自然岩地紋理 + 大格道路標線 (平移 +14, +6)
    bx, by = X - 14.0 * t, Y - 6.0 * t
    n1 = fbm(bx, by, 10)
    n2 = fbm(bx * 0.7 + 120.0, by * 0.7 - 80.0, 20)
    img = np.empty((h, w, 3), dtype=np.float32)
    img[..., 0] = 0.24 + 0.16 * n1 + 0.05 * n2
    img[..., 1] = 0.31 + 0.18 * n1 - 0.04 * n2
    img[..., 2] = 0.36 + 0.15 * n1 + 0.08 * n2

    # 寬鬆道路格線（避免過密奈奎斯特走樣）
    gx = np.abs(((bx + 0.12 * by) % 140.0) - 70.0)
    gy = np.abs(((by - 0.06 * bx) % 140.0) - 70.0)
    road_w = np.clip(1.0 - np.minimum(gx, gy) / 3.2, 0.0, 1.0)
    img = img * (1.0 - 0.45 * road_w[..., None]) + np.array([0.82, 0.85, 0.88], np.float32) * (0.45 * road_w[..., None])

    # [層 2] 平滑紋理平移圓盤 (平移 +12, -5，模擬角色/載具)
    cx, cy = 480.0 + 12.0 * t, 330.0 - 5.0 * t
    dx, dy = X - cx, Y - cy
    r = np.hypot(dx, dy)
    disc_w = np.clip((110.0 - r) / 1.5, 0.0, 1.0)
    dtex = fbm(dx * 1.4 + 200.0, dy * 1.4 + 200.0, 30)
    dcol = np.stack([0.78 + 0.18 * dtex, 0.56 + 0.15 * dtex, 0.22 + 0.12 * dtex], axis=-1)
    ring = (r >= 94.0) & (r <= 104.0)
    dcol[ring] = np.array([0.95, 0.86, 0.55], np.float32)
    img = img * (1.0 - disc_w[..., None]) + dcol * disc_w[..., None]

    # [層 3] 大週期等亮度異色紋理塊 (週期 56px，高於 L2 奈奎斯特)
    ix = X - (950.0 - 18.0 * t)
    iy = Y - (250.0 + 2.0 * t)
    iso_mask = (np.abs(ix) <= 120.0) & (np.abs(iy) <= 80.0)
    itex = fbm(ix * 1.2 + 300.0, iy * 1.2 + 300.0, 40)
    s_edge = np.sin(ix * 0.11 + iy * 0.03) + 0.25 * itex
    stripe = s_edge >= 0.0
    iso_col = np.where(stripe[..., None],
                       np.array([0.80, 0.38, 0.40], np.float32),
                       np.array([0.29, 0.61, 0.42], np.float32))
    iso_border = iso_mask & ((np.abs(ix) >= 115.0) | (np.abs(iy) >= 75.0))
    iso_col[iso_border] = np.array([0.94, 0.94, 0.96], np.float32)
    img[iso_mask] = iso_col[iso_mask]

    # [層 4] 前景反向快速移動非週期紋理護盾板 (平移 -22, -6)
    fx = X - (660.0 - 22.0 * t)
    fy = Y - (400.0 - 6.0 * t)
    panel = (np.abs(fx) <= 95.0) & (np.abs(fy) <= 78.0)
    ptex = fbm(fx * 1.6 + 500.0, fy * 1.6 + 500.0, 50)
    pcol = np.stack([0.16 + 0.16 * ptex, 0.62 + 0.22 * ptex, 0.80 + 0.14 * ptex], axis=-1)
    p_border = panel & ((np.abs(fx) >= 91.0) | (np.abs(fy) >= 74.0))
    pcol[p_border] = np.array([0.95, 0.98, 1.0], np.float32)
    img[panel] = pcol[panel]

    # [層 5] 靜態實心血條 HUD + 準心
    hud_box = (X >= 48.0) & (X <= 320.0) & (Y >= 588.0) & (Y <= 668.0)
    img[hud_box] = np.array([0.08, 0.10, 0.13], np.float32)
    hud_border = hud_box & ((X <= 51.0) | (X >= 317.0) | (Y <= 591.0) | (Y >= 665.0))
    img[hud_border] = np.array([0.88, 0.92, 0.96], np.float32)
    hp_bar = (X >= 64.0) & (X <= 304.0) & (Y >= 614.0) & (Y <= 644.0)
    hp_tick = hp_bar & (((X - 64.0) % 24.0) < 2.0)
    img[hp_bar] = np.array([0.88, 0.20, 0.22], np.float32)
    img[hp_tick] = np.array([0.12, 0.04, 0.05], np.float32)

    cross = ((np.abs(Y - 360.0) < 1.2) & (np.abs(X - 640.0) >= 6.0) & (np.abs(X - 640.0) <= 22.0)) | \
            ((np.abs(X - 640.0) < 1.2) & (np.abs(Y - 360.0) >= 6.0) & (np.abs(Y - 360.0) <= 22.0))
    img[cross] = np.array([0.20, 0.98, 0.45], np.float32)
    hud_mask = hud_box | cross

    return np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8), (hud_mask.astype(np.uint8) * 255)

def save_ppm(path, img):
    h, w, _ = img.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(np.ascontiguousarray(img).tobytes())

def save_pgm(path, mask):
    h, w = mask.shape
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(np.ascontiguousarray(mask).tobytes())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="tests/real_sim")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for name, t in [("m3.ppm", -3.0), ("m2.ppm", -2.0), ("m1.ppm", -1.0), ("f0.ppm", 0.0), ("f1.ppm", 1.0)]:
        img, _ = render_frame(1280, 720, t)
        save_ppm(os.path.join(args.out_dir, name), img)
    gt, hm = render_frame(1920, 1080, 0.5)
    save_ppm(os.path.join(args.out_dir, "gt05.ppm"), gt)
    save_pgm(os.path.join(args.out_dir, "hud_mask.pgm"), hm)
    print(f"✅ 已生成擬真非週期遊戲場景於 {args.out_dir}/")

if __name__ == "__main__":
    main()
