#!/usr/bin/env python3
import argparse, os
import numpy as np

FONT_5X7 = {
    "H": ["10001","10001","10001","11111","10001","10001","10001"],
    "P": ["11110","10001","10001","11110","10000","10000","10000"],
    " ": ["00000","00000","00000","00000","00000","00000","00000"],
    "/": ["00001","00010","00010","00100","01000","01000","10000"],
    "0": ["01110","10001","10011","10101","11001","10001","01110"],
    "1": ["00100","01100","00100","00100","00100","00100","01110"],
    "8": ["01110","10001","10001","01110","10001","10001","01110"],
    "9": ["01110","10001","10001","01111","00001","00010","01100"],
}

def make_text_bitmap(text: str) -> np.ndarray:
    cols = []
    for ch in text:
        rows = FONT_5X7.get(ch, FONT_5X7[" "])
        g = np.array([[1 if c == "1" else 0 for c in r] for r in rows], dtype=np.uint8)
        cols.append(g)
        cols.append(np.zeros((7, 1), dtype=np.uint8))
    return np.concatenate(cols, axis=1)

TEXT_BMP = make_text_bitmap("HP 98/100")

def render_frame(w: int, h: int, t: float):
    xs = (np.arange(w, dtype=np.float32) + 0.5) * (1280.0 / w)
    ys = (np.arange(h, dtype=np.float32) + 0.5) * (720.0 / h)
    X, Y = np.meshgrid(xs, ys)

    # [層 1] 多頻微紋理背景 + 細密斜向格線
    bx = X - 14.0 * t
    by = Y - 6.0 * t
    tex = (
        0.45 * np.sin(bx * 0.045 + by * 0.021) * np.cos(by * 0.038 - bx * 0.017)
        + 0.25 * np.sin(bx * 0.13 - by * 0.11 + 1.2)
        + 0.18 * np.cos(bx * 0.29 + by * 0.31)
        + 0.12 * np.sin(bx * 0.67 - by * 0.53)
    )
    img = np.empty((h, w, 3), dtype=np.float32)
    img[..., 0] = 0.22 + 0.14 * tex
    img[..., 1] = 0.28 + 0.16 * tex
    img[..., 2] = 0.34 + 0.15 * tex

    gx = np.abs(((bx + 0.18 * by) % 48.0) - 24.0)
    gy = np.abs(((by - 0.08 * bx) % 48.0) - 24.0)
    grid_w = np.clip(1.0 - np.minimum(gx, gy) / 1.4, 0.0, 1.0)
    img = img * (1.0 - 0.55 * grid_w[..., None]) + np.array([0.78, 0.84, 0.90], np.float32) * (0.55 * grid_w[..., None])

    # [層 2] 中景旋轉紋理齒輪與 12 條細輻條
    cx, cy = 560.0 + 10.0 * t, 365.0 - 4.0 * t
    dx, dy = X - cx, Y - cy
    r = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx) - 0.20 * t
    teeth = 155.0 + 16.0 * np.clip(np.cos(ang * 16.0) * 4.0, -1.0, 1.0)
    spoke_dist = r * np.abs(np.sin(ang * 6.0))
    gear_mask = ((r <= teeth) & (r >= 118.0)) | (r <= 34.0) | ((r < 120.0) & (r > 32.0) & (spoke_dist < 2.2))
    gear_tex = 0.5 + 0.5 * np.sin(r * 0.45 + ang * 16.0)
    gear_col = np.stack([0.72 + 0.20 * gear_tex, 0.52 + 0.18 * gear_tex, 0.20 + 0.12 * gear_tex], axis=-1)
    img[gear_mask] = gear_col[gear_mask]

    # [層 3] 等亮度異色移動條紋塊
    ix = X - (960.0 - 18.0 * t)
    iy = Y - (240.0 + 2.0 * t)
    iso_mask = (np.abs(ix) <= 110.0) & (np.abs(iy) <= 70.0)
    stripe = np.sin(ix * 0.22 + iy * 0.08) >= 0.0
    img[iso_mask & stripe] = np.array([0.82, 0.37, 0.39], np.float32)
    img[iso_mask & (~stripe)] = np.array([0.28, 0.61, 0.40], np.float32)

    # [層 4] 前景高速反向遮擋板 + 1.5px 移動斜向鐵絲網
    fx = X - (640.0 - 26.0 * t)
    fy = Y - (390.0 - 8.0 * t)
    panel = (fx >= -110.0) & (fx <= -10.0) & (np.abs(fy) <= 85.0)
    ptex = 0.5 + 0.5 * np.sin(fx * 0.35) * np.cos(fy * 0.35)
    pcol = np.stack([0.14 + 0.12 * ptex, 0.62 + 0.25 * ptex, 0.78 + 0.15 * ptex], axis=-1)
    img[panel] = pcol[panel]

    frame_box = (fx >= -10.0) & (fx <= 130.0) & (np.abs(fy) <= 85.0)
    d1 = np.abs(((fx + fy) % 16.0) - 8.0)
    d2 = np.abs(((fx - fy) % 16.0) - 8.0)
    wire_w = np.clip(1.0 - np.minimum(d1, d2) / 1.1, 0.0, 1.0)
    border_w = ((np.abs(fx - 130.0) < 2.0) | (np.abs(np.abs(fy) - 85.0) < 2.0)).astype(np.float32)
    w_alpha = np.where(frame_box, np.maximum(wire_w, border_w), 0.0)
    img = img * (1.0 - w_alpha[..., None]) + np.array([0.96, 0.96, 0.98], np.float32) * w_alpha[..., None]

    # [層 5] 靜態複雜 HUD（半透明底框 + 細刻度血條 + 小字 + 1px 準心）
    hud_mask = np.zeros((h, w), dtype=bool)
    hud_box = (X >= 48.0) & (X <= 340.0) & (Y >= 580.0) & (Y <= 672.0)
    img[hud_box] = img[hud_box] * 0.45 + np.array([0.06, 0.08, 0.11], np.float32) * 0.55
    hud_border = hud_box & ((X <= 50.0) | (X >= 338.0) | (Y <= 582.0) | (Y >= 670.0))
    img[hud_border] = np.array([0.88, 0.92, 0.96], np.float32)

    hp_bar = (X >= 64.0) & (X <= 316.0) & (Y >= 632.0) & (Y <= 654.0)
    hp_tick = hp_bar & (((X - 64.0) % 24.0) < 1.5)
    img[hp_bar] = np.array([0.88, 0.20, 0.22], np.float32)
    img[hp_tick] = np.array([0.12, 0.04, 0.05], np.float32)

    tx = np.floor((X - 64.0) / 2.2).astype(np.int32)
    ty = np.floor((Y - 596.0) / 2.2).astype(np.int32)
    in_txt = (tx >= 0) & (tx < TEXT_BMP.shape[1]) & (ty >= 0) & (ty < TEXT_BMP.shape[0])
    txt_on = in_txt & (TEXT_BMP[np.clip(ty, 0, TEXT_BMP.shape[0] - 1), np.clip(tx, 0, TEXT_BMP.shape[1] - 1)] > 0)
    img[txt_on] = np.array([0.96, 0.98, 1.0], np.float32)

    cross_h = (np.abs(Y - 360.0) < 1.0) & (np.abs(X - 640.0) >= 6.0) & (np.abs(X - 640.0) <= 22.0)
    cross_v = (np.abs(X - 640.0) < 1.0) & (np.abs(Y - 360.0) >= 6.0) & (np.abs(Y - 360.0) <= 22.0)
    cross = cross_h | cross_v
    img[cross] = np.array([0.20, 0.98, 0.45], np.float32)

    hud_mask |= hud_box | cross
    u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
    return u8, (hud_mask.astype(np.uint8) * 255)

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
    ap.add_argument("--src-width", type=int, default=1280)
    ap.add_argument("--src-height", type=int, default=720)
    ap.add_argument("--dst-width", type=int, default=1920)
    ap.add_argument("--dst-height", type=int, default=1080)
    ap.add_argument("--out-dir", default="tests/stress")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    for name, t in [("stress_m3.ppm", -3.0), ("stress_m2.ppm", -2.0), ("stress_m1.ppm", -1.0), ("stress_f0.ppm", 0.0), ("stress_f1.ppm", 1.0)]:
        img, _ = render_frame(args.src_width, args.src_height, t)
        save_ppm(os.path.join(args.out_dir, name), img)

    gt05, hud_mask = render_frame(args.dst_width, args.dst_height, 0.5)
    save_ppm(os.path.join(args.out_dir, "stress_gt05.ppm"), gt05)
    save_pgm(os.path.join(args.out_dir, "stress_hud_mask.pgm"), hud_mask)
    print(f"✅ 已生成 5 幀壓力序列與真值於 {args.out_dir}/ ({args.src_width}x{args.src_height} -> {args.dst_width}x{args.dst_height})")

if __name__ == "__main__":
    main()
