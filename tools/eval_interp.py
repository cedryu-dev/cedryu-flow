#!/usr/bin/env python3
import argparse
import numpy as np

def read_pnm(path):
    with open(path, "rb") as f:
        tokens = []
        while len(tokens) < 4:
            line = f.readline()
            if not line:
                raise ValueError(f"Invalid PNM header: {path}")
            line = line.split(b"#", 1)[0].strip()
            if line:
                tokens.extend(line.split())
        magic = tokens[0].decode("ascii")
        w, h, maxv = int(tokens[1]), int(tokens[2]), int(tokens[3])
        raw = f.read()
    ch = 3 if magic == "P6" else 1
    arr = np.frombuffer(raw, dtype=np.uint8, count=w * h * ch)
    if ch == 3:
        return arr.reshape((h, w, 3)).astype(np.float32) / float(maxv)
    return arr.reshape((h, w)).astype(np.float32) / float(maxv)

def save_ppm(path, img_f32):
    u8 = np.clip(np.rint(img_f32 * 255.0), 0, 255).astype(np.uint8)
    h, w, _ = u8.shape
    with open(path, "wb") as f:
        f.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        f.write(np.ascontiguousarray(u8).tobytes())

def resize_nn(img, th, tw):
    sh, sw = img.shape[:2]
    if sh == th and sw == tw:
        return img
    ys = np.clip((np.arange(th) * sh) // th, 0, sh - 1)
    xs = np.clip((np.arange(tw) * sw) // sw, 0, sw - 1)
    return img[ys[:, None], xs[None, :]]

def box5(x):
    p = np.pad(x, 2, mode="edge")
    s = p[:-4, :] + p[1:-3, :] + p[2:-2, :] + p[3:-1, :] + p[4:, :]
    return (s[:, :-4] + s[:, 1:-3] + s[:, 2:-2] + s[:, 3:-1] + s[:, 4:]) / 25.0

def ssim_map(a_rgb, b_rgb):
    a = 0.299 * a_rgb[..., 0] + 0.587 * a_rgb[..., 1] + 0.114 * a_rgb[..., 2]
    b = 0.299 * b_rgb[..., 0] + 0.587 * b_rgb[..., 1] + 0.114 * b_rgb[..., 2]
    ma, mb = box5(a), box5(b)
    va = np.maximum(box5(a * a) - ma * ma, 0.0)
    vb = np.maximum(box5(b * b) - mb * mb, 0.0)
    cab = box5(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * ma * mb + c1) * (2 * cab + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))

def laplacian_abs(rgb):
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    p = np.pad(luma, 1, mode="edge")
    return np.abs(4.0 * luma - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:])

def err_to_heatmap(err_8x):
    v = np.clip(err_8x, 0.0, 1.0)
    r = np.clip(v * 3.0 - 1.0, 0.0, 1.0)
    g = np.clip(np.minimum(v * 3.0, 3.0 - v * 3.0), 0.0, 1.0)
    b = np.clip(1.0 - v * 2.5, 0.0, 1.0) * (v > 0.02)
    return np.stack([r, g, b], axis=-1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--interp", required=True)
    ap.add_argument("--f0", default="")
    ap.add_argument("--f1", default="")
    ap.add_argument("--hud-mask", default="")
    ap.add_argument("--report", default="tests/stress/eval_report.ppm")
    args = ap.parse_args()

    gt = read_pnm(args.gt)
    pred = read_pnm(args.interp)
    h, w, _ = gt.shape
    if pred.shape != gt.shape:
        raise ValueError(f"解析度不符: GT={gt.shape}, Interp={pred.shape}")

    yy, xx = np.mgrid[0:h, 0:w]
    valid = ~((xx < 120) & (yy < 48))

    hud = (read_pnm(args.hud_mask) > 0.5) if args.hud_mask else np.zeros((h, w), dtype=bool)
    if args.f0 and args.f1:
        f0 = resize_nn(read_pnm(args.f0), h, w)
        f1 = resize_nn(read_pnm(args.f1), h, w)
        motion = (np.mean(np.abs(f1 - f0), axis=-1) > 0.04) & valid & (~hud)
    else:
        motion = valid & (~hud)

    diff = np.abs(pred - gt)
    mse_all = float(np.mean((pred[valid] - gt[valid]) ** 2))
    psnr_all = 10.0 * np.log10(1.0 / max(mse_all, 1e-10))

    mse_mot = float(np.mean((pred[motion] - gt[motion]) ** 2)) if np.any(motion) else mse_all
    psnr_mot = 10.0 * np.log10(1.0 / max(mse_mot, 1e-10))
    ssim = ssim_map(gt, pred)
    ssim_mot = float(np.mean(ssim[motion])) if np.any(motion) else float(np.mean(ssim[valid]))

    hud_mae = float(np.mean(diff[hud & valid])) if np.any(hud & valid) else 0.0
    scene_mask = valid & (~hud)
    sharp_ratio = float(np.mean(laplacian_abs(pred)[scene_mask]) / max(np.mean(laplacian_abs(gt)[scene_mask]), 1e-6))

    print("================ Cedryu Flow 精細畫質評測報告 ================")
    print(f"全畫面 PSNR          : {psnr_all:6.2f} dB")
    print(f"動態邊緣 PSNR        : {psnr_mot:6.2f} dB   (目標 > 34.0 dB)")
    print(f"動態邊緣 SSIM        : {ssim_mot:6.4f}      (目標 > 0.9400)")
    print(f"靜態 HUD MAE         : {hud_mae:6.4f}      (目標 < 0.0050)")
    print(f"高頻銳度保留率       : {sharp_ratio:6.3f}x     (目標 0.90 ~ 1.10x)")
    print("==============================================================")

    err_l1 = np.mean(diff, axis=-1) * valid
    bh, bw = h // 64, w // 64
    grid_err = err_l1[:bh * 64, :bw * 64].reshape(bh, 64, bw, 64).mean(axis=(1, 3))
    hy, hx = np.unravel_index(int(np.argmax(grid_err)), grid_err.shape)
    cy, cx = hy * 64 + 32, hx * 64 + 32

    qh, qw = h // 2, w // 2
    half_w = qw // 2
    cw, ch = half_w // 4, qh // 4
    x0 = int(np.clip(cx - cw // 2, 0, max(0, w - cw)))
    y0 = int(np.clip(cy - ch // 2, 0, max(0, h - ch)))

    zoom_gt = np.repeat(np.repeat(gt[y0:y0 + ch, x0:x0 + cw], 4, axis=0), 4, axis=1)
    zoom_pr = np.repeat(np.repeat(pred[y0:y0 + ch, x0:x0 + cw], 4, axis=0), 4, axis=1)
    q4 = np.zeros((qh, qw, 3), dtype=np.float32)
    q4[:ch * 4, :cw * 4] = zoom_gt
    q4[:ch * 4, half_w:half_w + cw * 4] = zoom_pr
    q4[:, max(0, half_w - 1):min(qw, half_w + 1)] = np.array([1.0, 0.95, 0.1], np.float32)

    heat = err_to_heatmap(err_l1 * 8.0)
    report = np.zeros((qh * 2, qw * 2, 3), dtype=np.float32)
    report[:qh, :qw] = gt[::2, ::2][:qh, :qw]
    report[:qh, qw:] = pred[::2, ::2][:qh, :qw]
    report[qh:, :qw] = heat[::2, ::2][:qh, :qw]
    report[qh:, qw:] = q4

    save_ppm(args.report, report)
    print(f"🖼️  已輸出四宮格診斷圖：{args.report} (最差熱點中心: {cx},{cy})")

if __name__ == "__main__":
    main()
