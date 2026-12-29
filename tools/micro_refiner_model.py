#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Cedryu Flow Micro-Refiner model skeleton and FP16 weight dry-run exporter.

Inputs  (10 ch): [warped_prev_rgb(3), curr_rgb(3), flow_xy(2), conf(1), hud_mask(1)]
Outputs  (4 ch): [delta_rgb(3), delta_alpha(1)] masked by (1 - hud_mask)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys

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
MAX_FP16_BYTES = 100_000  # strict decimal 100 KB (also under 100 KiB = 102,400 B)


def build_layer_specs(
    in_ch: int = IN_CH,
    hidden_ch: int = DEFAULT_HIDDEN,
    num_blocks: int = DEFAULT_BLOCKS,
    out_ch: int = OUT_CH,
) -> list[tuple[str, tuple[int, ...]]]:
    """Return exact (param_name, shape) specs matching MicroRefiner.named_parameters()."""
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


if HAS_TORCH:

    class DWSepResBlock(nn.Module):
        def __init__(self, ch: int) -> None:
            super().__init__()
            self.dw = nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=True)
            self.act = nn.LeakyReLU(0.1, inplace=True)
            self.pw = nn.Conv2d(ch, ch, kernel_size=1, bias=True)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return x + self.pw(self.act(self.dw(x)))


    class MicroRefiner(nn.Module):
        def __init__(
            self,
            in_ch: int = IN_CH,
            hidden_ch: int = DEFAULT_HIDDEN,
            num_blocks: int = DEFAULT_BLOCKS,
            out_ch: int = OUT_CH,
        ) -> None:
            super().__init__()
            self.stem = nn.Conv2d(in_ch, hidden_ch, kernel_size=3, padding=1, bias=True)
            self.act = nn.LeakyReLU(0.1, inplace=True)
            self.blocks = nn.ModuleList([DWSepResBlock(hidden_ch) for _ in range(num_blocks)])
            self.head = nn.Conv2d(hidden_ch, out_ch, kernel_size=3, padding=1, bias=True)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            hud_mask = x[:, 9:10].clamp(0.0, 1.0)
            h = self.act(self.stem(x))
            for block in self.blocks:
                h = block(h)
            raw = self.head(h)
            # Zero out residual corrections over static HUD pixels
            return torch.tanh(raw) * 0.25 * (1.0 - hud_mask)


def export_dry_run(
    out_dir: Path,
    hidden_ch: int,
    num_blocks: int,
    frames_dir: Path | None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "micro_refiner_fp16.bin"
    manifest_path = out_dir / "micro_refiner_manifest.json"

    raw_chunks: list[bytes] = []
    manifest_layers: list[dict] = []
    offset = 0
    total_params = 0

    if HAS_TORCH:
        backend = f"pytorch-{torch.__version__}"
        model = MicroRefiner(IN_CH, hidden_ch, num_blocks, OUT_CH).eval()
        with torch.no_grad():
            dummy = torch.zeros((1, IN_CH, 128, 128), dtype=torch.float32)
            dummy[:, 9:10, :16, :16] = 1.0
            out = model(dummy)
            assert out.shape == (1, OUT_CH, 128, 128), f"Bad output shape: {out.shape}"
            assert torch.all(out[:, :, :16, :16] == 0.0), "HUD mask must zero residual"

            for name, param in model.named_parameters():
                vals = param.detach().cpu().to(torch.float16).reshape(-1).float().tolist()
                raw = struct.pack(f"<{len(vals)}e", *vals)
                raw_chunks.append(raw)
                manifest_layers.append(
                    {
                        "name": name,
                        "shape": list(param.shape),
                        "params": len(vals),
                        "offset_bytes": offset,
                        "bytes": len(raw),
                    }
                )
                offset += len(raw)
                total_params += len(vals)
    else:
        backend = "spec-fallback (torch not installed)"
        for name, shape in build_layer_specs(IN_CH, hidden_ch, num_blocks, OUT_CH):
            n = math.prod(shape)
            raw = struct.pack(f"<{n}e", *([0.0] * n))
            raw_chunks.append(raw)
            manifest_layers.append(
                {
                    "name": name,
                    "shape": list(shape),
                    "params": n,
                    "offset_bytes": offset,
                    "bytes": len(raw),
                }
            )
            offset += len(raw)
            total_params += n

    blob = b"".join(raw_chunks)
    bin_path.write_bytes(blob)

    frame_count = None
    if frames_dir is not None and frames_dir.is_dir():
        frame_count = len(list(frames_dir.glob("*.png")))

    manifest = {
        "backend": backend,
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
        "layers": manifest_layers,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Backend:      {backend}")
    print(f"Total params: {total_params:,}")
    print(f"FP16 size:    {len(blob):,} bytes ({len(blob) / 1024.0:.2f} KiB)")
    print(f"Limit check:  {'PASS' if len(blob) < MAX_FP16_BYTES else 'FAIL'} (< {MAX_FP16_BYTES:,} bytes)")
    print(f"Frames found: {frame_count if frame_count is not None else 'skipped'}")
    print(f"Output bin:   {bin_path}")
    print(f"Manifest:     {manifest_path}")
    return 0 if len(blob) < MAX_FP16_BYTES else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Cedryu Flow Micro-Refiner skeleton")
    parser.add_argument("--dry-run", action="store_true", help="Export FP16 weights and verify size")
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--blocks", type=int, default=DEFAULT_BLOCKS)
    parser.add_argument("--out-dir", type=Path, default=Path("demo_out/pack5"))
    parser.add_argument("--frames-dir", type=Path, default=Path("demo_out/train_frames_60fps"))
    args = parser.parse_args()

    if args.dry_run:
        return export_dry_run(args.out_dir, args.hidden, args.blocks, args.frames_dir)

    specs = build_layer_specs(IN_CH, args.hidden, args.blocks, OUT_CH)
    total = sum(math.prod(shape) for _, shape in specs)
    print(f"MicroRefiner spec: {total:,} params ({total * 2:,} bytes FP16). Pass --dry-run to export.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
