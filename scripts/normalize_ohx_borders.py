#!/usr/bin/env python3
"""Normalize pillarboxed page widths in a 1024x1024 StyleGAN zip dataset.

Detects the non-black horizontal span [x0, x1) of each PNG, drops all-black
frames, and resizes/centers every page to an exact fixed width on pure black
margins so every image shares the exact same border coordinates.
"""

import argparse
import io
import os
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image


def process_one(args):
    name, raw, target_w, left, right, threshold = args
    im = Image.open(io.BytesIO(raw))
    arr = np.asarray(im)
    if arr.ndim != 3 or arr.shape != (1024, 1024, 3):
        raise ValueError(f"{name}: unexpected shape {arr.shape}")

    col_max = arr.max(axis=(0, 2))
    nz = np.flatnonzero(col_max > threshold)
    if len(nz) == 0:
        return (name, None, "dropped")

    x0, x1 = int(nz[0]), int(nz[-1]) + 1
    if x0 == left and x1 == right and arr[:, :left].max() == 0 and arr[:, right:].max() == 0:
        return (name, raw, "copied")

    crop = Image.fromarray(arr[:, x0:x1, :])
    if (x1 - x0) != target_w:
        crop = crop.resize((target_w, 1024), Image.Resampling.LANCZOS)

    canvas = Image.new("RGB", (1024, 1024), (0, 0, 0))
    canvas.paste(crop, (left, 0))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", compress_level=0)
    return (name, buf.getvalue(), "resized")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", help="Input StyleGAN dataset .zip")
    p.add_argument("--dst", help="Output .zip path (mutually exclusive with --in-place)")
    p.add_argument("--in-place", action="store_true", help="Write to <src>.tmp and atomically replace <src>")
    p.add_argument("--target-width", type=int, default=748, help="Target page width in pixels (default: 748)")
    p.add_argument("--threshold", type=int, default=2, help="Max channel value treated as black padding (default: 2)")
    p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    p.add_argument("--batch", type=int, default=256, help="Images processed per chunk to bound RAM")
    args = p.parse_args()

    if bool(args.dst) == bool(args.in_place):
        p.error("Specify exactly one of --dst or --in-place")

    target_w = args.target_width
    left = (1024 - target_w) // 2
    right = left + target_w
    out_path = f"{args.src}.tmp" if args.in_place else args.dst

    t0 = time.time()
    copied = resized = dropped = 0
    dropped_names = []

    with zipfile.ZipFile(args.src, "r") as zin, zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zout:
        infos = zin.infolist()
        png_names = [i.filename for i in infos if i.filename.lower().endswith(".png")]
        other_names = [i.filename for i in infos if not i.filename.lower().endswith(".png")]

        for name in other_names:
            zout.writestr(name, zin.read(name))

        total = len(png_names)
        print(f"Normalizing {total} images -> width={target_w} (x=[{left}, {right})), workers={args.workers}")

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for start in range(0, total, args.batch):
                chunk = png_names[start : start + args.batch]
                tasks = [(n, zin.read(n), target_w, left, right, args.threshold) for n in chunk]
                for name, data, status in ex.map(process_one, tasks):
                    if status == "dropped":
                        dropped += 1
                        dropped_names.append(name)
                    else:
                        zout.writestr(name, data)
                        if status == "copied":
                            copied += 1
                        else:
                            resized += 1

                done = start + len(chunk)
                if done % 2048 < args.batch or done == total:
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1e-6)
                    print(f"  {done}/{total} ({100*done/total:.1f}%) | copied={copied} resized={resized} dropped={dropped} | {rate:.0f} img/s", flush=True)

    if dropped_names:
        print("Dropped all-black images:", dropped_names)

    if copied + resized == 0:
        os.remove(out_path)
        sys.exit("Error: zero images written; aborted.")

    if args.in_place:
        os.replace(out_path, args.src)
        print(f"Replaced {args.src} in place ({time.time() - t0:.1f}s)")
    else:
        print(f"Wrote {out_path} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
