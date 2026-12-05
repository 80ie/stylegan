#!/usr/bin/env python3
"""Render latent walks and training timelapses into outputs/<group>/videos/.

  walk:      interpolate latents through one or more network snapshots (GPU);
             several snapshots render the same path side by side.
  timelapse: play cached fakes*.png tiles across one or more runs in order (CPU); a run
             resumed from the previous selected run continues from its resume point.

Each video gets a sidecar <name>.json holding its parameters (read by the dashboard).

Usage:
  scripts/make_video.py walk ohx-color --snap 00006-.../network-snapshot-001460.pkl --seeds 0-15 --grid 2x2
  scripts/make_video.py timelapse ohx-color 00005-... 00006-... --tiles 3,7
"""

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tilecache import OUTPUTS_ROOT, ROOT, RUNS_ROOT, content_box, grid_tiles, load_opts, safe_join, tile_path

BG = (29, 32, 33)
FG = (235, 219, 178)


def parse_range(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)-(\d+)", part)
        out.extend(range(int(m.group(1)), int(m.group(2)) + 1) if m else [int(part)])
    if not out:
        raise ValueError("empty seed list")
    return out


def parse_grid(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)x(\d+)", s.strip())
    if not m or int(m.group(1)) < 1 or int(m.group(2)) < 1:
        raise ValueError("grid must look like 2x2")
    return int(m.group(1)), int(m.group(2))


def short_name(run: str) -> str:
    m = re.match(r"^(\d+)-", run)
    return m.group(1) if m else run[:16]


def progress(i: int, n: int) -> None:
    if i == n or i % max(1, n // 200) == 0:
        print(f"progress {i}/{n}", flush=True)


def label_bar(width: int, height: int, text: str) -> np.ndarray:
    bar = Image.new("RGB", (width, height), BG)
    font = ImageFont.load_default(size=max(10, int(height * 0.58)))
    ImageDraw.Draw(bar).text((height // 3, height // 2), text, fill=FG, font=font, anchor="lm")
    return np.asarray(bar)


def layout(tiles: np.ndarray, cols: int) -> np.ndarray:
    """[N, h, w, 3] -> [rows*h, cols*w, 3], unused cells left as background."""
    n, h, w = tiles.shape[:3]
    rows = math.ceil(n / cols)
    out = np.empty((rows * h, cols * w, 3), np.uint8)
    out[:] = BG
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * h:(r + 1) * h, c * w:(c + 1) * w] = t
    return out


def bars_box(group: str, runs, enabled: bool):
    """(x0, y0, x1, y1, ref_px): union of the runs' reals.png content boxes, or None for no crop.
    Measured on reals since fakes' bars are noisy; one fixed box keeps the frame steady."""
    if not enabled:
        return None
    boxes = []
    for run in sorted(set(runs)):
        try:
            meta = grid_tiles(group, run, "reals.png")
        except FileNotFoundError:
            continue
        boxes.append((*content_box(meta), meta["tile_size"]))
    if not boxes:
        print("[warn] no reals.png in the selected runs; not cropping bars", flush=True)
        return None
    box = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes), boxes[0][4])
    print(f"[info] cropping bars: x {box[0]}-{box[2]}, y {box[1]}-{box[3]} of {box[4]}px", flush=True)
    return box


def crop_px(box, n: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1, ref = box
    return x0 * n // ref, y0 * n // ref, x1 * n // ref, y1 * n // ref


def tile_dims(ts: int, box) -> tuple[int, int]:
    """Output (h, w) of one tile: ts per uncropped tile, minus the bars."""
    if not box:
        return ts, ts
    x0, y0, x1, y1, ref = box
    return ts * (y1 - y0) // ref, ts * (x1 - x0) // ref


class Mp4Writer:
    """Pipe RGB frames to ffmpeg (libx264, yuv420p), padding odd sizes to even."""

    def __init__(self, path: str, width: int, height: int, fps: float, crf: int):
        self.w, self.h = width + width % 2, height + height % 2
        self.proc = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}", "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium",
                "-movflags", "+faststart", "-f", "mp4", path,
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        if (h, w) != (self.h, self.w):
            frame = np.pad(frame, ((0, self.h - h), (0, self.w - w), (0, 0)), constant_values=0)
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg exited with {self.proc.returncode}")

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()


# --- walk -------------------------------------------------------------------

def interp_keys(keys, t: float, kind: str):
    """keys [T, K, D] looped over K; returns [T, D] at fractional keyframe t."""
    import torch

    k = keys.shape[1]
    i = math.floor(t)
    u = t - i
    k0, k1 = keys[:, i % k], keys[:, (i + 1) % k]
    if kind == "linear":
        return k0 + (k1 - k0) * u
    if kind == "slerp":
        n0, n1 = k0.norm(dim=1, keepdim=True), k1.norm(dim=1, keepdim=True)
        a, b = k0 / n0, k1 / n1
        omega = torch.acos((a * b).sum(1, keepdim=True).clamp(-1 + 1e-7, 1 - 1e-7))
        so = torch.sin(omega)
        d = (torch.sin((1 - u) * omega) * a + torch.sin(u * omega) * b) / so
        return d * (n0 + (n1 - n0) * u)
    # Catmull-Rom: C1-smooth through every keyframe.
    km, k2 = keys[:, (i - 1) % k], keys[:, (i + 2) % k]
    return 0.5 * (
        2 * k0 + (k1 - km) * u + (2 * km - 5 * k0 + 4 * k1 - k2) * u ** 2 + (3 * k0 - km - 3 * k1 + k2) * u ** 3
    )


def class_labels(G, n: int, cls, repeat: int = 1):
    """One-hot labels for n tiles (each repeated): all class cls, or cycling through the classes. None if unconditional."""
    import torch
    import torch.nn.functional as F

    if not G.c_dim:
        return None
    idx = torch.full([n], cls) if cls is not None else torch.arange(n) % G.c_dim
    return F.one_hot(idx, G.c_dim).float().repeat_interleave(repeat, 0).to(G.mapping.fc0.weight.device)


def run_walk(args) -> dict:
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    sys.path.insert(0, os.path.join(ROOT, "stylegan3"))
    import torch
    import torch.nn.functional as F

    import legacy

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snaps = []
    for spec in args.snap:
        run, _, pkl = spec.partition("/")
        path = safe_join(RUNS_ROOT, args.group, run, pkl)
        if not path or not pkl.endswith(".pkl") or not os.path.isfile(path):
            sys.exit(f"snapshot not found: {spec}")
        m = re.search(r"(\d+)\.pkl$", pkl)
        snaps.append({"run": run, "pkl": pkl, "path": path, "kimg": int(m.group(1)) if m else None})

    Gs = []
    for s in snaps:
        print(f"[load] {s['run']}/{s['pkl']}", flush=True)
        with open(s["path"], "rb") as f:
            Gs.append(legacy.load_network_pkl(f)["G_ema"].eval().requires_grad_(False).to(device))

    gw, gh = parse_grid(args.grid)
    n_tiles = gw * gh
    seeds = parse_range(args.seeds)
    z_dim = Gs[0].z_dim
    fps = args.fps

    def zs(seed_list):
        return torch.from_numpy(np.stack([np.random.RandomState(s).randn(z_dim) for s in seed_list])).float().to(device)

    if args.path == "circle":
        n_frames = max(1, round(args.loop_sec * fps))
        ab = [np.random.RandomState(seeds[t % len(seeds)]).randn(2, z_dim) for t in range(n_tiles)]
        za = torch.from_numpy(np.stack([x[0] for x in ab])).float().to(device)
        zb = torch.from_numpy(np.stack([x[1] for x in ab])).float().to(device)
        frames_per_key = None
    else:
        n_keys = max(2, len(seeds) // n_tiles)
        all_seeds = np.array([seeds[i % len(seeds)] for i in range(n_tiles * n_keys)])
        if args.shuffle_seed is not None:
            np.random.RandomState(args.shuffle_seed).shuffle(all_seeds)
        z_keys = zs(all_seeds).reshape(n_tiles, n_keys, z_dim)
        frames_per_key = max(1, round(args.sec_per_key * fps))
        n_frames = n_keys * frames_per_key
        w_keys = None
        if args.space == "w":
            w_keys = [
                G.mapping(z_keys.reshape(-1, z_dim), class_labels(G, n_tiles, args.cls, n_keys),
                          truncation_psi=args.psi, truncation_cutoff=args.trunc_cutoff)[:, 0]
                .reshape(n_tiles, n_keys, -1)
                for G in Gs
            ]

    ts = args.tile_size or Gs[0].img_resolution
    box = bars_box(args.group, [s["run"] for s in snaps], args.crop_bars)
    th, tw = tile_dims(ts, box)
    label_h = max(20, ts // 16) if args.label else 0
    gap = 8 if len(Gs) > 1 else 0
    panel_w, panel_h = gw * tw, gh * th + label_h
    width = len(Gs) * panel_w + gap * (len(Gs) - 1)
    labels = [
        label_bar(panel_w, label_h, f"{short_name(s['run'])} · {s['kimg']} kimg") if label_h else None for s in snaps
    ]
    print(f"[info] {len(Gs)} snapshot(s), {gw}x{gh} grid, {n_frames} frames, {width}x{panel_h}", flush=True)

    def render(G, gi, f):
        if args.path == "circle":
            ang = 2 * math.pi * f / n_frames
            ws = G.mapping(za * math.cos(ang) + zb * math.sin(ang), class_labels(G, n_tiles, args.cls),
                           truncation_psi=args.psi, truncation_cutoff=args.trunc_cutoff)
        elif args.space == "w":
            ws = interp_keys(w_keys[gi], f / frames_per_key, args.interp).unsqueeze(1).repeat(1, G.num_ws, 1)
        else:
            z = interp_keys(z_keys, f / frames_per_key, args.interp)
            ws = G.mapping(z, class_labels(G, n_tiles, args.cls), truncation_psi=args.psi, truncation_cutoff=args.trunc_cutoff)
        imgs = torch.cat([G.synthesis(w, noise_mode=args.noise) for w in ws.split(8)])
        if box:
            x0, y0, x1, y1 = crop_px(box, imgs.shape[-1])
            imgs = imgs[..., y0:y1, x0:x1]
        if tuple(imgs.shape[-2:]) != (th, tw):
            imgs = F.interpolate(imgs, size=(th, tw), mode="area" if tw < imgs.shape[-1] else "bilinear")
        imgs = (imgs * 127.5 + 128).clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        return layout(imgs, gw)

    def frames():
        with torch.no_grad():
            for f in range(n_frames):
                canvas = np.empty((panel_h, width, 3), np.uint8)
                canvas[:] = BG
                for gi, G in enumerate(Gs):
                    x0 = gi * (panel_w + gap)
                    if label_h:
                        canvas[:label_h, x0:x0 + panel_w] = labels[gi]
                    canvas[label_h:, x0:x0 + panel_w] = render(G, gi, f)
                yield canvas

    default_name = f"walk-{short_name(snaps[0]['run'])}-{snaps[0]['kimg']}" + (f"-x{len(snaps)}" if len(snaps) > 1 else "")
    return {
        "default_name": default_name, "frames": frames(), "n_frames": n_frames, "width": width, "height": panel_h,
        "sources": [f"{s['run']}/{s['pkl']}" for s in snaps],
    }


# --- timelapse --------------------------------------------------------------

def resumed_from(opts: dict) -> str | None:
    p = opts.get("resume_pkl")
    return os.path.dirname(os.path.abspath(p)) if p else None


def timelapse_snapshots(group: str, runs: list[str]) -> list[dict]:
    """fakes*.png across runs in name order. Where a run resumed from the previous selected run,
    the parent stops at the resume kimg and the child picks up after it."""
    chain = []
    for run in sorted(runs):
        run_dir = safe_join(RUNS_ROOT, group, run)
        if not run_dir or not os.path.isdir(run_dir):
            sys.exit(f"run not found: {run}")
        chain.append((run, run_dir, load_opts(run_dir)))
    out = []
    for i, (run, run_dir, opts) in enumerate(chain):
        lo, hi = -1, math.inf
        if i > 0 and resumed_from(opts) == chain[i - 1][1]:
            lo = opts.get("resume_kimg") or 0
        if i + 1 < len(chain) and resumed_from(chain[i + 1][2]) == run_dir:
            hi = chain[i + 1][2].get("resume_kimg") or 0
        for fname in sorted(os.listdir(run_dir)):
            m = re.fullmatch(r"fakes(\d+)\.png", fname)
            if m and lo < int(m.group(1)) <= hi:
                out.append({"run": run, "file": fname, "kimg": int(m.group(1))})
    return out


def run_timelapse(args) -> dict:
    snaps = timelapse_snapshots(args.group, args.runs)
    if not snaps:
        sys.exit("no fakes*.png found in the selected runs")
    first = grid_tiles(args.group, snaps[0]["run"], snaps[0]["file"])
    tiles = list(range(first["count"])) if args.tiles == "all" else [int(x) for x in args.tiles.split(",") if x.strip()]
    if not tiles or any(not 0 <= t < first["count"] for t in tiles):
        sys.exit(f"tiles must be 'all' or indices in 0..{first['count'] - 1}")
    cols = args.cols or (first["cols"] if len(tiles) == first["count"] else math.ceil(math.sqrt(len(tiles))))
    cols = min(cols, len(tiles))
    ts = args.tile_size or first["tile_size"]
    box = bars_box(args.group, [s["run"] for s in snaps], args.crop_bars)
    th, tw = tile_dims(ts, box)
    rows = math.ceil(len(tiles) / cols)
    label_h = max(20, ts // 16) if args.label else 0
    width, height = cols * tw, rows * th + label_h

    fps = args.fps
    hold, xfade = max(1, args.hold), max(0, args.xfade)
    end_hold = round(args.end_hold * fps)
    n_frames = len(snaps) * hold + (len(snaps) - 1) * xfade + end_hold
    print(f"[info] {len(snaps)} snapshots across {len(set(s['run'] for s in snaps))} run(s), "
          f"{len(tiles)} tile(s), {n_frames} frames, {width}x{height}", flush=True)

    def compose(s):
        meta = grid_tiles(args.group, s["run"], s["file"])
        imgs = []
        for t in tiles:
            with Image.open(tile_path(meta, t)) as im:
                im = im.convert("RGB")
                if box:
                    im = im.crop(crop_px(box, im.width))
                if im.size != (tw, th):
                    im = im.resize((tw, th), Image.Resampling.LANCZOS)
                imgs.append(np.asarray(im))
        frame = layout(np.stack(imgs), cols)
        if label_h:
            frame = np.concatenate([frame, label_bar(width, label_h, f"{short_name(s['run'])} · {s['kimg']} kimg")])
        return frame

    def frames():
        prev = None
        for s in snaps:
            cur = compose(s)
            if prev is not None:
                for k in range(1, xfade + 1):
                    a = k / (xfade + 1)
                    yield (prev.astype(np.float32) * (1 - a) + cur.astype(np.float32) * a).astype(np.uint8)
            for _ in range(hold):
                yield cur
            prev = cur
        for _ in range(end_hold):
            yield prev

    tile_tag = "all" if len(tiles) == first["count"] else "t" + "-".join(map(str, tiles[:6]))
    runs = sorted(set(s["run"] for s in snaps))
    span = short_name(runs[0]) + (f"-{short_name(runs[-1])}" if len(runs) > 1 else "")
    return {
        "default_name": f"timelapse-{span}-{tile_tag}", "frames": frames(), "n_frames": n_frames,
        "width": width, "height": height, "sources": [f"{s['run']}/{s['file']}" for s in snaps],
    }


# --- main -------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    def common(p):
        p.add_argument("group", help="Run group under stylegan3/runs (e.g. ohx-color)")
        p.add_argument("--tile-size", type=int, default=512, help="Output px per tile; 0 = native (default 512)")
        p.add_argument("--fps", type=float, default=30)
        p.add_argument("--crf", type=int, default=18, help="libx264 CRF, lower = better (default 18)")
        p.add_argument("--label", action=argparse.BooleanOptionalAction, default=True, help="Run/kimg label bar")
        p.add_argument("--crop-bars", action=argparse.BooleanOptionalAction, default=True,
                       help="Crop black borders, measured on the runs' reals.png (default on)")
        p.add_argument("--name", help="Output basename (default: timestamp + description)")

    w = sub.add_parser("walk", help="Latent walk through network snapshots (GPU)")
    common(w)
    w.add_argument("--snap", action="append", required=True, help="RUN/network-snapshot-NNNNNN.pkl (repeatable)")
    w.add_argument("--seeds", default="0-3", help="e.g. 0-15,42 (default 0-3)")
    w.add_argument("--grid", default="1x1", help="Tiles per snapshot, WxH (default 1x1)")
    w.add_argument("--path", choices=["keyframes", "circle"], default="keyframes",
                   help="keyframes: loop through seeds; circle: great-circle loop in z per tile (ignores --space)")
    w.add_argument("--interp", choices=["cubic", "linear", "slerp"], default="cubic")
    w.add_argument("--space", choices=["z", "w"], default="z", help="Interpolate keyframes in z or w")
    w.add_argument("--sec-per-key", type=float, default=2.0, help="Seconds between keyframes (default 2)")
    w.add_argument("--loop-sec", type=float, default=8.0, help="Circle loop duration (default 8)")
    w.add_argument("--psi", type=float, default=1.0, help="Truncation psi (default 1)")
    w.add_argument("--trunc-cutoff", type=int, default=None, help="Truncate only the first N ws")
    w.add_argument("--noise", choices=["const", "random", "none"], default="const")
    w.add_argument("--class", "--cls", dest="cls", type=int, default=None,
                   help="Class for conditional snapshots (default: tiles cycle through classes)")
    w.add_argument("--shuffle-seed", type=int, default=None, help="Shuffle keyframe order")
    w.add_argument("--gpu", default="1", help="CUDA_VISIBLE_DEVICES (default 1)")
    w.set_defaults(func=run_walk)

    t = sub.add_parser("timelapse", help="Training progress from cached fakes tiles (CPU)")
    common(t)
    t.add_argument("runs", nargs="+", help="Run dir names; played in name order")
    t.add_argument("--tiles", default="0", help="'all' or comma-separated tile indices (default 0)")
    t.add_argument("--cols", type=int, default=0, help="Layout columns; 0 = auto")
    t.add_argument("--hold", type=int, default=6, help="Frames per snapshot (default 6)")
    t.add_argument("--xfade", type=int, default=0, help="Crossfade frames between snapshots (default 0)")
    t.add_argument("--end-hold", type=float, default=2.0, help="Seconds to hold the last frame (default 2)")
    t.set_defaults(func=run_timelapse)

    args = ap.parse_args()
    if args.tile_size and args.tile_size < 16:
        ap.error("--tile-size must be 0 or >= 16")
    if args.mode == "walk":
        try:
            parse_range(args.seeds), parse_grid(args.grid)
        except ValueError as e:
            ap.error(str(e))

    job = args.func(args)
    out_dir = os.path.join(OUTPUTS_ROOT, args.group, "videos")
    os.makedirs(out_dir, exist_ok=True)
    name = args.name or f"{time.strftime('%Y%m%d-%H%M%S')}-{job['default_name']}"
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name).removesuffix(".mp4")
    final = os.path.join(out_dir, f"{name}.mp4")
    part = final + ".part"

    # Cancel from the dashboard sends SIGTERM; unwind so the partial file is removed.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    writer = Mp4Writer(part, job["width"], job["height"], args.fps, args.crf)
    t0 = time.time()
    try:
        for i, frame in enumerate(job["frames"], 1):
            writer.write(frame)
            progress(i, job["n_frames"])
        writer.close()
    except BaseException:
        writer.kill()
        if os.path.exists(part):
            os.remove(part)
        raise

    params = {k: v for k, v in vars(args).items() if k not in ("func", "mode", "group", "name")}
    with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
        json.dump({
            "mode": args.mode, "group": args.group, "created": time.time(), "params": params,
            "frames": job["n_frames"], "fps": args.fps, "width": writer.w, "height": writer.h,
            "duration": job["n_frames"] / args.fps, "sources": job["sources"],
            "render_sec": round(time.time() - t0, 1),
        }, f, indent=1)
    os.replace(part, final)
    print(f"[done] {final} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
