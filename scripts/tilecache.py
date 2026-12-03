"""Persistent tile cache for training snapshot grids (fakes*.png, reals.png).

Each grid is cropped once into outputs/<group>/images/<run>/<stem>/NN.webp (lossless)
and shared by the dashboard gallery and make_video.py.
"""

import json
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.path.join(ROOT, "stylegan3", "runs")
OUTPUTS_ROOT = os.path.join(ROOT, "outputs")

_POOL = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_META: dict[tuple[str, float], dict] = {}


def safe_join(base: str, *parts: str) -> str | None:
    base_abs = os.path.abspath(base)
    target = os.path.abspath(os.path.join(base_abs, *parts))
    if target == base_abs or target.startswith(base_abs + os.sep):
        return target
    return None


def load_opts(run_dir: str) -> dict:
    p = os.path.join(run_dir, "training_options.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def tile_size_for(run_dir: str) -> int:
    return int((load_opts(run_dir).get("training_set_kwargs") or {}).get("resolution") or 1024)


def tile_path(meta: dict, idx: int) -> str:
    if not 0 <= idx < meta["count"]:
        raise IndexError(f"tile idx {idx} out of range 0..{meta['count'] - 1}")
    return os.path.join(meta["dir"], f"{idx:02d}.webp")


def _lock_for(key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _read_meta(out_dir: str, mtime: float) -> dict | None:
    try:
        with open(os.path.join(out_dir, "meta.json")) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None
    if meta.get("src_mtime") != mtime:
        return None
    meta["dir"] = out_dir
    return meta


def _save_tile(tile: Image.Image, path: str) -> None:
    tile.save(path, format="WEBP", lossless=True, method=0)


def _build(src: str, out_dir: str, mtime: float, tile_size: int) -> dict:
    with Image.open(src) as im:
        im.load()
        grid = im.convert("RGB")
    cols = max(1, grid.width // tile_size)
    rows = max(1, grid.height // tile_size)
    tmp = f"{out_dir}.tmp{os.getpid()}-{threading.get_ident()}"
    os.makedirs(tmp, exist_ok=True)
    try:
        jobs = []
        for i in range(cols * rows):
            r, c = divmod(i, cols)
            box = (c * tile_size, r * tile_size, (c + 1) * tile_size, (r + 1) * tile_size)
            jobs.append(_POOL.submit(_save_tile, grid.crop(box), os.path.join(tmp, f"{i:02d}.webp")))
        for j in jobs:
            j.result()
        meta = {
            "src_mtime": mtime, "tile_size": tile_size, "cols": cols, "rows": rows,
            "count": cols * rows, "width": grid.width, "height": grid.height,
        }
        with open(os.path.join(tmp, "meta.json"), "w") as f:
            json.dump(meta, f)
        if os.path.isdir(out_dir):
            shutil.rmtree(out_dir, ignore_errors=True)
        try:
            os.rename(tmp, out_dir)
        except OSError:
            # Another process finished the same grid first; use theirs if it is current.
            existing = _read_meta(out_dir, mtime)
            if existing is None:
                raise
            return existing
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    meta["dir"] = out_dir
    return meta


def grid_tiles(group: str, run: str, fname: str) -> dict:
    """Return {dir, tile_size, cols, rows, count, width, height, src_mtime}, cropping on first use."""
    run_dir = safe_join(RUNS_ROOT, group, run)
    src = safe_join(RUNS_ROOT, group, run, fname)
    out_dir = safe_join(OUTPUTS_ROOT, group, "images", run, os.path.splitext(fname)[0])
    if not run_dir or not src or not out_dir or not fname.endswith(".png") or not os.path.isfile(src):
        raise FileNotFoundError(f"grid not found: {group}/{run}/{fname}")
    mtime = os.path.getmtime(src)
    key = (out_dir, mtime)
    meta = _META.get(key)
    if meta is not None:
        return meta
    with _lock_for(out_dir):
        meta = _read_meta(out_dir, mtime) or _build(src, out_dir, mtime, tile_size_for(run_dir))
    _META[key] = meta
    return meta


def content_box(meta: dict, threshold: int = 8) -> list[int]:
    """[x0, y0, x1, y1] (tile px) bounding non-black pixels across all tiles; memoized in meta."""
    if "content_box" not in meta:
        def mask(i):
            with Image.open(tile_path(meta, i)) as im:
                return np.asarray(im.convert("RGB")).max(axis=2) > threshold
        cols = rows = False
        for m in _POOL.map(mask, range(meta["count"])):
            cols, rows = cols | m.any(axis=0), rows | m.any(axis=1)
        xs, ys = np.flatnonzero(cols), np.flatnonzero(rows)
        n = meta["tile_size"]
        meta["content_box"] = [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1] if len(xs) else [0, 0, n, n]
    return meta["content_box"]
