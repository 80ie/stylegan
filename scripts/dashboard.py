#!/usr/bin/env python3
"""Standalone web dashboard for StyleGAN runs.

Serves a dark-mode TensorBoard/W&B-style UI over stylegan3/runs/* with:
- Interactive multi-run ECharts scalars & hyperparam diff table
- D(train) vs D(near_unseen) vs D(fake) generalization view + GPU 1 eval runner
- Fast tile-cropped image gallery with full-res pan/zoom lightbox & A/B compare
- White-balanced huegrid palette breakdown

Usage:
  .venv/bin/python scripts/dashboard.py [--host 127.0.0.1] [--port 6008]
"""

import argparse
from collections import OrderedDict
import glob
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS_ROOT = os.path.join(ROOT, "stylegan3", "runs")
UI_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_ui")
STATS_WB = os.path.join(ROOT, "datasets", "subsets", "ohx_page_stats_wb.json")
EVAL_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_d_gap.py")

HUE_NAMES = [
    "cyan-", "azure", "blue", "violet", "magenta", "rose",
    "red", "orange", "yellow", "chart", "green", "spring",
]

# Thread-safe caches
_IMG_LOCK = threading.Lock()
_IMG_CACHE: OrderedDict[tuple[str, float], Image.Image] = OrderedDict()
_IMG_CACHE_MAX = 4

_TILE_LOCK = threading.Lock()
_TILE_CACHE: OrderedDict[tuple, tuple[bytes, str]] = OrderedDict()
_TILE_CACHE_MAX = 320

_HUE_LOCK = threading.Lock()
_HUE_CACHE: dict[tuple, list[float]] = {}

_GPU_LOCK = threading.Lock()
_GPU_CACHE: dict = {"ts": 0.0, "data": {"gpus": [], "error": None}}

_EVAL_LOCK = threading.Lock()
_EVAL_STATE: dict = {
    "running": False,
    "started_at": None,
    "finished_at": None,
    "exit_code": None,
    "cmd": None,
    "lines": [],
}


def safe_join(base: str, *parts: str) -> str | None:
    base_abs = os.path.abspath(base)
    target = os.path.abspath(os.path.join(base_abs, *parts))
    if target == base_abs or target.startswith(base_abs + os.sep):
        return target
    return None


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def run_short_name(name: str) -> str:
    m = re.match(r"^(\d+)-", name)
    return m.group(1) if m else name[:16]


def parse_image_kimg(fname: str) -> int | None:
    m = re.match(r"^fakes(\d+)\.png$", fname)
    return int(m.group(1)) if m else None


def summarize_opts(opts: dict) -> dict:
    ts = opts.get("training_set_kwargs") or {}
    loss = opts.get("loss_kwargs") or {}
    dk = opts.get("D_kwargs") or {}
    db = dk.get("block_kwargs") or {}
    gopt = opts.get("G_opt_kwargs") or {}
    dopt = opts.get("D_opt_kwargs") or {}
    aug_kw = opts.get("augment_kwargs") or {}

    ada_t = opts.get("ada_target")
    aug_p = opts.get("augment_p")
    aug_mode = "ada" if ada_t is not None else ("fixed" if aug_p is not None else "none")
    aug_ops = [k for k, v in aug_kw.items() if k != "class_name" and v]
    idx_file = ts.get("index_file")
    resume = opts.get("resume_pkl")

    return {
        "gamma": loss.get("r1_gamma"),
        "freezed": db.get("freeze_layers", 0),
        "glr": gopt.get("lr"),
        "dlr": dopt.get("lr"),
        "gpus": opts.get("num_gpus"),
        "batch": opts.get("batch_size"),
        "ema_kimg": opts.get("ema_kimg"),
        "aug_mode": aug_mode,
        "ada_target": ada_t,
        "augment_p": aug_p,
        "aug_ops": aug_ops,
        "resolution": ts.get("resolution") or 1024,
        "subset": os.path.basename(idx_file) if idx_file else "full",
        "index_file": idx_file,
        "resume": os.path.basename(resume) if resume else None,
        "resume_kimg": opts.get("resume_kimg"),
    }


def load_run_payload(run_dir: str) -> dict:
    name = os.path.basename(run_dir)
    opts_path = os.path.join(run_dir, "training_options.json")
    opts = json.load(open(opts_path)) if os.path.exists(opts_path) else {}
    summary = summarize_opts(opts)

    raw_stats = load_jsonl(os.path.join(run_dir, "stats.jsonl"))
    series_keys = sorted({
        k for row in raw_stats for k, v in row.items()
        if isinstance(v, dict) and "mean" in v
    })
    series: dict[str, list] = {k: [] for k in series_keys}
    timestamps: list[float | None] = []
    for row in raw_stats:
        timestamps.append(row.get("timestamp"))
        for k in series_keys:
            v = row.get(k)
            series[k].append(v["mean"] if isinstance(v, dict) and "mean" in v else None)

    metrics: dict[str, list[dict]] = {}
    for mp in sorted(glob.glob(os.path.join(run_dir, "metric-*.jsonl"))):
        for row in load_jsonl(mp):
            pkl = row.get("snapshot_pkl", "")
            m = re.search(r"network-snapshot-(\d+)\.pkl$", pkl)
            kimg = int(m.group(1)) if m else None
            for mk, mv in (row.get("results") or {}).items():
                if mv is not None:
                    metrics.setdefault(mk, []).append({
                        "kimg": kimg,
                        "value": float(mv),
                        "snapshot_pkl": pkl,
                        "timestamp": row.get("timestamp"),
                    })
    for mk in metrics:
        metrics[mk].sort(key=lambda x: (x["kimg"] if x["kimg"] is not None else -1, x["snapshot_pkl"]))

    dgap = sorted(
        load_jsonl(os.path.join(run_dir, "eval-d-gap.jsonl")),
        key=lambda r: (r.get("kimg", -1), r.get("snapshot_pkl", "")),
    )

    pkls = [os.path.basename(p) for p in sorted(glob.glob(os.path.join(run_dir, "network-snapshot-*.pkl")))]

    images = []
    reals_p = os.path.join(run_dir, "reals.png")
    if os.path.exists(reals_p):
        images.append({"name": "reals.png", "kind": "reals", "kimg": None, "mtime": os.path.getmtime(reals_p)})
    init_p = os.path.join(run_dir, "fakes_init.png")
    if os.path.exists(init_p):
        images.append({"name": "fakes_init.png", "kind": "init", "kimg": -1, "mtime": os.path.getmtime(init_p)})
    for fp in sorted(glob.glob(os.path.join(run_dir, "fakes0*.png"))):
        bn = os.path.basename(fp)
        images.append({"name": bn, "kind": "fakes", "kimg": parse_image_kimg(bn), "mtime": os.path.getmtime(fp)})

    last_ts = timestamps[-1] if timestamps else None
    age_sec = max(0.0, time.time() - last_ts) if last_ts else None

    return {
        "name": name,
        "short": run_short_name(name),
        "opts": summary,
        "series": series,
        "timestamps": timestamps,
        "metrics": metrics,
        "dgap": dgap,
        "pkls": pkls,
        "images": images,
        "last_ts": last_ts,
        "age_sec": age_sec,
    }


def list_groups() -> list[dict]:
    if not os.path.isdir(RUNS_ROOT):
        return []
    groups = []
    for entry in sorted(os.listdir(RUNS_ROOT)):
        gdir = os.path.join(RUNS_ROOT, entry)
        if not os.path.isdir(gdir):
            continue
        runs = [
            d for d in glob.glob(os.path.join(gdir, "*"))
            if os.path.isdir(d) and os.path.exists(os.path.join(d, "training_options.json"))
        ]
        if runs:
            groups.append({"name": entry, "count": len(runs)})
    groups.sort(key=lambda g: (0 if g["name"] == "ohx-color" else 1, g["name"]))
    return groups


def get_cached_image(path: str) -> Image.Image:
    mtime = os.path.getmtime(path)
    key = (path, mtime)
    with _IMG_LOCK:
        im = _IMG_CACHE.get(key)
        if im is not None:
            _IMG_CACHE.move_to_end(key)
            return im
    # Decode outside lock so concurrent requests don't stall on disk I/O
    loaded = Image.open(path)
    loaded.load()
    with _IMG_LOCK:
        _IMG_CACHE[key] = loaded
        _IMG_CACHE.move_to_end(key)
        while len(_IMG_CACHE) > _IMG_CACHE_MAX:
            _IMG_CACHE.popitem(last=False)
    return loaded


def get_tile_bytes(path: str, tile_size: int, idx: int, out_size: int, fmt: str) -> tuple[bytes, str]:
    mtime = os.path.getmtime(path)
    fmt = "png" if fmt == "png" else "webp"
    out_size = max(64, min(out_size, tile_size))
    key = (path, mtime, tile_size, idx, out_size, fmt)

    with _TILE_LOCK:
        cached = _TILE_CACHE.get(key)
        if cached is not None:
            _TILE_CACHE.move_to_end(key)
            return cached

    im = get_cached_image(path)
    cols = max(1, im.width // tile_size)
    rows = max(1, im.height // tile_size)
    total = cols * rows
    if idx < 0 or idx >= total:
        raise IndexError(f"tile idx {idx} out of range 0..{total - 1}")

    r, c = divmod(idx, cols)
    box = (c * tile_size, r * tile_size, (c + 1) * tile_size, (r + 1) * tile_size)
    tile = im.crop(box)
    if out_size < tile_size:
        tile = tile.resize((out_size, out_size), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    if fmt == "png":
        tile.save(buf, format="PNG", compress_level=3)
        ctype = "image/png"
    else:
        quality = 94 if out_size >= tile_size else 86
        tile.save(buf, format="WEBP", quality=quality, method=2)
        ctype = "image/webp"

    result = (buf.getvalue(), ctype)
    with _TILE_LOCK:
        _TILE_CACHE[key] = result
        _TILE_CACHE.move_to_end(key)
        while len(_TILE_CACHE) > _TILE_CACHE_MAX:
            _TILE_CACHE.popitem(last=False)
    return result


def tile_hue_hist(t: np.ndarray) -> np.ndarray:
    h, w, _ = t.shape
    if h == 1024 and w == 1024:
        rgb = t[:, 138:886].astype(np.float32).reshape(256, 4, 187, 4, 3).mean((1, 3)).reshape(-1, 3)
    else:
        step = max(1, h // 256)
        rgb = t[::step, ::step].astype(np.float32).reshape(-1, 3)
    luma = rgb @ np.float32([0.299, 0.587, 0.114])
    paper = np.median(rgb[luma >= np.percentile(luma, 80)], axis=0)
    wb = np.minimum(rgb * np.clip(paper.max() / np.maximum(paper, 1), 1, 2), 255)
    c = wb[(wb.max(1) - wb.min(1)) > 30]
    ang = np.arctan2(0.8660254 * (c[:, 1] - c[:, 2]), c[:, 0] - 0.5 * (c[:, 1] + c[:, 2]))
    return np.histogram(ang, bins=12, range=(-np.pi, np.pi))[0] / rgb.shape[0]


def grid_hue_cached(path: str, tile_size: int) -> list[float]:
    key = ("grid", path, os.path.getmtime(path), tile_size)
    with _HUE_LOCK:
        if key in _HUE_CACHE:
            return _HUE_CACHE[key]
    im = get_cached_image(path)
    arr = np.asarray(im.convert("RGB"))
    vals = np.mean(
        [
            tile_hue_hist(arr[r : r + tile_size, c : c + tile_size])
            for r in range(0, arr.shape[0] - tile_size + 1, tile_size)
            for c in range(0, arr.shape[1] - tile_size + 1, tile_size)
        ],
        axis=0,
    )
    out = [round(float(v) * 100.0, 3) for v in vals]
    with _HUE_LOCK:
        _HUE_CACHE[key] = out
    return out


def subset_hue_cached(index_file: str | None) -> list[float] | None:
    if not index_file or not os.path.exists(index_file) or not os.path.exists(STATS_WB):
        return None
    key = ("subset", index_file, os.path.getmtime(index_file))
    with _HUE_LOCK:
        if key in _HUE_CACHE:
            return _HUE_CACHE[key]
    stats = json.load(open(STATS_WB))["rows"]
    idxs = json.load(open(index_file))
    vals = np.array([stats[i][8:20] for i in idxs]).mean(0)
    out = [round(float(v) * 100.0, 3) for v in vals]
    with _HUE_LOCK:
        _HUE_CACHE[key] = out
    return out


def query_gpus() -> dict:
    now = time.time()
    with _GPU_LOCK:
        if now - _GPU_CACHE["ts"] < 2.0:
            return _GPU_CACHE["data"]
    data = []
    error = None
    try:
        p = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if p.returncode == 0:
            for line in p.stdout.strip().splitlines():
                parts = [s.strip() for s in line.split(",")]
                if len(parts) >= 6:
                    # Newer drivers report fractional temps ("73.40") and "[N/A]" on some fields.
                    def num(s):
                        try:
                            return round(float(s))
                        except ValueError:
                            return None
                    data.append({
                        "index": int(parts[0]),
                        "name": parts[1].replace("NVIDIA GeForce ", ""),
                        "mem_used": num(parts[2]),
                        "mem_total": num(parts[3]),
                        "util": num(parts[4]),
                        "temp": num(parts[5]),
                    })
        else:
            error = (p.stderr or p.stdout).strip().splitlines()[0] if (p.stderr or p.stdout).strip() else "nvidia-smi failed"
    except FileNotFoundError:
        error = "nvidia-smi not found"
    except Exception as e:
        error = str(e)
    result = {"gpus": data, "error": error}
    with _GPU_LOCK:
        _GPU_CACHE["ts"] = now
        _GPU_CACHE["data"] = result
    return result


def start_eval_job(run_dirs: list[str], gpu: str, force: bool) -> tuple[bool, str]:
    with _EVAL_LOCK:
        if _EVAL_STATE["running"]:
            return False, "An evaluation job is already running."
        cmd = [sys.executable, "-u", EVAL_SCRIPT, "--gpu", str(gpu)]
        if force:
            cmd.append("--force")
        cmd.extend(run_dirs)
        _EVAL_STATE.update({
            "running": True,
            "started_at": time.time(),
            "finished_at": None,
            "exit_code": None,
            "cmd": " ".join(cmd),
            "lines": [f"$ {' '.join(cmd)}"],
        })

    def _runner():
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                with _EVAL_LOCK:
                    _EVAL_STATE["lines"].append(line.rstrip("\n"))
                    if len(_EVAL_STATE["lines"]) > 300:
                        _EVAL_STATE["lines"] = _EVAL_STATE["lines"][-300:]
            rc = proc.wait()
            with _EVAL_LOCK:
                _EVAL_STATE["exit_code"] = rc
                _EVAL_STATE["finished_at"] = time.time()
                _EVAL_STATE["running"] = False
        except Exception as e:
            with _EVAL_LOCK:
                _EVAL_STATE["lines"].append(f"[error] {e}")
                _EVAL_STATE["exit_code"] = -1
                _EVAL_STATE["finished_at"] = time.time()
                _EVAL_STATE["running"] = False

    threading.Thread(target=_runner, daemon=True).start()
    return True, "started"


class DashboardHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Quiet normal polling/tile traffic; errors still show via log_error.
        pass

    def send_json(self, obj, status=HTTPStatus.OK):
        body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, data: bytes, ctype: str, cache_header: str = "no-cache"):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_header)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        qs = parse_qs(parsed.query)

        try:
            if path == "/api/groups":
                return self.send_json({"groups": list_groups()})

            if path == "/api/gpu":
                return self.send_json(query_gpus())

            if path == "/api/eval/status":
                with _EVAL_LOCK:
                    return self.send_json(dict(_EVAL_STATE))

            if path.startswith("/api/group/"):
                group = path[len("/api/group/"):].strip("/")
                gdir = safe_join(RUNS_ROOT, group)
                if not gdir or not os.path.isdir(gdir):
                    return self.send_json({"error": "group not found"}, HTTPStatus.NOT_FOUND)
                run_dirs = sorted(
                    d for d in glob.glob(os.path.join(gdir, "*"))
                    if os.path.isdir(d) and os.path.exists(os.path.join(d, "training_options.json"))
                )
                return self.send_json({
                    "group": group,
                    "runs": [load_run_payload(d) for d in run_dirs],
                    "server_time": time.time(),
                })

            if path.startswith("/api/hue/"):
                parts = path[len("/api/hue/"):].strip("/").split("/", 1)
                if len(parts) != 2:
                    return self.send_json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                rdir = safe_join(RUNS_ROOT, parts[0], parts[1])
                if not rdir or not os.path.isdir(rdir):
                    return self.send_json({"error": "run not found"}, HTTPStatus.NOT_FOUND)
                opts_p = os.path.join(rdir, "training_options.json")
                opts = json.load(open(opts_p)) if os.path.exists(opts_p) else {}
                ts = opts.get("training_set_kwargs") or {}
                tile_size = int(ts.get("resolution") or 1024)
                rows = []
                sub = subset_hue_cached(ts.get("index_file"))
                if sub is not None:
                    rows.append({"label": "subset", "bins": sub, "total": round(sum(sub), 2)})
                reals_p = os.path.join(rdir, "reals.png")
                if os.path.exists(reals_p):
                    bins = grid_hue_cached(reals_p, tile_size)
                    rows.append({"label": "reals", "bins": bins, "total": round(sum(bins), 2)})
                for fp in sorted(glob.glob(os.path.join(rdir, "fakes0*.png"))):
                    bn = os.path.basename(fp)
                    bins = grid_hue_cached(fp, tile_size)
                    rows.append({"label": bn[5:11], "file": bn, "bins": bins, "total": round(sum(bins), 2)})
                return self.send_json({"names": HUE_NAMES, "rows": rows})

            if path.startswith("/api/grid_info/"):
                parts = path[len("/api/grid_info/"):].strip("/").split("/", 2)
                if len(parts) != 3:
                    return self.send_json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                rdir = safe_join(RUNS_ROOT, parts[0], parts[1])
                fpath = safe_join(RUNS_ROOT, parts[0], parts[1], parts[2])
                if not rdir or not fpath or not os.path.isfile(fpath):
                    return self.send_json({"error": "image not found"}, HTTPStatus.NOT_FOUND)
                opts_p = os.path.join(rdir, "training_options.json")
                opts = json.load(open(opts_p)) if os.path.exists(opts_p) else {}
                tile_size = int((opts.get("training_set_kwargs") or {}).get("resolution") or 1024)
                with Image.open(fpath) as im:
                    w, h = im.size
                cols = max(1, w // tile_size)
                rows = max(1, h // tile_size)
                return self.send_json({
                    "width": w,
                    "height": h,
                    "tile_size": tile_size,
                    "cols": cols,
                    "rows": rows,
                    "count": cols * rows,
                    "mtime": os.path.getmtime(fpath),
                })

            if path.startswith("/api/tile/"):
                parts = path[len("/api/tile/"):].strip("/").split("/", 2)
                if len(parts) != 3:
                    return self.send_json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                rdir = safe_join(RUNS_ROOT, parts[0], parts[1])
                fpath = safe_join(RUNS_ROOT, parts[0], parts[1], parts[2])
                if not rdir or not fpath or not os.path.isfile(fpath):
                    return self.send_json({"error": "image not found"}, HTTPStatus.NOT_FOUND)
                opts_p = os.path.join(rdir, "training_options.json")
                opts = json.load(open(opts_p)) if os.path.exists(opts_p) else {}
                tile_size = int((opts.get("training_set_kwargs") or {}).get("resolution") or 1024)
                idx = int((qs.get("idx") or ["0"])[0])
                size = int((qs.get("size") or ["384"])[0])
                fmt = (qs.get("fmt") or ["webp"])[0]
                data, ctype = get_tile_bytes(fpath, tile_size, idx, size, fmt)
                return self.send_bytes(data, ctype, cache_header="public, max-age=3600")

            # Static UI files
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            fpath = safe_join(UI_ROOT, rel)
            if not fpath or not os.path.isfile(fpath):
                return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            ctype, _ = mimetypes.guess_type(fpath)
            if not ctype:
                ctype = "application/octet-stream"
            cache = "public, max-age=86400" if "/vendor/" in fpath else "no-cache"
            with open(fpath, "rb") as f:
                return self.send_bytes(f.read(), ctype, cache_header=cache)
        except Exception as e:
            self.send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            if path == "/api/eval/start":
                group = body.get("group", "")
                runs = body.get("runs") or []
                gpu = str(body.get("gpu", "1"))
                force = bool(body.get("force", False))
                run_dirs = []
                for rn in runs:
                    rd = safe_join(RUNS_ROOT, group, rn)
                    if rd and os.path.isdir(rd):
                        run_dirs.append(rd)
                if not run_dirs:
                    return self.send_json({"error": "no valid runs selected"}, HTTPStatus.BAD_REQUEST)
                ok, msg = start_eval_job(run_dirs, gpu, force)
                return self.send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)
            return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        except Exception as e:
            self.send_json({"error": str(e)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1; use 0.0.0.0 for Tailscale)")
    ap.add_argument("--port", type=int, default=6008, help="Port (default: 6008)")
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"StyleGAN Dashboard running at http://{args.host}:{args.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
        srv.server_close()


if __name__ == "__main__":
    main()
