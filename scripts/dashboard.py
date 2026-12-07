#!/usr/bin/env python3
"""Standalone web dashboard for StyleGAN runs.

Serves a dark-mode TensorBoard/W&B-style UI over stylegan3/runs/* with:
- Interactive multi-run ECharts scalars & hyperparam diff table
- D(train) vs D(near_unseen) vs D(fake) generalization view + GPU 1 eval runner
- Image gallery over cached snapshot tiles (tilecache.py) with full-res pan/zoom lightbox & A/B compare
- White-balanced huegrid palette breakdown
- Video tab: latent walks / training timelapses rendered by make_video.py into outputs/<group>/videos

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
import math
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
from PIL import Image

from tilecache import OUTPUTS_ROOT, ROOT, RUNS_ROOT, content_box, grid_tiles, safe_join, tile_path

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
UI_ROOT = os.path.join(SCRIPTS, "dashboard_ui")
STATS_WB = os.path.join(ROOT, "datasets", "subsets", "ohx_page_stats_wb.json")
EVAL_SCRIPT = os.path.join(SCRIPTS, "eval_d_gap.py")
VIDEO_SCRIPT = os.path.join(SCRIPTS, "make_video.py")

HUE_NAMES = [
    "cyan-", "azure", "blue", "violet", "magenta", "rose",
    "red", "orange", "yellow", "chart", "green", "spring",
]

# Thread-safe caches
_TILE_LOCK = threading.Lock()
_TILE_CACHE: OrderedDict[tuple, tuple[bytes, str]] = OrderedDict()
_TILE_CACHE_MAX = 320

_HUE_LOCK = threading.Lock()
_HUE_CACHE: dict[tuple, list[float]] = {}

_CLASSES_CACHE: dict[tuple, list[str] | None] = {}

_GPU_LOCK = threading.Lock()
_GPU_CACHE: dict = {"ts": 0.0, "data": {"gpus": [], "error": None}}

PROGRESS_RE = re.compile(r"^progress (\d+)/(\d+)$")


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


def dataset_classes(path: str | None) -> list[str] | None:
    """Class names from a dataset.json, or one inside a dataset ("classes", else 0..N-1), cached by mtime; None if unlabeled or unreadable."""
    try:
        key = (path, os.path.getmtime(path))
    except (OSError, TypeError):
        return None
    if key not in _CLASSES_CACHE:
        try:
            if path.endswith(".json"):
                with open(path) as f:
                    data = json.load(f)
            elif os.path.isdir(path):
                with open(os.path.join(path, "dataset.json")) as f:
                    data = json.load(f)
            else:
                with zipfile.ZipFile(path) as z:
                    data = json.loads(z.read("dataset.json"))
            names = data.get("classes")
            if not names and data.get("labels"):
                labels = [lab for _, lab in data["labels"]]
                n = len(labels[0]) if isinstance(labels[0], list) else max(labels) + 1
                names = [str(i) for i in range(n)]
            _CLASSES_CACHE[key] = names or None
        except (OSError, KeyError, ValueError, zipfile.BadZipFile):
            _CLASSES_CACHE[key] = None
    return _CLASSES_CACHE[key]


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
        "total_kimg": opts.get("total_kimg"),
        "kimg_per_tick": opts.get("kimg_per_tick"),
        "snapshot_ticks": opts.get("network_snapshot_ticks"),
        "image_snapshot_ticks": opts.get("image_snapshot_ticks"),
        "classes": dataset_classes(ts.get("label_file") or ts.get("path")) if ts.get("use_labels") else None,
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
            m = v["mean"] if isinstance(v, dict) and "mean" in v else None
            # Browsers reject NaN/Infinity in JSON; non-finite last values are reported in "nonfinite".
            series[k].append(m if m is None or math.isfinite(m) else None)
    nonfinite = sorted(
        k for k, v in (raw_stats[-1] if raw_stats else {}).items()
        if isinstance(v, dict) and isinstance(v.get("mean"), float) and not math.isfinite(v["mean"])
    )

    metrics: dict[str, list[dict]] = {}
    for mp in sorted(glob.glob(os.path.join(run_dir, "metric-*.jsonl"))):
        for row in load_jsonl(mp):
            pkl = row.get("snapshot_pkl", "")
            m = re.search(r"network-snapshot-(\d+)\.pkl$", pkl)
            kimg = int(m.group(1)) if m else None
            for mk, mv in (row.get("results") or {}).items():
                if mv is not None and math.isfinite(mv):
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

    pkl_paths = sorted(glob.glob(os.path.join(run_dir, "network-snapshot-*.pkl")))
    pkls = [os.path.basename(p) for p in pkl_paths]

    images = []
    reals_p = os.path.join(run_dir, "reals.png")
    if os.path.exists(reals_p):
        images.append({"name": "reals.png", "kind": "reals", "kimg": None, "mtime": os.path.getmtime(reals_p)})
    init_p = os.path.join(run_dir, "fakes_init.png")
    if os.path.exists(init_p):
        images.append({"name": "fakes_init.png", "kind": "init", "kimg": -1, "mtime": os.path.getmtime(init_p)})
    fakes_paths = sorted(glob.glob(os.path.join(run_dir, "fakes0*.png")))
    for fp in fakes_paths:
        bn = os.path.basename(fp)
        images.append({"name": bn, "kind": "fakes", "kimg": parse_image_kimg(bn), "mtime": os.path.getmtime(fp)})

    # Parent run within this group, so the Video tab can follow a resume lineage.
    resume_pkl = opts.get("resume_pkl")
    parent = os.path.dirname(os.path.abspath(resume_pkl)) if resume_pkl else None
    summary["resume_run"] = (
        os.path.basename(parent) if parent and os.path.dirname(parent) == os.path.dirname(run_dir) else None
    )

    last_ts = timestamps[-1] if timestamps else None
    age_sec = max(0.0, time.time() - last_ts) if last_ts else None

    return {
        "name": name,
        "short": run_short_name(name),
        "opts": summary,
        "series": series,
        "nonfinite": nonfinite,
        "timestamps": timestamps,
        "metrics": metrics,
        "dgap": dgap,
        "pkls": pkls,
        "images": images,
        "last_ts": last_ts,
        "age_sec": age_sec,
        # Latest file sizes, for projecting the disk the rest of the run needs.
        "pkl_bytes": os.path.getsize(pkl_paths[-1]) if pkl_paths else None,
        "fakes_bytes": os.path.getsize(fakes_paths[-1]) if fakes_paths else None,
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
            last = max(os.path.getmtime(p) for d in runs for p in (d, os.path.join(d, "log.txt")) if os.path.exists(p))
            groups.append({"name": entry, "count": len(runs), "mtime": last})
    return groups


def training_alive(gdir: str) -> bool | None:
    """Whether a train.py process has --outdir set to this group; None where /proc is unavailable."""
    if not os.path.isdir("/proc"):
        return None
    target = os.path.realpath(gdir)
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                argv = f.read().decode(errors="replace").split("\0")
            if not any(os.path.basename(a) == "train.py" for a in argv):
                continue
            outdir = None
            for i, a in enumerate(argv):
                if a.startswith("--outdir="):
                    outdir = a[len("--outdir="):]
                elif a == "--outdir" and i + 1 < len(argv):
                    outdir = argv[i + 1]
            if outdir and os.path.realpath(os.path.join(os.readlink(f"/proc/{pid}/cwd"), outdir)) == target:
                return True
        except OSError:
            continue
    return False


def get_tile_bytes(meta: dict, idx: int, out_size: int) -> tuple[bytes, str]:
    """Native size: the cached lossless tile as-is. Smaller: a resized lossy WebP (memory LRU)."""
    path = tile_path(meta, idx)
    if out_size >= meta["tile_size"]:
        with open(path, "rb") as f:
            return f.read(), "image/webp"
    out_size = max(64, out_size)
    key = (path, meta["src_mtime"], out_size)
    with _TILE_LOCK:
        cached = _TILE_CACHE.get(key)
        if cached is not None:
            _TILE_CACHE.move_to_end(key)
            return cached

    with Image.open(path) as tile:
        small = tile.convert("RGB").resize((out_size, out_size), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    small.save(buf, format="WEBP", quality=86, method=2)
    result = (buf.getvalue(), "image/webp")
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


def grid_hue_cached(group: str, run: str, fname: str) -> list[float]:
    meta = grid_tiles(group, run, fname)
    key = ("grid", meta["dir"], meta["src_mtime"])
    with _HUE_LOCK:
        if key in _HUE_CACHE:
            return _HUE_CACHE[key]
    hists = []
    for i in range(meta["count"]):
        with Image.open(tile_path(meta, i)) as im:
            hists.append(tile_hue_hist(np.asarray(im.convert("RGB"))))
    out = [round(float(v) * 100.0, 3) for v in np.mean(hists, axis=0)]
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


class Job:
    """One background subprocess at a time, with a rolling log tail and parsed progress."""

    def __init__(self):
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.state: dict = {
            "running": False, "started_at": None, "finished_at": None, "exit_code": None,
            "cmd": None, "lines": [], "progress": None, "cancelled": False,
        }

    def status(self) -> dict:
        with self.lock:
            return {**self.state, "lines": list(self.state["lines"])}

    def start(self, cmd: list[str]) -> tuple[bool, str]:
        with self.lock:
            if self.state["running"]:
                return False, "A job is already running."
            try:
                self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            except OSError as e:
                return False, str(e)
            shown = " ".join(os.path.basename(c) if os.path.isabs(c) else c for c in cmd)
            self.state.update({
                "running": True, "started_at": time.time(), "finished_at": None, "exit_code": None,
                "cmd": " ".join(cmd), "lines": [f"$ {shown}"], "progress": None, "cancelled": False,
            })
            proc = self.proc
        threading.Thread(target=self._pump, args=(proc,), daemon=True).start()
        return True, "started"

    def _pump(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            m = PROGRESS_RE.match(line)
            with self.lock:
                if m:
                    self.state["progress"] = [int(m.group(1)), int(m.group(2))]
                else:
                    self.state["lines"] = (self.state["lines"] + [line])[-300:]
        rc = proc.wait()
        with self.lock:
            self.state.update({"running": False, "exit_code": rc, "finished_at": time.time()})

    def cancel(self) -> bool:
        with self.lock:
            if not self.state["running"] or self.proc is None:
                return False
            self.proc.terminate()
            self.state["cancelled"] = True
            self.state["lines"].append("[cancel requested]")
            return True


EVAL_JOB = Job()
VIDEO_JOB = Job()

VIDEO_COMMON = {"tile_size": int, "fps": float, "crf": int, "label": bool, "crop_bars": bool}
VIDEO_PARAMS = {
    "walk": {
        "seeds": str, "grid": str, "path": str, "interp": str, "space": str, "sec_per_key": float,
        "loop_sec": float, "psi": float, "trunc_cutoff": int, "noise": str, "shuffle_seed": int, "gpu": str,
        "cls": int,
    },
    "timelapse": {"tiles": str, "cols": int, "hold": int, "xfade": int, "end_hold": float},
}


def video_command(body: dict) -> list[str]:
    """Validate a Video-tab request and turn it into a make_video.py argv (raises ValueError)."""
    mode = body.get("mode")
    group = str(body.get("group", ""))
    if mode not in VIDEO_PARAMS:
        raise ValueError("unknown mode")
    gdir = safe_join(RUNS_ROOT, group)
    if not gdir or not os.path.isdir(gdir):
        raise ValueError("group not found")
    cmd = [sys.executable, "-u", "-W", "ignore", VIDEO_SCRIPT, mode, group]
    if mode == "walk":
        snaps = body.get("snaps") or []
        if not snaps:
            raise ValueError("pick at least one snapshot")
        for spec in snaps:
            run, _, pkl = str(spec).partition("/")
            p = safe_join(RUNS_ROOT, group, run, pkl)
            if not p or not pkl.endswith(".pkl") or not os.path.isfile(p):
                raise ValueError(f"snapshot not found: {spec}")
            cmd += ["--snap", f"{run}/{pkl}"]
    else:
        runs = body.get("runs") or []
        if not runs:
            raise ValueError("pick at least one run")
        for run in runs:
            rd = safe_join(RUNS_ROOT, group, str(run))
            if not rd or not os.path.isdir(rd):
                raise ValueError(f"run not found: {run}")
            cmd.append(str(run))
    params = body.get("params") or {}
    for key, typ in {**VIDEO_COMMON, **VIDEO_PARAMS[mode]}.items():
        v = params.get(key)
        if v is None or v == "":
            continue
        flag = "--" + key.replace("_", "-")
        if typ is bool:
            cmd.append(flag if v else f"--no-{key.replace('_', '-')}")
        else:
            cmd += [flag, str(typ(v))]
    return cmd


def videos_dir(group: str) -> str | None:
    return safe_join(OUTPUTS_ROOT, group, "videos")


def list_videos(group: str) -> list[dict]:
    vdir = videos_dir(group)
    if not vdir or not os.path.isdir(vdir):
        return []
    out = []
    for p in glob.glob(os.path.join(vdir, "*.mp4")):
        name = os.path.basename(p)
        meta = None
        try:
            with open(p[:-4] + ".json") as f:
                meta = json.load(f)
        except (OSError, ValueError):
            pass
        st = os.stat(p)
        out.append({"name": name, "size": st.st_size, "mtime": st.st_mtime, "meta": meta})
    out.sort(key=lambda v: v["mtime"], reverse=True)
    return out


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

    def send_file_range(self, fpath: str, ctype: str):
        """Stream a file, honouring a single `Range: bytes=` request (browsers need it to seek video)."""
        size = os.path.getsize(fpath)
        start, end = 0, size - 1
        status = HTTPStatus.OK
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", (self.headers.get("Range") or "").strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            if start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            status = HTTPStatus.PARTIAL_CONTENT
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with open(fpath, "rb") as f:
            f.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = f.read(min(1 << 20, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def grid_path_parts(self, path: str, prefix: str) -> tuple[str, str, str] | None:
        parts = path[len(prefix):].strip("/").split("/", 2)
        return (parts[0], parts[1], parts[2]) if len(parts) == 3 else None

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
                return self.send_json(EVAL_JOB.status())

            if path == "/api/video/status":
                return self.send_json(VIDEO_JOB.status())

            if path.startswith("/api/videos/"):
                return self.send_json({"videos": list_videos(path[len("/api/videos/"):].strip("/"))})

            if path.startswith("/outputs/"):
                rel = path[len("/outputs/"):].strip("/").split("/")
                fpath = safe_join(OUTPUTS_ROOT, *rel)
                if len(rel) != 3 or rel[1] != "videos" or not rel[2].endswith(".mp4") or not fpath or not os.path.isfile(fpath):
                    return self.send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return self.send_file_range(fpath, "video/mp4")

            if path.startswith("/api/group/"):
                group = path[len("/api/group/"):].strip("/")
                gdir = safe_join(RUNS_ROOT, group)
                if not gdir or not os.path.isdir(gdir):
                    return self.send_json({"error": "group not found"}, HTTPStatus.NOT_FOUND)
                run_dirs = sorted(
                    d for d in glob.glob(os.path.join(gdir, "*"))
                    if os.path.isdir(d) and os.path.exists(os.path.join(d, "training_options.json"))
                )
                disk = shutil.disk_usage(gdir)
                return self.send_json({
                    "group": group,
                    "runs": [load_run_payload(d) for d in run_dirs],
                    "server_time": time.time(),
                    "disk": {"free": disk.free, "total": disk.total},
                    "train_alive": training_alive(gdir),
                })

            if path.startswith("/api/hue/"):
                parts = path[len("/api/hue/"):].strip("/").split("/", 1)
                if len(parts) != 2:
                    return self.send_json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                group, run = parts
                rdir = safe_join(RUNS_ROOT, group, run)
                if not rdir or not os.path.isdir(rdir):
                    return self.send_json({"error": "run not found"}, HTTPStatus.NOT_FOUND)
                opts_p = os.path.join(rdir, "training_options.json")
                opts = json.load(open(opts_p)) if os.path.exists(opts_p) else {}
                ts = opts.get("training_set_kwargs") or {}
                rows = []
                sub = subset_hue_cached(ts.get("index_file"))
                if sub is not None:
                    rows.append({"label": "subset", "bins": sub, "total": round(sum(sub), 2)})
                if os.path.exists(os.path.join(rdir, "reals.png")):
                    bins = grid_hue_cached(group, run, "reals.png")
                    rows.append({"label": "reals", "bins": bins, "total": round(sum(bins), 2)})
                for fp in sorted(glob.glob(os.path.join(rdir, "fakes0*.png"))):
                    bn = os.path.basename(fp)
                    bins = grid_hue_cached(group, run, bn)
                    rows.append({"label": bn[5:11], "file": bn, "bins": bins, "total": round(sum(bins), 2)})
                return self.send_json({"names": HUE_NAMES, "rows": rows})

            if path.startswith("/api/grid_info/"):
                parts = self.grid_path_parts(path, "/api/grid_info/")
                if not parts:
                    return self.send_json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                meta = grid_tiles(*parts)
                info = {k: meta[k] for k in ("width", "height", "tile_size", "cols", "rows", "count")}
                info["mtime"] = meta["src_mtime"]
                if qs.get("box"):
                    info["content_box"] = content_box(meta)
                return self.send_json(info)

            if path.startswith("/api/tile/"):
                parts = self.grid_path_parts(path, "/api/tile/")
                if not parts:
                    return self.send_json({"error": "bad path"}, HTTPStatus.BAD_REQUEST)
                meta = grid_tiles(*parts)
                idx = int((qs.get("idx") or ["0"])[0])
                size = int((qs.get("size") or ["384"])[0])
                data, ctype = get_tile_bytes(meta, idx, size)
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
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (FileNotFoundError, IndexError) as e:
            self.send_json({"error": str(e)}, HTTPStatus.NOT_FOUND)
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
                cmd = [sys.executable, "-u", EVAL_SCRIPT, "--gpu", gpu] + (["--force"] if force else []) + run_dirs
                ok, msg = EVAL_JOB.start(cmd)
                return self.send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)

            if path == "/api/video/start":
                try:
                    cmd = video_command(body)
                except ValueError as e:
                    return self.send_json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
                ok, msg = VIDEO_JOB.start(cmd)
                return self.send_json({"ok": ok, "message": msg}, HTTPStatus.OK if ok else HTTPStatus.CONFLICT)

            if path == "/api/video/cancel":
                return self.send_json({"ok": VIDEO_JOB.cancel()})

            if path == "/api/videos/delete":
                name = str(body.get("name", ""))
                vdir = videos_dir(str(body.get("group", "")))
                fpath = safe_join(vdir, name) if vdir and re.fullmatch(r"[\w.-]+\.mp4", name) else None
                if not fpath or not os.path.isfile(fpath):
                    return self.send_json({"error": "video not found"}, HTTPStatus.NOT_FOUND)
                os.remove(fpath)
                if os.path.exists(fpath[:-4] + ".json"):
                    os.remove(fpath[:-4] + ".json")
                return self.send_json({"ok": True})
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
