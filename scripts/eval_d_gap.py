#!/usr/bin/env python3
"""Evaluate D(train) vs D(near_unseen) vs D(fake_G) on StyleGAN snapshots.

Appends results to <run_dir>/eval-d-gap.jsonl (skipping snapshots already recorded
unless --force is passed). Defaults to GPU 1 so training on GPU 0 is undisturbed.

Usage:
  scripts/eval_d_gap.py stylegan3/runs/ohx-color/00004-*
  scripts/eval_d_gap.py stylegan3/runs/ohx-color/00004-*/network-snapshot-001060.pkl
"""

import argparse
import glob
import io
import json
import os
import pickle
import re
import sys
import time
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATS_PATH = os.path.join(ROOT, 'datasets/subsets/ohx_page_stats_wb.json')
COLOR_ALL_PATH = os.path.join(ROOT, 'datasets/subsets/ohx-color-weighted.json')
BW_PATH = os.path.join(ROOT, 'datasets/subsets/ohx-bw.json')


def parse_kimg(pkl_name: str) -> int:
    m = re.search(r'network-snapshot-(\d+)\.pkl$', pkl_name)
    return int(m.group(1)) if m else -1


def build_near_unseen_indices() -> list[int]:
    stats = json.load(open(STATS_PATH))['rows']
    color = set(json.load(open(COLOR_ALL_PATH)))
    bw = set(json.load(open(BW_PATH)))
    a = np.array([r[1:] for r in stats], dtype=np.float64)
    c30, hue = a[:, 3], a[:, 7:]
    n_hues = (hue >= 0.002).sum(1)
    return [i for i in range(len(stats)) if i not in color and i not in bw and c30[i] >= 0.05 and n_hues[i] >= 3]


def load_zip_images(zip_path: str, indices: list[int]) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as z:
        fnames = sorted(n for n in z.namelist() if n.lower().endswith('.png'))
        imgs = []
        for idx in indices:
            im = Image.open(io.BytesIO(z.read(fnames[idx]))).convert('RGB')
            arr = np.asarray(im, dtype=np.uint8).transpose(2, 0, 1)  # CHW
            imgs.append(arr)
    return np.stack(imgs, axis=0)


def summarize(logits: np.ndarray) -> dict:
    return {
        'mean': float(logits.mean()),
        'std': float(logits.std()),
        'sign': float(np.sign(logits).mean()),
    }


def score_real(D, augment_pipe, imgs_u8: np.ndarray, batch: int, device, use_aug: bool) -> np.ndarray:
    import torch

    out = []
    c = torch.zeros((batch, 0), device=device)
    with torch.no_grad():
        for i in range(0, len(imgs_u8), batch):
            x = torch.from_numpy(imgs_u8[i : i + batch]).to(device=device, dtype=torch.float32)
            x = x / 127.5 - 1.0
            if use_aug and augment_pipe is not None:
                x = augment_pipe(x)
            cb = c[: x.shape[0]]
            logits = D(x, cb).squeeze(-1)
            out.append(logits.cpu().numpy())
    return np.concatenate(out, axis=0)


def score_fake(G_ema, D, augment_pipe, n: int, batch: int, seed: int, device, use_aug: bool) -> np.ndarray:
    import torch

    rng = torch.Generator(device=device).manual_seed(seed)
    c = torch.zeros((batch, 0), device=device)
    out = []
    with torch.no_grad():
        for i in range(0, n, batch):
            bs = min(batch, n - i)
            z = torch.randn((bs, G_ema.z_dim), generator=rng, device=device)
            cb = c[:bs]
            x = G_ema(z, cb)
            if use_aug and augment_pipe is not None:
                x = augment_pipe(x)
            logits = D(x, cb).squeeze(-1)
            out.append(logits.cpu().numpy())
    return np.concatenate(out, axis=0)


def eval_snapshot(pkl_path: str, n: int, batch: int, seed: int, device, cache: dict) -> dict:
    import torch

    run_dir = os.path.dirname(pkl_path)
    opts_path = os.path.join(run_dir, 'training_options.json')
    opts = json.load(open(opts_path)) if os.path.exists(opts_path) else {}

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    D = data['D'].eval().requires_grad_(False).to(device)
    G_ema = data['G_ema'].eval().requires_grad_(False).to(device)
    aug = data.get('augment_pipe')
    aug_p = None
    if aug is not None:
        aug = aug.eval().requires_grad_(False).to(device)
        aug_p = float(aug.p.item()) if hasattr(aug, 'p') else None

    ts_kwargs = opts.get('training_set_kwargs') or data.get('training_set_kwargs') or {}
    zip_path = ts_kwargs.get('path')
    index_file = ts_kwargs.get('index_file')

    rng = np.random.default_rng(seed)

    if index_file and os.path.exists(index_file):
        train_pool = sorted(set(json.load(open(index_file))))
    else:
        with zipfile.ZipFile(zip_path) as z:
            n_total = sum(1 for name in z.namelist() if name.lower().endswith('.png'))
        train_pool = list(range(n_total))

    train_key = (zip_path, index_file, n, seed)
    if train_key not in cache:
        train_idx = rng.choice(train_pool, size=min(n, len(train_pool)), replace=False).tolist()
        cache[train_key] = load_zip_images(zip_path, train_idx)
    train_imgs = cache[train_key]

    near_imgs = None
    if index_file and os.path.exists(STATS_PATH):
        near_key = (zip_path, 'near_unseen', n, seed)
        if near_key not in cache:
            near_pool = build_near_unseen_indices()
            near_idx = np.random.default_rng(seed + 1).choice(near_pool, size=min(n, len(near_pool)), replace=False).tolist()
            cache[near_key] = load_zip_images(zip_path, near_idx)
        near_imgs = cache[near_key]

    def run_mode(use_aug: bool) -> dict:
        tr = summarize(score_real(D, aug, train_imgs, batch, device, use_aug))
        fk = summarize(score_fake(G_ema, D, aug, n, batch, seed + 2, device, use_aug))
        res = {'train': tr, 'fake': fk, 'gap_train_fake': tr['mean'] - fk['mean']}
        if near_imgs is not None:
            nu = summarize(score_real(D, aug, near_imgs, batch, device, use_aug))
            res['near_unseen'] = nu
            res['gap_train_unseen'] = tr['mean'] - nu['mean']
        return res

    noaug = run_mode(False)
    with_aug = run_mode(True) if aug is not None else None

    del D, G_ema, aug, data
    torch.cuda.empty_cache()

    return {
        'snapshot_pkl': os.path.basename(pkl_path),
        'kimg': parse_kimg(os.path.basename(pkl_path)),
        'augment_p': aug_p,
        'n': n,
        'seed': seed,
        'noaug': noaug,
        'aug': with_aug,
        'timestamp': time.time(),
    }


def collect_targets(paths: list[str]) -> list[tuple[str, list[str]]]:
    by_run: dict[str, list[str]] = {}
    for p in paths:
        p = os.path.abspath(p)
        if os.path.isdir(p):
            pkls = sorted(glob.glob(os.path.join(p, 'network-snapshot-*.pkl')))
            by_run.setdefault(p, []).extend(pkls)
        elif os.path.isfile(p) and p.endswith('.pkl'):
            by_run.setdefault(os.path.dirname(p), []).append(p)
    return [(r, sorted(set(v))) for r, v in sorted(by_run.items())]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths', nargs='+', help='Run directories and/or snapshot .pkl files')
    ap.add_argument('--gpu', default='1', help='CUDA_VISIBLE_DEVICES value (default: 1)')
    ap.add_argument('--n', type=int, default=128, help='Images per split (default: 128)')
    ap.add_argument('--batch', type=int, default=8, help='Batch size, multiple of 4 (default: 8)')
    ap.add_argument('--seed', type=int, default=0, help='Sampling seed (default: 0)')
    ap.add_argument('--force', action='store_true', help='Re-evaluate already recorded snapshots')
    args = ap.parse_args()

    if args.gpu is not None and args.gpu != '':
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    sys.path.insert(0, os.path.join(ROOT, 'stylegan3'))
    import torch

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cache: dict = {}

    for run_dir, pkls in collect_targets(args.paths):
        out_path = os.path.join(run_dir, 'eval-d-gap.jsonl')
        existing: dict[str, dict] = {}
        if os.path.exists(out_path) and not args.force:
            with open(out_path) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        existing[rec['snapshot_pkl']] = rec

        todo = [p for p in pkls if args.force or os.path.basename(p) not in existing]
        if not todo:
            print(f'[skip] {os.path.basename(run_dir)}: all {len(pkls)} snapshots already evaluated', flush=True)
            continue

        if args.force and os.path.exists(out_path):
            existing = {}

        for pkl in todo:
            t0 = time.time()
            rec = eval_snapshot(pkl, args.n, args.batch, args.seed, device, cache)
            existing[rec['snapshot_pkl']] = rec
            rows = sorted(existing.values(), key=lambda r: (r['kimg'], r['snapshot_pkl']))
            with open(out_path, 'w') as f:
                for r in rows:
                    f.write(json.dumps(r) + '\n')
            nu = rec['noaug'].get('near_unseen')
            nu_str = f" near={nu['mean']:+.2f}({nu['sign']:.2f}) gap={rec['noaug']['gap_train_unseen']:+.2f}" if nu else ''
            print(
                f"[ok] {os.path.basename(run_dir)}/{rec['snapshot_pkl']} ({time.time() - t0:.1f}s) "
                f"noaug: train={rec['noaug']['train']['mean']:+.2f}({rec['noaug']['train']['sign']:.2f})"
                f"{nu_str} fake={rec['noaug']['fake']['mean']:+.2f}",
                flush=True,
            )


if __name__ == '__main__':
    main()
