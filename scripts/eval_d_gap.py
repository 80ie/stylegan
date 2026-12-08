#!/usr/bin/env python3
"""Evaluate D(train) vs D(held-out) vs D(fake_G) on StyleGAN snapshots.

Train pages are drawn from the run's --index-file, held-out pages from <prefix>-heldout.json beside it (as written
by pack_mags_dataset.py for <prefix>-weighted.json). Conditional runs score reals with their dataset.json labels and
fakes with the train sample's labels. r_v = (train - heldout) / (train - fake) is the ADA paper's overfitting measure.

Appends results to <run_dir>/eval-d-gap.jsonl (skipping snapshots already recorded
unless --force is passed). Defaults to GPU 1.

Usage:
  scripts/eval_d_gap.py stylegan3/runs/mags-color/00000-*
  scripts/eval_d_gap.py stylegan3/runs/ohx-color/00004-*/network-snapshot-001060.pkl
"""

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_kimg(pkl_name: str) -> int:
    m = re.search(r'network-snapshot-(\d+)\.pkl$', pkl_name)
    return int(m.group(1)) if m else -1


def heldout_path(index_file: str | None) -> str | None:
    if not index_file:
        return None
    path = re.sub(r'-weighted[^/]*\.json$', '-heldout.json', index_file)
    return path if path != index_file and os.path.exists(path) else None


def load_split(dataset, pool: list[int], n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    idx = np.random.default_rng(seed).choice(pool, size=min(n, len(pool)), replace=False)
    imgs, labels = zip(*(dataset[i] for i in idx))
    return np.stack(imgs), np.stack(labels)


def summarize(logits: np.ndarray) -> dict:
    return {
        'mean': float(logits.mean()),
        'std': float(logits.std()),
        'sign': float(np.sign(logits).mean()),
    }


def score_real(D, augment_pipe, imgs_u8: np.ndarray, labels: np.ndarray, batch: int, device, use_aug: bool) -> np.ndarray:
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), batch):
            x = torch.from_numpy(imgs_u8[i : i + batch]).to(device=device, dtype=torch.float32) / 127.5 - 1.0
            c = torch.from_numpy(labels[i : i + batch]).to(device)
            if use_aug and augment_pipe is not None:
                x = augment_pipe(x)
            out.append(D(x, c).squeeze(-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def score_fake(G_ema, D, augment_pipe, labels: np.ndarray, batch: int, seed: int, device, use_aug: bool) -> np.ndarray:
    import torch

    rng = torch.Generator(device=device).manual_seed(seed)
    out = []
    with torch.no_grad():
        for i in range(0, len(labels), batch):
            c = torch.from_numpy(labels[i : i + batch]).to(device)
            z = torch.randn((c.shape[0], G_ema.z_dim), generator=rng, device=device)
            x = G_ema(z, c)
            if use_aug and augment_pipe is not None:
                x = augment_pipe(x)
            out.append(D(x, c).squeeze(-1).cpu().numpy())
    return np.concatenate(out, axis=0)


def eval_snapshot(pkl_path: str, n: int, batch: int, seed: int, device, cache: dict) -> dict:
    import torch
    from training.dataset import ImageFolderDataset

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
    held_file = heldout_path(index_file)
    use_labels = D.c_dim > 0

    key = (zip_path, index_file, ts_kwargs.get('label_file'), n, seed, use_labels)
    if key not in cache:
        dataset = ImageFolderDataset(zip_path, use_labels=use_labels, label_file=ts_kwargs.get('label_file'))
        train_pool = sorted(set(json.load(open(index_file)))) if index_file else list(range(len(dataset)))
        train = load_split(dataset, train_pool, n, seed)
        held = load_split(dataset, json.load(open(held_file)), n, seed + 1) if held_file else None
        cache[key] = train, held
    (train_imgs, train_labels), held = cache[key]

    def run_mode(use_aug: bool) -> dict:
        tr = summarize(score_real(D, aug, train_imgs, train_labels, batch, device, use_aug))
        fk = summarize(score_fake(G_ema, D, aug, train_labels, batch, seed + 2, device, use_aug))
        res = {'train': tr, 'fake': fk, 'gap_train_fake': tr['mean'] - fk['mean']}
        if held is not None:
            nu = summarize(score_real(D, aug, *held, batch, device, use_aug))
            res['near_unseen'] = nu
            res['gap_train_unseen'] = tr['mean'] - nu['mean']
            res['r_v'] = res['gap_train_unseen'] / res['gap_train_fake']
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
        'heldout_file': held_file,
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+', help='Run directories and/or snapshot .pkl files')
    ap.add_argument('--gpu', default='1', help='CUDA_VISIBLE_DEVICES value (default: 1)')
    ap.add_argument('--n', type=int, default=128, help='Images per split (default: 128)')
    ap.add_argument('--batch', type=int, default=4, help='Batch size, multiple of 4 (default: 4)')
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
        if os.path.exists(out_path):
            with open(out_path) as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        existing[rec['snapshot_pkl']] = rec

        todo = [p for p in pkls if args.force or os.path.basename(p) not in existing]
        if not todo:
            print(f'[skip] {os.path.basename(run_dir)}: all {len(pkls)} snapshots already evaluated', flush=True)
            continue

        for pkl in todo:
            t0 = time.time()
            try:
                rec = eval_snapshot(pkl, args.n, args.batch, args.seed, device, cache)
            except (torch.OutOfMemoryError, RuntimeError) as e:
                if 'out of memory' not in str(e) and 'ALLOC_FAILED' not in str(e):
                    raise
                free = torch.cuda.mem_get_info()[0] / 2**30
                sys.exit(f'[error] GPU {args.gpu} ran out of memory ({free:.1f} GB free). Is training using it? Pick another GPU.')
            existing[rec['snapshot_pkl']] = rec
            rows = sorted(existing.values(), key=lambda r: (r['kimg'], r['snapshot_pkl']))
            with open(out_path, 'w') as f:
                for r in rows:
                    f.write(json.dumps(r) + '\n')
            m = rec['noaug']
            nu = m.get('near_unseen')
            nu_str = f" heldout={nu['mean']:+.2f}({nu['sign']:.2f}) gap={m['gap_train_unseen']:+.2f} r_v={m['r_v']:.3f}" if nu else ''
            print(
                f"[ok] {os.path.basename(run_dir)}/{rec['snapshot_pkl']} ({time.time() - t0:.1f}s) "
                f"noaug: train={m['train']['mean']:+.2f}({m['train']['sign']:.2f})"
                f"{nu_str} fake={m['fake']['mean']:+.2f}",
                flush=True,
            )


if __name__ == '__main__':
    main()
