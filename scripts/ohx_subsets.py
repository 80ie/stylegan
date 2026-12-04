#!/usr/bin/env python3
"""Build Oh!X page-subset index files for train.py --index-file.

Scans every page once (cached in --stats), white-balancing each page to its own
paper colour so yellowed newsprint reads as neutral. Indices are positions in
the dataset's sorted PNG list, i.e. ImageFolderDataset._image_fnames.
"""

import argparse
import io
import json
import os
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGE_X0, PAGE_X1 = 138, 886
HUE_BINS = 12
FIELDS = ['fname', 'paper_r', 'paper_g', 'paper_b', 'frac_c30', 'frac_c60', 'color_div', 'frac_paper'] + \
         [f'hue{i:02d}' for i in range(HUE_BINS)]

_zip = None


def _init(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def page_stats(fname):
    return [fname, *page_stats_array(np.asarray(Image.open(io.BytesIO(_zip.read(fname))).convert('RGB')))]


def page_stats_array(img):
    """Stats (FIELDS[1:]) of one 1024x1024 dataset image."""
    page = img[:, PAGE_X0:PAGE_X1].astype(np.float32)
    # 4x4 box average: suppresses scan noise that white-balance gain would amplify into fake chroma.
    rgb = page.reshape(256, 4, (PAGE_X1 - PAGE_X0) // 4, 4, 3).mean((1, 3)).reshape(-1, 3)
    luma = rgb @ np.float32([0.299, 0.587, 0.114])
    paper = np.median(rgb[luma >= np.percentile(luma, 80)], axis=0)
    gain = np.clip(paper.max() / np.maximum(paper, 1), 1, 2)  # Fix tint only, never brightness.
    wb = np.minimum(rgb * gain, 255)
    chroma = wb.max(axis=1) - wb.min(axis=1)
    wb_luma = wb @ np.float32([0.299, 0.587, 0.114])
    colored = wb[chroma > 30]
    x = colored[:, 0] - 0.5 * (colored[:, 1] + colored[:, 2])
    y = 0.8660254 * (colored[:, 1] - colored[:, 2])
    hue = np.arctan2(y, x)
    if colored.shape[0]:
        u = np.stack([x, y], 1) / np.maximum(np.hypot(x, y), 1e-6)[:, None]
        div = 1.0 - float(np.linalg.norm(u.mean(0)))
    else:
        div = 0.0
    hist = np.histogram(hue, bins=HUE_BINS, range=(-np.pi, np.pi))[0] / rgb.shape[0]
    n = rgb.shape[0]
    return [*map(float, paper), float((chroma > 30).sum() / n), float((chroma > 60).sum() / n), div,
            float(((wb_luma > 200) & (chroma < 20)).sum() / n), *map(float, hist)]


def scan(data, stats_path, workers):
    with zipfile.ZipFile(data) as z:
        fnames = sorted(n for n in z.namelist() if n.lower().endswith('.png'))
    with Pool(workers, initializer=_init, initargs=(data,)) as pool:
        rows = pool.map(page_stats, fnames, chunksize=32)
    with open(stats_path, 'w') as f:
        json.dump({'fields': FIELDS, 'rows': rows}, f)
    return rows


def classify(rows):
    a = np.array([r[1:] for r in rows], dtype=np.float64)
    paper, c30, c60, frac_paper, hue = a[:, 0:3], a[:, 3], a[:, 4], a[:, 6], a[:, 7:]
    n_hues = (hue >= 0.002).sum(1)
    x = paper[:, 0] - 0.5 * (paper[:, 1] + paper[:, 2])
    y = 0.8660254 * (paper[:, 1] - paper[:, 2])
    paper_bin = np.floor((np.arctan2(y, x) + np.pi) / (2 * np.pi / HUE_BINS)).astype(int) % HUE_BINS
    paper_cast = sum(np.take_along_axis(hue, ((paper_bin + k) % HUE_BINS)[:, None], 1)[:, 0] for k in (-1, 0, 1, 5, 6, 7))
    paper_chroma = paper.max(1) - paper.min(1)

    color = (c30 >= 0.10) & (n_hues >= 4)  # Multi-hue, so 2-colour spot-ink pages stay out.
    # Very yellowed paper keeps a faint paper-hue/complementary cast after white balance; ignore it if unsaturated.
    bw = (c30 < 0.002) | ((paper_chroma >= 40) & (c60 < 0.001) & (c30 < 0.05) & (c30 - paper_cast < 0.002))
    return dict(color=color, heavy=color & (c30 >= 0.40), fullbleed=color & (frac_paper < 0.10), bw=bw)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default=f'{ROOT}/datasets/ohx-1024x1024.zip')
    ap.add_argument('--outdir', default=f'{ROOT}/datasets/subsets')
    ap.add_argument('--stats', default=None, help='Stats cache [default: OUTDIR/ohx_page_stats_wb.json]')
    ap.add_argument('--rescan', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()
    stats_path = args.stats or f'{args.outdir}/ohx_page_stats_wb.json'

    if args.rescan or not os.path.exists(stats_path):
        rows = scan(args.data, stats_path, args.workers)
    else:
        rows = json.load(open(stats_path))['rows']
    m = {k: np.flatnonzero(v) for k, v in classify(rows).items()}
    subsets = {
        'ohx-color-weighted': np.sort(np.concatenate([m['color'], m['heavy']])),  # Heavy-colour pages 2x.
        'ohx-color-fullbleed': m['fullbleed'],
        'ohx-bw': m['bw'],
    }
    for name, idx in subsets.items():
        with open(f'{args.outdir}/{name}.json', 'w') as f:
            json.dump(idx.tolist(), f)
        print(f'{name}.json: {idx.size} entries, {np.unique(idx).size} unique')
    print(f'{len(rows)} pages: color {m["color"].size} (heavy {m["heavy"].size}, full-bleed {m["fullbleed"].size}), '
          f'b&w {m["bw"].size}, neither {len(rows) - m["color"].size - m["bw"].size}')


if __name__ == '__main__':
    main()
