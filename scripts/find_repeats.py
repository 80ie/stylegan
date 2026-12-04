#!/usr/bin/env python3
"""Find repeated pages (the same print scanned in several issues) across Oh!X colour pages and fetch_mags pages.

Coarse grayscale correlation proposes pairs; SIFT matches under a RANSAC similarity transform confirm them.
Writes one row per page to --out: its repeat cluster, which copy to keep (least yellowed paper), and ad=True
when the same print appears in several issues. Recurring layouts with new content (charts, section headers)
cluster and dedupe too, but a tile-by-tile comparison keeps them from counting as ads. Stages are cached in
--work, so re-runs only redo what's missing.
"""

import argparse
import collections
import csv
import itertools
import json
import os
import zipfile
from multiprocessing import Pool

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ohx_subsets import PAGE_X0, PAGE_X1, classify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NF, SW, SH = 1500, 561, 768  # SIFT features per page, at this page size.
GW, GH = 6, 8  # Coverage grid: share of a page's feature cells that the matched points reach.
PAD = 8  # Tile comparison tolerates this much local misregistration (px).


def collect(args):
    rows = json.load(open(args.ohx_stats))['rows']
    issue = {r['zip_file']: r['source_file'].split('__')[1] for r in csv.DictReader(open(args.ohx_manifest))}
    pages = {f'ohx:{r[0]}': dict(issue=issue[r[0]], paper=r[1:4])
             for r, c in zip(rows, classify(rows)['color']) if c}
    for line in open(os.path.join(args.mags, 'manifest.jsonl'), encoding='utf-8'):
        r = json.loads(line)
        if r['status'] == 'kept':
            pages[f"mags:{r['file']}"] = dict(issue=r['identifier'], paper=r['stats'][:3])
    return pages


def init_reader(ohx_zip, mags):
    global _ohx, _mags
    cv2.setNumThreads(1)
    _ohx, _mags = zipfile.ZipFile(ohx_zip), mags


def page_gray(key):
    source, name = key.split(':', 1)
    raw = _ohx.read(name) if source == 'ohx' else open(os.path.join(_mags, 'images', name), 'rb').read()
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)[:, PAGE_X0:PAGE_X1]


def features(key):
    g = page_gray(key)
    thumb = cv2.resize(g, (48, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    kp, des = cv2.SIFT_create(NF).detectAndCompute(cv2.resize(g, (SW, SH), interpolation=cv2.INTER_AREA), None)
    n = min(len(kp), NF)
    xy, d = np.zeros((NF, 2), np.float32), np.zeros((NF, 128), np.uint8)
    if n:
        xy[:n], d[:n] = [k.pt for k in kp[:n]], np.clip(des[:n], 0, 255)
    return thumb, n, xy, d


def candidates(thumbs, k, lo, hi):
    g = (thumbs - thumbs.mean(1, keepdims=True)) / (thumbs.std(1, keepdims=True) + 1e-6) / np.sqrt(thumbs.shape[1])
    n, out = len(g), []
    for s in range(0, n, 2048):
        c = g[s:s + 2048] @ g.T
        rows = np.arange(len(c))
        c[rows, s + rows] = -1
        top = np.argpartition(-c, k, axis=1)[:, :k]
        keep = np.zeros_like(c, bool)
        keep[rows[:, None], top] = True
        a, b = np.nonzero((keep & (c >= lo)) | (c >= hi))
        out.append(np.minimum(a + s, b) * n + np.maximum(a + s, b))
    u = np.unique(np.concatenate(out))
    return np.stack([u // n, u % n], 1)


def init_matcher(work):
    global N, XY, DES, BF
    cv2.setNumThreads(1)
    N = np.load(f'{work}/sift_n.npy')
    XY, DES = np.load(f'{work}/sift_xy.npy', mmap_mode='r'), np.load(f'{work}/sift_des.npy', mmap_mode='r')
    BF = cv2.BFMatcher()


def cells(xy):
    return set(map(tuple, np.minimum((xy * [GW / SW, GH / SH]).astype(int), [GW - 1, GH - 1])))


def match(pair):
    """[good matches, RANSAC inliers, coverage, scale, rotation deg, tx, ty]"""
    a, b = pair
    na, nb = N[a], N[b]
    if na < 10 or nb < 10:
        return [0] * 7
    m = BF.knnMatch(np.float32(DES[a][:na]), np.float32(DES[b][:nb]), k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < 8:
        return [len(good)] + [0] * 6
    pa = np.float32([XY[a][x.queryIdx] for x in good])
    pb = np.float32([XY[b][x.trainIdx] for x in good])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=6)
    if M is None:
        return [len(good)] + [0] * 6
    inl = inl.ravel().astype(bool)
    return [len(good), int(inl.sum()), len(cells(pa[inl])) / len(cells(XY[a][:na])),
            float(np.hypot(M[0, 0], M[1, 0])), float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), M[0, 2], M[1, 2]]


def changed_tiles(job):
    """Count the non-blank tiles of page a that don't reappear in page b once b is mapped onto a."""
    key_a, key_b, s, rot, tx, ty = job
    t = np.radians(rot)
    M = np.float32([[s * np.cos(t), -s * np.sin(t), tx], [s * np.sin(t), s * np.cos(t), ty]])
    A, B = (cv2.GaussianBlur(cv2.resize(page_gray(k), (SW, SH), interpolation=cv2.INTER_AREA).astype(np.float32),
                             (0, 0), 1.5) for k in (key_a, key_b))
    B = cv2.warpAffine(B, M, (SW, SH), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    B = cv2.copyMakeBorder(B, PAD, PAD, PAD, PAD, cv2.BORDER_REPLICATE)
    th, tw, n = SH // GH, SW // GW, 0
    for y in range(0, GH * th, th):
        for x in range(0, GW * tw, tw):
            ta, tb = A[y:y + th, x:x + tw], B[y:y + th + 2 * PAD, x:x + tw + 2 * PAD]
            if ta.std() >= 6 and tb[PAD:-PAD, PAD:-PAD].std() >= 6:
                n += cv2.matchTemplate(tb, ta, cv2.TM_CCOEFF_NORMED).max() < 0.5
    return int(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mags', default='/mnt/kingston/datasets/mags', help='fetch_mags.py output dir')
    ap.add_argument('--ohx-zip', default=f'{ROOT}/datasets/ohx-1024x1024.zip')
    ap.add_argument('--ohx-stats', default=f'{ROOT}/datasets/subsets/ohx_page_stats_wb.json')
    ap.add_argument('--ohx-manifest', default='/mnt/storage/magazines/OhX/ohx_stylegan_1024/stylegan_manifest.csv')
    ap.add_argument('--work', help='Feature cache [default: MAGS/repeats_work]')
    ap.add_argument('--out', help='[default: MAGS/repeats.jsonl]')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--topk', type=int, default=30, help='Nearest coarse neighbours checked per page')
    ap.add_argument('--same-issue', type=float, default=0.6,
                    help='Treat two issues as one upload when this share of the smaller one repeats in the other')
    args = ap.parse_args()
    work = args.work or os.path.join(args.mags, 'repeats_work')
    out = args.out or os.path.join(args.mags, 'repeats.jsonl')
    os.makedirs(work, exist_ok=True)

    pages = collect(args)
    keys = sorted(pages)
    print(f'{len(keys)} colour pages ({sum(k.startswith("ohx:") for k in keys)} Oh!X)', flush=True)
    if not os.path.exists(f'{work}/keys.json') or json.load(open(f'{work}/keys.json')) != keys:
        mm = lambda name, shape, dtype: np.lib.format.open_memmap(f'{work}/{name}.npy', 'w+', dtype, (len(keys), *shape))
        thumbs, n, xy, des = mm('thumbs', (48 * 64,), np.float32), mm('sift_n', (), np.int64), \
            mm('sift_xy', (NF, 2), np.float32), mm('sift_des', (NF, 128), np.uint8)
        with Pool(args.workers, init_reader, (args.ohx_zip, args.mags)) as p:
            for i, r in enumerate(p.imap(features, keys, chunksize=16)):
                thumbs[i], n[i], xy[i], des[i] = r
        for a in (thumbs, n, xy, des):
            a.flush()
        del thumbs, n, xy, des
        for f in ('pairs.npy', 'match.npy'):
            if os.path.exists(f'{work}/{f}'):
                os.remove(f'{work}/{f}')
        json.dump(keys, open(f'{work}/keys.json', 'w'))
        print('features done', flush=True)
    if not os.path.exists(f'{work}/match.npy'):
        pairs = candidates(np.load(f'{work}/thumbs.npy'), args.topk, lo=0.35, hi=0.7)
        print(f'{len(pairs)} candidate pairs', flush=True)
        with Pool(args.workers, init_matcher, (work,)) as p:
            m = np.array(p.map(match, pairs, chunksize=64), np.float32)
        np.save(f'{work}/pairs.npy', pairs)
        np.save(f'{work}/match.npy', m)
        if os.path.exists(f'{work}/tiles.npz'):
            os.remove(f'{work}/tiles.npz')
    pairs, m = np.load(f'{work}/pairs.npy'), np.load(f'{work}/match.npy')

    good, inl, cov, s, rot = m[:, :5].T
    ok = (cov >= 0.5) & (s > 0.85) & (s < 1.18) & (np.abs(rot) < 3) & (inl >= 40)  # Tuned on Oh!X by eye.
    idx = np.flatnonzero(ok)
    if not os.path.exists(f'{work}/tiles.npz') or not np.array_equal(np.load(f'{work}/tiles.npz')['idx'], idx):
        jobs = [(keys[a], keys[b], *m[i, 3:7]) for i, (a, b) in zip(idx, pairs[idx])]
        with Pool(args.workers, init_reader, (args.ohx_zip, args.mags)) as p:
            np.savez(f'{work}/tiles.npz', idx=idx, changed=p.map(changed_tiles, jobs, chunksize=16))
    same_print = pairs[idx[np.load(f'{work}/tiles.npz')['changed'] <= 1]]  # One tile may differ: re-dated corner, sticker.
    adj = collections.defaultdict(dict)
    for (a, b), c in zip(pairs[ok], cov[ok]):
        adj[a][b] = adj[b][a] = c
    def components(edges):
        g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(keys), len(keys)))
        return connected_components(g, directed=False)[1]

    label, print_label = components(pairs[ok]), components(same_print)
    paper = np.array([pages[k]['paper'] for k in keys])
    kept, dupe_of = set(), {}
    for i in np.argsort(paper.max(1) - paper.min(1), kind='stable'):  # Least yellowed scan first.
        hits = {j: c for j, c in adj[i].items() if j in kept}
        if hits:
            dupe_of[i] = max(hits, key=hits.get)
        else:
            kept.add(i)
    members, prints = collections.defaultdict(list), collections.defaultdict(list)
    for i in range(len(keys)):
        members[label[i]].append(i)
        prints[print_label[i]].append(i)

    # Two uploads of one issue, or a supplement also scanned inside its issue, share most pages; ads in
    # neighbouring issues share at most about half.
    size = collections.Counter(p['issue'] for p in pages.values())
    shared = collections.Counter()
    for g in members.values():
        shared.update(itertools.combinations(sorted({pages[keys[j]]['issue'] for j in g}), 2))
    alias = {}
    root = lambda x: x if alias.get(x, x) == x else root(alias[x])
    for (a, b), n in shared.items():
        if n >= args.same_issue * min(size[a], size[b]):
            alias[root(b)] = root(a)
            print(f'same issue: {a} ~ {b} ({n} shared pages)')

    with open(out, 'w', encoding='utf-8') as f:
        for i, k in enumerate(keys):
            group = members[label[i]]
            issues = {root(pages[keys[j]]['issue']) for j in group}
            ad = len({root(pages[keys[j]]['issue']) for j in prints[print_label[i]]}) > 1
            f.write(json.dumps(dict(page=k, issue=pages[k]['issue'], cluster=int(min(group)), cluster_size=len(group),
                                    issues=len(issues), ad=ad,
                                    dupe_of=keys[dupe_of[i]] if i in dupe_of else None), ensure_ascii=False) + '\n')
    sizes = collections.Counter(len(g) for g in members.values() if len(g) > 1)
    ads = [g for g in prints.values() if len({root(pages[keys[j]]['issue']) for j in g}) > 1]
    print(f'{ok.sum()} verified pairs, {sum(sizes.values())} repeat clusters, {len(ads)} prints repeated across '
          f'issues (ads, {sum(map(len, ads))} pages), {len(dupe_of)} dupes, {len(keys) - len(dupe_of)} unique -> {out}')


if __name__ == '__main__':
    main()
