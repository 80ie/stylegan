#!/usr/bin/env python3
"""Pull magazine scans from archive.org and keep colour pages in the Oh!X dataset layout.

  list QUERY > items.tsv           one row per _jp2.zip; delete or #-out duplicate issues and supplements
  fetch items.tsv --out DIR        DIR/images/*.png (colour pages only), DIR/manifest.jsonl (stats for every page)

Each zip passes through --tmp and is deleted once its pages are done; fetch stops cleanly before free space
drops under --min-free-gb. Pages are stretched to 748x1024 on black and filtered with ohx_subsets.classify, the
same rule as the Oh!X colour subset. Re-running fetch skips the zips listed in DIR/done.txt.
"""

import argparse
import collections
import csv
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from PIL import Image

from ohx_subsets import PAGE_X0, PAGE_X1, classify, page_stats_array

IA = 'https://archive.org'
HEADERS = {'User-Agent': 'magazine-dataset-fetch/1.0'}
JP2_EXT = ('.jp2', '.j2k', '.jpf', '.jpx')
ASPECT = (0.6, 0.85)  # Single-page width/height; wider scans are split as two-page spreads.
TMP_NAME = re.compile(r'^\d{5}\.zip(\.part)?$')
Image.MAX_IMAGE_PIXELS = 400_000_000  # Big JP2s are decoded at reduced resolution in process_page.


def get(url, timeout=120):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


def get_json(url):
    with get(url) as r:
        return json.load(r)


def jp2_zips(ident):
    files = get_json(f'{IA}/metadata/{urllib.parse.quote(ident)}').get('files', [])
    return [(f['name'], int(f.get('size', 0))) for f in files if f['name'].endswith('_jp2.zip')]


def cmd_list(args):
    q = urllib.parse.urlencode({'q': args.query, 'fl[]': ['identifier', 'title'], 'rows': 10000, 'output': 'json'},
                               doseq=True)
    docs = get_json(f'{IA}/advancedsearch.php?{q}')['response']['docs']
    with ThreadPoolExecutor(8) as ex:
        zips = list(ex.map(jp2_zips, [d['identifier'] for d in docs]))
    rows = []
    for d, zs in zip(docs, zips):
        title = d.get('title', '')
        title = title[0] if isinstance(title, list) else title
        if not zs:
            rows.append(('#' + d['identifier'], '', '', f'{title} [no _jp2.zip]'))
        kept = []
        # Items often hold the same scans derived twice (PDF + CBZ + raws): keep the largest of near-equal zips.
        for name, size in sorted(zs, key=lambda z: -z[1]):
            dup = any(k - size <= 0.1 * k for k in kept)
            kept += [] if dup else [size]
            rows.append(('#' * dup + d['identifier'], name, f'{size / 1e6:.0f}', title + ' [dup zip]' * dup))
    rows.sort(key=lambda r: (r[3].lower(), r[0].lstrip('#')))  # Same-title uploads end up adjacent.
    w = csv.writer(sys.stdout, delimiter='\t', lineterminator='\n')
    w.writerow(['identifier', 'file', 'mb', 'title'])
    w.writerows(rows)
    active = [r for r in rows if not r[0].startswith('#')]
    print(f'{len(docs)} items: {len(active)} zips, {sum(float(r[2]) for r in active) / 1e3:.1f} GB; '
          f'{len(rows) - len(active)} commented out', file=sys.stderr)


def read_list(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = [r for r in csv.reader(f, delimiter='\t') if r and not r[0].startswith('#')]
    return [dict(identifier=r[0], file=r[1], gb=float(r[2] or 0) / 1e3) for r in rows if r[0] != 'identifier']


def download(row, path):
    url = f"{IA}/download/{urllib.parse.quote(row['identifier'])}/{urllib.parse.quote(row['file'])}"
    for attempt in range(4):
        try:
            with get(url) as r, open(path + '.part', 'wb') as f:
                shutil.copyfileobj(r, f, 1 << 22)
            if not zipfile.is_zipfile(path + '.part'):
                raise OSError('truncated zip')
            os.replace(path + '.part', path)
            return path
        except Exception as e:
            err = e
            time.sleep(30 * (attempt + 1))
    raise err


def safe(s):
    return re.sub(r'[^\w.!-]+', '_', s)


def place(page):
    canvas = np.zeros((1024, 1024, 3), np.uint8)
    canvas[:, PAGE_X0:PAGE_X1] = np.asarray(page.resize((PAGE_X1 - PAGE_X0, 1024), Image.Resampling.LANCZOS))
    return canvas


def process_page(task):
    zpath, member, name, img_dir = task
    try:
        with zipfile.ZipFile(zpath) as z, z.open(member) as f, Image.open(f) as im:
            if im.format == 'JPEG2000':
                im.reduce = max(0, int(np.log2(im.height / 4096)))  # 1200DPI scans decode at 600DPI: bounds RAM.
            im = im.convert('RGB')
    except Exception as e:
        return [dict(file=f'{name}.png', member=member, status='error', error=f'{type(e).__name__}: {e}')]
    w, h = im.size
    halves = [('', im)] if w <= h else [('_L', im.crop((0, 0, w // 2, h))), ('_R', im.crop((w // 2, 0, w, h)))]
    rows = []
    for suffix, page in halves:
        row = dict(file=f'{name}{suffix}.png', member=member, w=page.width, h=page.height)
        if not ASPECT[0] <= page.width / page.height <= ASPECT[1]:
            rows.append(dict(row, status='aspect'))
            continue
        img = place(page)
        stats = page_stats_array(img)
        flags = {k: bool(v[0]) for k, v in classify([[row['file'], *stats]]).items()}
        if flags['color']:
            img_path = os.path.join(img_dir, row['file'])
            Image.fromarray(img).save(img_path + '.tmp', format='PNG', compress_level=6)
            os.replace(img_path + '.tmp', img_path)
        rows.append(dict(row, status='kept' if flags['color'] else 'filtered', **flags, stats=stats))
    return rows


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def clean_tmp(tmp):
    for f in os.listdir(tmp):
        if TMP_NAME.match(f):
            os.remove(os.path.join(tmp, f))


def cmd_fetch(args):
    img_dir, tmp = os.path.join(args.out, 'images'), args.tmp or os.path.join(args.out, 'tmp')
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(tmp, exist_ok=True)
    clean_tmp(tmp)
    done_path = os.path.join(args.out, 'done.txt')
    done = set(open(done_path, encoding='utf-8').read().splitlines()) if os.path.exists(done_path) else set()
    key = lambda r: f"{r['identifier']}/{r['file']}"
    todo = [r for r in read_list(args.list) if key(r) not in done]
    print(f'{len(todo)} zips to fetch ({len(done)} already done), stopping if free space drops under '
          f'{args.min_free_gb} GB', flush=True)
    written_gb = 0.0

    with ThreadPoolExecutor(args.prefetch) as dl, ProcessPoolExecutor(args.workers) as pool, \
            open(os.path.join(args.out, 'manifest.jsonl'), 'a', encoding='utf-8') as manifest, \
            open(done_path, 'a', encoding='utf-8') as done_f:
        queue, rows, stop = collections.deque(), iter(enumerate(todo)), []

        def submit_next():
            for i, r in rows:
                # Every queued zip will sit in tmp at once; count them all, written or not.
                need = args.min_free_gb + r['gb'] + sum(q[1]['gb'] for q in queue)
                if free_gb(tmp) < need:
                    stop.append(f'{free_gb(tmp):.0f} GB free in {tmp}, need {need:.0f} GB to download {key(r)}')
                    return
                queue.append((i, r, dl.submit(download, r, os.path.join(tmp, f'{i:05d}.zip'))))
                return

        try:
            for _ in range(args.prefetch):
                submit_next()
            while queue and not stop:
                if free_gb(img_dir) < args.min_free_gb:
                    stop.append(f'{free_gb(img_dir):.0f} GB free in {img_dir}')
                    break
                i, r, fut = queue.popleft()
                submit_next()
                t0 = time.time()
                try:
                    zpath = fut.result()
                except Exception as e:
                    print(f'[{i + 1}/{len(todo)}] {key(r)}: download failed: {e}', flush=True)
                    continue
                try:
                    with zipfile.ZipFile(zpath) as z:
                        members = sorted(m for m in z.namelist() if m.lower().endswith(JP2_EXT))
                    tasks = [(zpath, m, f"{safe(r['identifier'])}__{safe(os.path.splitext(os.path.basename(m))[0])}",
                              img_dir) for m in members]
                    out = [row for rs in pool.map(process_page, tasks, chunksize=2) for row in rs]
                finally:
                    os.remove(zpath)
                for row in out:
                    manifest.write(json.dumps(dict(identifier=r['identifier'], zip=r['file'], **row),
                                              ensure_ascii=False) + '\n')
                manifest.flush()
                done_f.write(key(r) + '\n')
                done_f.flush()
                n = collections.Counter(row['status'] for row in out)
                written_gb += sum(os.path.getsize(os.path.join(img_dir, row['file']))
                                  for row in out if row['status'] == 'kept') / 1e9
                print(f"[{i + 1}/{len(todo)}] {key(r)}: {len(out)} pages, {n['kept']} kept, "
                      f"{n['aspect']} odd aspect, {n['error']} errors, {time.time() - t0:.0f}s | "
                      f"{written_gb:.1f} GB written, {free_gb(img_dir):.0f} GB free", flush=True)
        finally:
            for _, _, fut in queue:
                fut.cancel()
            dl.shutdown(wait=True)
            clean_tmp(tmp)
    if stop:
        sys.exit(f'Stopped early: {stop[0]}. Free some space and re-run to resume.')
    print('All done.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('list', help='Write a TSV of _jp2.zip files matching an archive.org search')
    p.add_argument('query', help="e.g. 'collection:(login-magazine OR technopolis-magazine)'")
    p = sub.add_parser('fetch', help='Download, filter and delete each zip in a list')
    p.add_argument('list')
    p.add_argument('--out', required=True)
    p.add_argument('--tmp', help='Download dir [default: OUT/tmp]')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument('--prefetch', type=int, default=2, help='Zips downloading ahead of the one being processed')
    p.add_argument('--min-free-gb', type=float, default=20, help='Stop before free space on OUT or TMP drops below this')
    args = ap.parse_args()
    {'list': cmd_list, 'fetch': cmd_fetch}[args.cmd](args)


if __name__ == '__main__':
    main()
