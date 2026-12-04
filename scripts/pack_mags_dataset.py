#!/usr/bin/env python3
"""Pack the unique Oh!X and fetch_mags colour pages into one training zip, plus --index-file lists.

Pages that find_repeats.py marks dupe_of are left out. In the weighted index each page appears once, once more
if it's an ad and once more if it's full-bleed. A random slice of unrepeated pages stays in the zip but out of
the index, so D can be checked for memorization against pages it never trained on. dataset.json labels each page
with its magazine (CLASSES), LOGiN split where it moved to a wider page.
"""

import argparse
import collections
import csv
import io
import json
import os
import random
import re
import shutil
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
from PIL import Image

from ohx_subsets import classify

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ['ohx', 'login', 'login-wide', 'technopolis']


def init(path):
    global _ohx
    _ohx = zipfile.ZipFile(path)


def recompress(member):
    buf = io.BytesIO()
    Image.open(io.BytesIO(_ohx.read(member))).save(buf, format='PNG', compress_level=6)  # Source PNGs are stored raw.
    return buf.getvalue()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mags', default='/mnt/kingston/datasets/mags', help='fetch_mags.py + find_repeats.py output dir')
    ap.add_argument('--ohx-zip', default=f'{ROOT}/datasets/ohx-1024x1024.zip')
    ap.add_argument('--ohx-stats', default=f'{ROOT}/datasets/subsets/ohx_page_stats_wb.json')
    ap.add_argument('--out', default=f'{ROOT}/datasets/mags-color-1024x1024.zip')
    ap.add_argument('--index-prefix', default=f'{ROOT}/datasets/subsets/mags-color')
    ap.add_argument('--heldout', type=int, default=300, help='Unrepeated pages kept out of the weighted index')
    ap.add_argument('--min-free-gb', type=float, default=20)
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    fullbleed, aspect = {}, collections.defaultdict(list)
    for line in open(f'{args.mags}/manifest.jsonl', encoding='utf-8'):
        r = json.loads(line)
        if r['status'] == 'kept':
            fullbleed[f"mags:{r['file']}"] = r['fullbleed']
            aspect[r['identifier']].append(r['w'] / r['h'])
    titles = {r[0]: r[3] for r in csv.reader(open(f'{args.mags}/items.tsv', encoding='utf-8'), delimiter='\t') if r}
    # LOGiN issues sit at a median page aspect of <=0.72 or >=0.78, nothing between.
    issue_class = {i: 3 if re.search(r'techno|テクノポリス', f'{i} {titles.get(i, "")}', re.I) else
                   2 if np.median(a) > 0.75 else 1 for i, a in aspect.items()}
    rows = json.load(open(args.ohx_stats))['rows']
    fullbleed.update({f'ohx:{r[0]}': bool(f) for r, f in zip(rows, classify(rows)['fullbleed'])})

    pages = [r for r in map(json.loads, open(f'{args.mags}/repeats.jsonl', encoding='utf-8')) if r['dupe_of'] is None]
    for r in pages:
        r['name'] = r['page'].replace(':', '/', 1)  # mags/<file>.png, ohx/<member in the Oh!X zip>
        r['class'] = 0 if r['page'].startswith('ohx:') else issue_class[r['issue']]
    pages.sort(key=lambda r: r['name'])  # ImageFolderDataset indexes the sorted file list.
    ohx = [r['page'][4:] for r in pages if r['page'].startswith('ohx:')]
    mags = [r['page'][5:] for r in pages if r['page'].startswith('mags:')]

    need = sum(os.path.getsize(f'{args.mags}/images/{f}') for f in mags) / 1e9 + 1.5e-3 * len(ohx)
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(args.out))).free / 1e9
    print(f'{len(pages)} pages ({len(ohx)} Oh!X), ~{need:.0f} GB, {free:.0f} GB free', flush=True)
    if free < need + args.min_free_gb:
        sys.exit(f'Not enough space: need {need:.0f} GB + {args.min_free_gb:.0f} GB reserve.')

    tmp = args.out + '.tmp'
    try:
        with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_STORED) as z, Pool(args.workers, init, (args.ohx_zip,)) as pool:
            for member, data in zip(ohx, pool.imap(recompress, ohx, chunksize=8)):
                z.writestr(f'ohx/{member}', data)
            for i, f in enumerate(mags):
                z.write(f'{args.mags}/images/{f}', f'mags/{f}')
                if i % 5000 == 4999:
                    print(f'{i + 1}/{len(mags)} mags pages', flush=True)
            z.writestr('dataset.json', json.dumps({'labels': [[r['name'], r['class']] for r in pages], 'classes': CLASSES}))
        os.replace(tmp, args.out)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise

    heldout = set(random.Random(0).sample([i for i, r in enumerate(pages) if r['issues'] == 1], args.heldout))
    weighted = [i for i, r in enumerate(pages) if i not in heldout
                for _ in range(1 + r['ad'] + fullbleed[r['page']])]
    json.dump(weighted, open(f'{args.index_prefix}-weighted.json', 'w'))
    json.dump(sorted(heldout), open(f'{args.index_prefix}-heldout.json', 'w'))
    ad = sum(r['ad'] for r in pages)
    fb = sum(fullbleed[r['page']] for r in pages)
    both = sum(r['ad'] and fullbleed[r['page']] for r in pages)
    print(f'{args.out}: {os.path.getsize(args.out) / 1e9:.1f} GB; {ad} ads, {fb} full-bleed ({both} both); '
          f'{len(weighted)} weighted index entries, {len(heldout)} held out')
    n = collections.Counter(r['class'] for r in pages)
    print('classes: ' + ', '.join(f'{i} {c} ({n[i]} pages)' for i, c in enumerate(CLASSES)))


if __name__ == '__main__':
    main()
