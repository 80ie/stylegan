#!/usr/bin/env python3
"""Fetch album covers from MusicBrainz + Cover Art Archive, curated by genre.

1. Download the release-group JSON dump (~1 GB, refreshed twice a week):
     D=https://data.metabrainz.org/pub/musicbrainz/data/json-dumps
     curl -O "$D/$(curl -s $D/LATEST)/release-group.tar.xz"
2. Build a compact index of genre-tagged release groups (one-off, a few minutes):
     python mb_covers.py index release-group.tar.xz rg_index.jsonl
3. Browse genre counts (filters from mb_covers.toml applied), pick genres + caps
   in the [genres] table, then check how many candidates each one has:
     python mb_covers.py genres rg_index.jsonl | less
     python mb_covers.py fetch rg_index.jsonl ../datasets/albumcovers-mb --dry-run
4. Download. Resumable; covers land in OUT/<genre>/<release-group id>.jpg:
     python mb_covers.py fetch rg_index.jsonl ../datasets/albumcovers-mb
   Eyeball a genre before committing to it:
     montage OUT/shoegaze/*.jpg -tile 12x -geometry 128x128+2+2 sheet.jpg
"""
import argparse
import collections
import io
import json
import math
import os
import random
import re
import sys
import tarfile
import threading
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageOps

# front-1200 serves the original when it is smaller than 1200px.
CAA_URL = 'https://coverartarchive.org/release-group/{}/front-1200'
USER_AGENT = 'stylegan-cover-fetch/0.1'
DEFAULT_CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mb_covers.toml')


def cmd_index(args):
    seen = kept = 0
    with tarfile.open(args.dump, 'r|xz') as tar, open(args.index, 'w') as out:
        for member in tar:
            if member.name != 'mbdump/release-group':
                continue
            for line in tar.extractfile(member):
                seen += 1
                if seen % 500_000 == 0:
                    print(f'{seen} read, {kept} kept', file=sys.stderr)
                rg = json.loads(line)
                genres = {g['name']: g['count'] for g in rg['genres'] if g['count'] > 0}
                if not genres:
                    continue
                credit = rg['artist-credit']
                date = rg['first-release-date'] or ''
                out.write(json.dumps({
                    'id': rg['id'],
                    'title': rg['title'],
                    'artist': ''.join(c['name'] + c['joinphrase'] for c in credit),
                    'artist_id': credit[0]['artist']['id'] if credit else None,
                    'type': rg['primary-type'],
                    'secondary': rg['secondary-types'],
                    'year': int(date[:4]) if date[:4].isdigit() else None,
                    'genres': genres,
                }) + '\n')
                kept += 1
    print(f'{kept} of {seen} release groups have genres', file=sys.stderr)


def load_config(path):
    with open(path, 'rb') as f:
        return tomllib.load(f)


def read_index(path, cfg):
    """Yield index entries that pass the config's type/year/exclude filters."""
    types = set(cfg['primary_types'])
    bad_secondary = set(cfg.get('exclude_secondary', []))
    bad_genres = set(cfg.get('exclude_genres', []))
    years = cfg.get('years')
    with open(path) as f:
        for line in f:
            rg = json.loads(line)
            if (rg['type'] in types
                    and not bad_secondary.intersection(rg['secondary'])
                    and not bad_genres.intersection(rg['genres'])
                    and (not years or (rg['year'] is not None and years[0] <= rg['year'] <= years[1]))):
                yield rg


def cmd_genres(args):
    cfg = load_config(args.config)
    counts = collections.Counter(g for rg in read_index(args.index, cfg) for g in rg['genres'])
    for genre, n in counts.most_common():
        print(f'{n}\t{genre}')


def plan(index, cfg):
    """Assign each release group to its most-voted wanted genre; shuffle; cap per artist."""
    wanted = cfg['genres']
    by_genre = {g: [] for g in wanted}
    for rg in read_index(index, cfg):
        hits = [g for g in rg['genres'] if g in wanted]
        if hits:
            by_genre[max(hits, key=rg['genres'].get)].append(rg)
    rnd = random.Random(cfg.get('seed', 0))
    cap = cfg.get('max_per_artist')
    per_artist = collections.Counter()
    for g, rgs in by_genre.items():
        rnd.shuffle(rgs)
        if cap:
            kept = []
            for rg in rgs:
                if per_artist[rg['artist_id']] < cap:
                    per_artist[rg['artist_id']] += 1
                    kept.append(rg)
            by_genre[g] = kept
    return by_genre


def download(session, url):
    """Return image bytes, or None when the release group has no front cover."""
    for attempt in range(6):
        try:
            r = session.get(url, timeout=60)
        except requests.RequestException:
            r = None
        if r is not None:
            if r.status_code == 404:
                return None
            if r.ok:
                return r.content
            if r.status_code < 500 and r.status_code != 429:
                r.raise_for_status()
        time.sleep(2 ** attempt)
    raise RuntimeError(f'giving up on {url}')


def to_square(data, cfg):
    """Center-crop and resize to cfg['size'], or None if too small / too far from square."""
    img = Image.open(io.BytesIO(data))
    w, h = img.size
    if min(w, h) < cfg['min_side'] or max(w, h) / min(w, h) > cfg['max_aspect']:
        return None
    return ImageOps.fit(img.convert('RGB'), (cfg['size'], cfg['size']), Image.LANCZOS)


def cmd_fetch(args):
    cfg = load_config(args.config)
    caps = {g: math.inf if cap < 0 else cap for g, cap in cfg['genres'].items()}
    by_genre = plan(args.index, cfg)
    if args.dry_run:
        print('candidates\tcap\tgenre')
        for g, cap in caps.items():
            print(f'{len(by_genre[g])}\t{cap}\t{g}')
        return

    os.makedirs(args.out, exist_ok=True)
    manifest_path = os.path.join(args.out, 'manifest.jsonl')
    done, ok = set(), collections.Counter()
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            for line in f:
                m = json.loads(line)
                done.add(m['id'])
                ok[m['genre']] += m['status'] == 'ok'
    for g in caps:
        os.makedirs(os.path.join(args.out, re.sub(r'[^\w-]+', '_', g)), exist_ok=True)

    lock = threading.Lock()
    local = threading.local()
    manifest = open(manifest_path, 'a')

    def tasks():
        # Round-robin across genres so an interrupted run is still balanced.
        its = {g: iter(by_genre[g]) for g in caps}
        while its:
            for g in list(its):
                rg = next((r for r in its[g] if r['id'] not in done), None)
                if rg is None or ok[g] >= caps[g]:
                    del its[g]
                else:
                    yield g, rg

    def work(task):
        g, rg = task
        if ok[g] >= caps[g]:
            return
        if not hasattr(local, 'session'):
            local.session = requests.Session()
            local.session.headers['User-Agent'] = USER_AGENT
        try:
            data = download(local.session, CAA_URL.format(rg['id']))
        except Exception as e:
            print(f'{rg["id"]}: {e}', file=sys.stderr)
            return  # not recorded, so a re-run retries it
        img, status = None, 'missing'
        if data:
            try:
                img = to_square(data, cfg)
                status = 'ok' if img else 'rejected'
            except Exception:
                status = 'corrupt'
        with lock:
            if img:
                if ok[g] >= caps[g]:
                    return  # cap filled while downloading; leave it for a raised cap
                ok[g] += 1
                img.save(os.path.join(args.out, re.sub(r'[^\w-]+', '_', g), rg['id'] + '.jpg'), quality=95)
            meta = {k: rg[k] for k in ('id', 'artist', 'title', 'year')}
            manifest.write(json.dumps({**meta, 'genre': g, 'status': status}) + '\n')
            manifest.flush()

    with ThreadPoolExecutor(args.jobs) as pool:
        for i, _ in enumerate(pool.map(work, tasks(), buffersize=args.jobs * 4), 1):
            if i % 200 == 0:
                print(f'{i} tried, {sum(ok.values())} saved', file=sys.stderr)
    manifest.close()
    for g, cap in caps.items():
        print(f'{ok[g]}\t{cap}\t{g}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(required=True)
    s = sub.add_parser('index', help='build compact index from release-group.tar.xz')
    s.add_argument('dump')
    s.add_argument('index')
    s.set_defaults(fn=cmd_index)
    s = sub.add_parser('genres', help='print release-group count per genre')
    s.add_argument('index')
    s.add_argument('--config', default=DEFAULT_CONFIG)
    s.set_defaults(fn=cmd_genres)
    s = sub.add_parser('fetch', help='download covers for the configured genres')
    s.add_argument('index')
    s.add_argument('out')
    s.add_argument('--config', default=DEFAULT_CONFIG)
    s.add_argument('--jobs', type=int, default=8)
    s.add_argument('--dry-run', action='store_true', help='only print candidate counts')
    s.set_defaults(fn=cmd_fetch)
    args = p.parse_args()
    args.fn(args)


if __name__ == '__main__':
    main()
