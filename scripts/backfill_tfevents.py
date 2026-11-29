#!/usr/bin/env python3
"""Backfill TensorBoard event files from stats.jsonl + metric-*.jsonl for runs
that were trained before tensorboard was installed.

Mirrors training/training_loop.py:403-410 so the resulting events match what the
live writer would have produced.

Usage:
    python backfill_tfevents.py runs/fashion/*
    python backfill_tfevents.py runs/fashion/00005-* --force
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import PIL.Image
import torch.utils.tensorboard as tensorboard


# Live code names snapshots `network-snapshot-{cur_nimg//1000:06d}.pkl`, so the
# captured group is kimg directly — same units as global_step in the live writer.
SNAPSHOT_KIMG_RE = re.compile(r'network-snapshot-(\d+)\.pkl$')
FAKES_KIMG_RE = re.compile(r'fakes(\d+)\.png$')  # skips fakes_init.png (no kimg)

# Longest-side cap (px) for grids pushed into tfevents. Mirrors the constant in
# training/training_loop.py — keep them in sync if you change one.
TB_IMAGE_MAX_DIM = 1920


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def convert_run(run_dir, force=False):
    stats_path = os.path.join(run_dir, 'stats.jsonl')
    if not os.path.isfile(stats_path):
        print(f'skip {run_dir}: no stats.jsonl')
        return

    existing = glob.glob(os.path.join(run_dir, 'events.out.tfevents.*'))
    if existing and not force:
        print(f'skip {run_dir}: already has {os.path.basename(existing[0])} '
              f'(pass --force to add another shard)')
        return

    stats_rows = load_jsonl(stats_path)
    if not stats_rows:
        print(f'skip {run_dir}: stats.jsonl is empty')
        return

    metric_rows = []
    for path in sorted(glob.glob(os.path.join(run_dir, 'metric-*.jsonl'))):
        metric_rows.extend(load_jsonl(path))

    start_time = stats_rows[0]['timestamp']
    writer = tensorboard.SummaryWriter(run_dir)

    for row in stats_rows:
        global_step = int(row['Progress/kimg']['mean'])
        walltime = row['timestamp'] - start_time
        for name, value in row.items():
            if name == 'timestamp':
                continue
            writer.add_scalar(name, value['mean'], global_step=global_step, walltime=walltime)

    for row in metric_rows:
        match = SNAPSHOT_KIMG_RE.search(row['snapshot_pkl'])
        if not match:
            continue
        global_step = int(match.group(1))
        walltime = row['timestamp'] - start_time
        for name, value in row['results'].items():
            writer.add_scalar(f'Metrics/{name}', value, global_step=global_step, walltime=walltime)

    for path in sorted(glob.glob(os.path.join(run_dir, 'fakes*.png'))):
        match = FAKES_KIMG_RE.search(os.path.basename(path))
        if not match:
            continue
        global_step = int(match.group(1))
        pil = PIL.Image.open(path).convert('RGB')
        pil.thumbnail((TB_IMAGE_MAX_DIM, TB_IMAGE_MAX_DIM), PIL.Image.LANCZOS)
        writer.add_image('samples/grid', np.array(pil), global_step=global_step, dataformats='HWC')

    writer.flush()
    writer.close()
    print(f'wrote tfevents into {run_dir}')


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run_dirs', nargs='+',
                        help='Run directories (globs are fine, e.g. runs/fashion/*)')
    parser.add_argument('--force', action='store_true',
                        help='Convert even if an events.out.tfevents.* file already exists')
    args = parser.parse_args()

    targets = []
    for pattern in args.run_dirs:
        matched = sorted(glob.glob(pattern)) or [pattern]
        targets.extend(matched)

    for d in targets:
        if os.path.isdir(d):
            convert_run(d, force=args.force)
        else:
            print(f'skip {d}: not a directory')


if __name__ == '__main__':
    main()
