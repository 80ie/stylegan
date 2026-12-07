#!/usr/bin/env python3
"""Turn clip_tag.py artwork scores into a label file and training index for train.py --label-file/--index-file.

Pages scoring >= --threshold get an extra 'art' class in place of their magazine, so G can be asked for artwork
and D judges it against real artwork. They also appear once more in the index than in the source index, on top
of the ad and full-bleed weighting; held-out pages stay out. pack_mags_dataset.py's outputs are left untouched.
"""
import argparse
import json
import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUB = f'{ROOT}/datasets/subsets'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', default=f'{ROOT}/datasets/mags-color-1024x1024.zip')
    ap.add_argument('--clip', default=f'{SUB}/mags-color-clip.json')
    ap.add_argument('--index', default=f'{SUB}/mags-color-weighted.json')
    ap.add_argument('--threshold', type=float, default=0.7)
    ap.add_argument('--out-labels', default=f'{SUB}/mags-color-labels-art.json')
    ap.add_argument('--out-index', default=f'{SUB}/mags-color-weighted-art.json', help='Keep -weighted in the name so '
                    'eval_d_gap.py still finds <prefix>-heldout.json')
    args = ap.parse_args()

    ds = json.loads(zipfile.ZipFile(args.zip).read('dataset.json'))
    scores = json.load(open(args.clip))['pages']
    names = sorted(n for n, _ in ds['labels'])  # ImageFolderDataset order, which the index refers to.
    assert names == [n for n, _ in ds['labels']] and set(names) == set(scores)
    art = [scores[n][0] >= args.threshold for n in names]
    k = len(ds['classes'])
    labels = [[n, k if a else c] for (n, c), a in zip(ds['labels'], art)]
    index = json.load(open(args.index))
    extra = sorted(i for i in set(index) if art[i])

    json.dump({'labels': labels, 'classes': ds['classes'] + ['art']}, open(args.out_labels, 'w'), ensure_ascii=False)
    json.dump(sorted(index + extra), open(args.out_index, 'w'))
    print(f'{sum(art)} art pages ({len(extra)} in the index); {len(index)} -> {len(index) + len(extra)} index entries; '
          f'art is {sum(art[i] for i in index + extra) / (len(index) + len(extra)):.1%} of the index')
    print(f'wrote {args.out_labels}, {args.out_index}')


if __name__ == '__main__':
    main()
