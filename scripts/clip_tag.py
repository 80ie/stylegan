#!/usr/bin/env python3
"""Score every page of a dataset zip with SigLIP 2 zero-shot prompts, e.g. to find character art worth oversampling.
Each page is embedded whole and as 4 quadrants (art in one frame of a mixed page), cached next to the zip, so
re-scoring with edited CLASSES is instant. Needs transformers; the comfy conda env has it:
  ~/.conda/envs/comfy/bin/python scripts/clip_tag.py --sheets outputs/clip-tag
"""
import argparse
import collections
import io
import json
import os
import random
import zipfile

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = {  # Describe looks, not topics: SigLIP 2 reads page text, and every page is about games.
    'drawing': 'a hand-drawn illustration of a person',
    'anime': 'an anime-style drawing of a character',
    'comic': 'a comic strip with drawn characters',
    'pixel': 'pixel art graphics',
    'photo': 'a photograph',
    'map': 'a map',
    'text': 'a page of printed text',
}
ART = ('drawing', 'anime', 'comic')


class Pages(torch.utils.data.Dataset):
    def __init__(self, path, names, size):
        self.path, self.names, self.size, self.zip = path, names, size, None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.zip is None:
            self.zip = zipfile.ZipFile(self.path)  # One handle per worker.
        img = Image.open(io.BytesIO(self.zip.read(self.names[i]))).convert('RGB')
        w, h = img.size
        views = [img] + [img.crop((x, y, x + w // 2, y + h // 2)) for y in (0, h // 2) for x in (0, w // 2)]
        views = [np.asarray(v.resize((self.size, self.size), Image.BILINEAR), dtype=np.float32) / 127.5 - 1 for v in views]
        return torch.from_numpy(np.stack(views)).permute(0, 3, 1, 2)


def unit(x):
    x = x if torch.is_tensor(x) else x.pooler_output
    return (x / x.norm(dim=-1, keepdim=True)).float()


def embed(args, model, names):
    if os.path.exists(args.cache):
        cached = np.load(args.cache)
        if list(cached['names']) == names:
            return cached['emb']
        print(f'{args.cache}: page list changed, re-embedding')
    size = model.config.vision_config.image_size
    loader = torch.utils.data.DataLoader(Pages(args.zip, names, size), batch_size=16, num_workers=args.workers)
    out = []
    with torch.no_grad():
        for i, views in enumerate(loader):
            e = unit(model.get_image_features(pixel_values=views.flatten(0, 1).to(args.device, model.dtype)))
            out.append(e.view(len(views), 5, -1).half().cpu().numpy())
            if i % 100 == 0:
                print(f'{i * 16}/{len(names)} pages', flush=True)
    emb = np.concatenate(out)
    np.savez(args.cache, names=np.array(names), emb=emb)
    return emb


def sheet(path, zf, names, scores, cols=8, size=192):
    img = Image.new('RGB', (cols * size, -(-len(names) // cols) * size), 'white')
    for k, (name, s) in enumerate(zip(names, scores)):
        thumb = Image.open(io.BytesIO(zf.read(name))).convert('RGB')
        thumb.thumbnail((size, size))
        x, y = k % cols * size, k // cols * size
        img.paste(thumb, (x, y))
        ImageDraw.Draw(img).text((x + 4, y + 4), f'{s:.2f}', fill='red')
    img.save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', default=f'{ROOT}/datasets/mags-color-1024x1024.zip')
    ap.add_argument('--model', default='/mnt/storage/models/clip/siglip2-giant-opt-patch16-384')
    ap.add_argument('--cache', help='Embedding cache (default: next to --zip)')
    ap.add_argument('--out', default=f'{ROOT}/datasets/subsets/mags-color-clip.json')
    ap.add_argument('--sheets', help='Directory for contact sheets of sampled pages per art-quadrant count')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()
    args.cache = args.cache or f'{os.path.splitext(args.zip)[0]}.{os.path.basename(args.model.rstrip("/"))}.npz'

    zf = zipfile.ZipFile(args.zip)
    names = sorted(n for n in zf.namelist() if n.endswith('.png'))  # ImageFolderDataset order.
    dtype = torch.float16 if args.device.startswith('cuda') else torch.float32
    model = AutoModel.from_pretrained(args.model, dtype=dtype).to(args.device).eval()
    emb = torch.from_numpy(embed(args, model, names)).float()

    tok = AutoTokenizer.from_pretrained(args.model)
    text = tok(list(CLASSES.values()), padding='max_length', max_length=64, return_tensors='pt')  # As SigLIP was trained.
    with torch.no_grad():
        t = unit(model.get_text_features(input_ids=text.input_ids.to(args.device))).cpu()
        scale = float(model.logit_scale.exp())
    probs = (scale * emb @ t.T).softmax(-1)  # [page, view, class]
    art = probs[..., [list(CLASSES).index(c) for c in ART]].sum(-1)
    quads = (art[:, 1:] >= 0.5).sum(1)  # Whole-page scores miss many full-page illustrations; quadrants don't.
    top = [list(CLASSES)[i] for i in probs[:, 0].argmax(-1)]

    pages = {n: [round(float(x), 3) for x in a] + [c] for n, a, c in zip(names, art, top)}
    json.dump({'classes': CLASSES, 'art': ART, 'views': ['page', 'tl', 'tr', 'bl', 'br'], 'pages': pages},
              open(args.out, 'w'), ensure_ascii=False)
    print(f'{len(names)} pages; top class of whole page:',
          ', '.join(f'{c} {k}' for c, k in collections.Counter(top).most_common()))
    print('quadrants with art >= 0.5:', ', '.join(f'{q}: {int((quads == q).sum())}' for q in range(5)))

    if args.sheets:
        os.makedirs(args.sheets, exist_ok=True)
        for q in range(1, 5):
            idx = [i for i in range(len(names)) if quads[i] == q]
            idx = random.Random(0).sample(idx, min(48, len(idx)))
            sheet(f'{args.sheets}/art-quadrants-{q}.png', zf, [names[i] for i in idx], [float(art[i, 0]) for i in idx])
        print(f'contact sheets in {args.sheets} (number on each page: whole-page art score)')

if __name__ == '__main__':
    main()
