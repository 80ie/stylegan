#!/usr/bin/env python3
"""Score every page of a dataset zip for full-page artwork (box-art ads, covers) with zero-shot SigLIP prompts.
The score is the probability mass on ART prompts against OTHER prompts, averaged over --model; the two default
models agree on what artwork looks like but rank it differently, so averaging is steadier than either. Embeddings
are cached next to the zip, so re-scoring with edited prompts is instant. Needs transformers (the comfy env has it):
  ~/.conda/envs/comfy/bin/python scripts/clip_tag.py --sheets outputs/clip-tag/artwork
"""
import argparse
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
MODELS = ['/mnt/storage/models/clip/siglip2-giant-opt-patch16-384', '/mnt/storage/models/clip/siglip-so400m-patch14-384']
ART = ['a full-page illustration', 'a full-page anime illustration of characters', 'a painted fantasy artwork',
       'video game box art', 'a poster with a large painted illustration']
OTHER = ['a comic strip with panels and speech balloons', 'a manga page with panels',
         'a magazine page with text columns and screenshots', 'a magazine advertisement with product photos',
         'a page of printed text', 'a screenshot of a video game', 'pixel art graphics', 'a map',
         'a photograph of people', 'a photo of computer hardware', 'a table of contents']
BANDS = [(0, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3500)]


class Pages(torch.utils.data.Dataset):
    def __init__(self, path, names, size):
        self.path, self.names, self.size, self.zip = path, names, size, None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.zip is None:
            self.zip = zipfile.ZipFile(self.path)  # One handle per worker.
        img = Image.open(io.BytesIO(self.zip.read(self.names[i]))).convert('RGB')
        img = img.resize((self.size, self.size), Image.BILINEAR)  # As SigLIP's own processor: squash, no crop.
        return torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)


def unit(x):
    x = x if torch.is_tensor(x) else x.pooler_output
    return (x / x.norm(dim=-1, keepdim=True)).float()


def embed(args, model, names, cache):
    if os.path.exists(cache):
        cached = np.load(cache)
        if list(cached['names']) == names:
            return cached['emb']
        print(f'{cache}: page list changed, re-embedding')
    size = model.config.vision_config.image_size
    loader = torch.utils.data.DataLoader(Pages(args.zip, names, size), batch_size=32, num_workers=args.workers)
    out = []
    with torch.no_grad():
        for i, imgs in enumerate(loader):
            out.append(unit(model.get_image_features(pixel_values=imgs.to(args.device, model.dtype))).half().cpu().numpy())
            if i % 100 == 0:
                print(f'{i * 32}/{len(names)} pages', flush=True)
    emb = np.concatenate(out)
    np.savez(cache, names=np.array(names), emb=emb)
    return emb


def art_score(args, path, names):
    dtype = torch.float16 if args.device.startswith('cuda') else torch.float32
    model = AutoModel.from_pretrained(path, dtype=dtype).to(args.device).eval()
    cache = f'{os.path.splitext(args.zip)[0]}.{os.path.basename(path.rstrip("/"))}.npz'
    emb = torch.from_numpy(embed(args, model, names, cache)).float()
    text = AutoTokenizer.from_pretrained(path)(ART + OTHER, padding='max_length', max_length=64, return_tensors='pt')
    with torch.no_grad():
        t = unit(model.get_text_features(input_ids=text.input_ids.to(args.device))).cpu()
        probs = (model.logit_scale.exp().item() * emb @ t.T).softmax(-1)
    del model
    torch.cuda.empty_cache()
    return probs[:, :len(ART)].sum(-1)


def sheet(path, zf, names, ranks, cols=8, size=192):
    img = Image.new('RGB', (cols * size, -(-len(names) // cols) * size), 'white')
    for k, (name, r) in enumerate(zip(names, ranks)):
        thumb = Image.open(io.BytesIO(zf.read(name))).convert('RGB')
        thumb.thumbnail((size, size))
        x, y = k % cols * size, k // cols * size
        img.paste(thumb, (x, y))
        ImageDraw.Draw(img).rectangle((x, y, x + 34, y + 12), fill='black')
        ImageDraw.Draw(img).text((x + 2, y), str(r), fill='yellow')
    img.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--zip', default=f'{ROOT}/datasets/mags-color-1024x1024.zip')
    ap.add_argument('--model', nargs='+', default=MODELS)
    ap.add_argument('--out', default=f'{ROOT}/datasets/subsets/mags-color-clip.json')
    ap.add_argument('--sheets', help='Directory for contact sheets sampled from rank bands, each page labeled by rank')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--workers', type=int, default=12)
    args = ap.parse_args()

    zf = zipfile.ZipFile(args.zip)
    names = sorted(n for n in zf.namelist() if n.endswith('.png'))  # ImageFolderDataset order.
    scores = torch.stack([art_score(args, m, names) for m in args.model], 1)
    art = scores.mean(1)
    pages = {n: [round(float(x), 3) for x in [a, *s]] for n, a, s in zip(names, art, scores)}
    json.dump({'models': args.model, 'art': ART, 'other': OTHER, 'pages': pages}, open(args.out, 'w'), ensure_ascii=False)
    print(f'{len(names)} pages; art score >=', ', '.join(f'{t}: {int((art >= t).sum())}' for t in (0.5, 0.7, 0.9)))

    if args.sheets:
        os.makedirs(args.sheets, exist_ok=True)
        order = art.argsort(descending=True).tolist()
        for lo, hi in BANDS:
            ranks = sorted(random.Random(lo).sample(range(lo, hi), 40))
            sheet(f'{args.sheets}/rank-{lo:04d}-{hi:04d}.jpg', zf, [names[order[r]] for r in ranks], ranks)
        print(f'contact sheets in {args.sheets}')


if __name__ == '__main__':
    main()
