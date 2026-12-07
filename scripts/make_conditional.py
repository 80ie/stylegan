#!/usr/bin/env python3
"""Turn an unconditional StyleGAN2 pickle into a class-conditional one that starts out computing the same thing.

G's mapping gains a label embedding whose fc0 weights start at zero, so labels don't move W yet. D's projection
head starts out giving every class the unconditional score. Training then learns what the labels mean.
A conditional pickle gains classes instead: old classes compute the same thing, new ones start as their average.

  scripts/make_conditional.py models/ohx-color-stylegan2-002020.pkl models/ohx-color-stylegan2-cond4-002020.pkl --c-dim 4
"""

import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'stylegan3'))
import legacy  # noqa: E402
from torch_utils import misc  # noqa: E402


def with_labels(net, c_dim):
    new = type(net)(**{**net.init_kwargs, 'c_dim': c_dim}).eval().requires_grad_(False)
    src = dict(misc.named_params_and_buffers(net))
    for name, t in misc.named_params_and_buffers(new):
        if name in src and src[name].shape == t.shape:
            t.copy_(src[name])
    return new


@torch.no_grad()
def convert_G(G, c_dim):
    new = with_labels(G, c_dim)
    fc0, old = new.mapping.fc0, G.mapping.fc0
    fc0.weight.zero_()
    fc0.weight[:, :G.z_dim] = old.weight * (old.weight_gain / fc0.weight_gain)  # Gain shrinks with fan-in.
    return new


@torch.no_grad()
def convert_D(D, c_dim):
    new = with_labels(D, c_dim)
    new.b4.out.weight.copy_(D.b4.out.weight.expand_as(new.b4.out.weight))
    new.b4.out.bias.copy_(D.b4.out.bias.expand_as(new.b4.out.bias))
    # Score = out . cmap / sqrt(cmap_dim): a constant cmap of 1/sqrt(cmap_dim) gives back the old score.
    last = getattr(new.mapping, f'fc{new.mapping.num_layers - 1}')
    assert last.activation == 'lrelu'
    last.weight.zero_()
    last.bias.fill_(1 / np.sqrt(new.b4.cmap_dim) / (np.sqrt(2) * last.bias_gain))  # lrelu gain is sqrt(2).
    return new


@torch.no_grad()
def widen(net, c_dim):
    new = with_labels(net, c_dim)
    e, old = new.mapping.embed, net.mapping.embed
    w = old.weight * (old.weight_gain / e.weight_gain)  # Gain shrinks with fan-in.
    e.weight.copy_(torch.cat([w, w.mean(1, keepdim=True).expand(-1, c_dim - net.c_dim)], 1))
    return new


@torch.no_grad()
def check(G, G2, D, D2, c_dim, device):
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False  # TF32 noise swamps the diff.
    G, G2, D, D2 = (m.to(device) for m in (G, G2, D, D2))
    z = torch.randn([2, G.z_dim], device=device)
    c2 = torch.nn.functional.one_hot(torch.arange(2, device=device) % (G.c_dim or c_dim), c_dim).float()
    c = c2[:, :G.c_dim]  # Same classes in the old label space; empty if unconditional.
    img, img2 = (g(z, cc, noise_mode='const', force_fp32=True) for g, cc in ((G, c), (G2, c2)))
    s, s2 = D(img, c, force_fp32=True), D2(img, c2, force_fp32=True)
    print(f'max |dimg| {(img - img2).abs().max():.2e}, D scores {s.flatten().tolist()} vs {s2.flatten().tolist()}')
    assert torch.allclose(img, img2, atol=1e-3) and torch.allclose(s, s2, rtol=1e-3, atol=1e-3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('dst', help='Keep the -NNNNNN.pkl suffix so RESUME_KIMG=auto still works')
    ap.add_argument('--c-dim', type=int, required=True, help='Number of classes in dataset.json')
    args = ap.parse_args()

    with open(args.src, 'rb') as f:
        data = legacy.load_network_pkl(f)
    old = data['G'].c_dim
    assert args.c_dim > old, f'already has {old} classes'
    conv_G, conv_D = (convert_G, convert_D) if old == 0 else (widen, widen)
    out = dict(data, G=conv_G(data['G'], args.c_dim), D=conv_D(data['D'], args.c_dim), G_ema=conv_G(data['G_ema'], args.c_dim))
    check(data['G_ema'], out['G_ema'], data['D'], out['D'], args.c_dim, 'cuda' if torch.cuda.is_available() else 'cpu')
    for k in ('G', 'D', 'G_ema'):
        out[k] = out[k].cpu()
    with open(args.dst + '.tmp', 'wb') as f:
        pickle.dump(out, f)
    os.replace(args.dst + '.tmp', args.dst)
    print(f'wrote {args.dst}')


if __name__ == '__main__':
    main()
