#!/usr/bin/env python3
"""Fast exact-parity CPU (PyTorch) renderer for Folium StyleGAN2 packed weights PNGs.
Supports GPU-JPEG bitrot simulation (exact match to Folium Buffer A shader),
seamless looping latent walk MP4 videos, and curated latent seed image folders.
"""
import argparse
import io
import math
import os
import subprocess
import sys
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/deer/projects/stylegan/scripts")
import stylegan_folium as sf

Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
], dtype=np.float32)

Q_CHROMA = np.array([
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
], dtype=np.float32)

_u = np.arange(8, dtype=np.float32)[:, None]
_x = np.arange(8, dtype=np.float32)[None, :]
DCT_M = (np.cos((2.0 * _x + 1.0) * _u * np.pi / 16.0) * np.where(_u == 0, np.sqrt(1.0 / 8.0), np.sqrt(2.0 / 8.0))).astype(np.float32)

IMAGE_SEEDS = [2, 3, 4, 5, 8, 10, 12, 13, 14, 15, 17, 21, 22, 23, 27, 30]
WALK_SEEDS = [2, 8, 17, 27, 12, 3, 5, 15]


def ijg_qtable(base: np.ndarray, quality: float) -> np.ndarray:
    q = max(1.0, min(100.0, float(quality)))
    scale = math.floor(5000.0 / q) if q < 50.0 else 200.0 - 2.0 * q
    return np.clip(np.floor((base * scale + 50.0) / 100.0), 1.0, 255.0).astype(np.float32)


def apply_gpu_jpeg_full_disk(wtex_clean_bottomup: np.ndarray, f24_y0: int, quality: float) -> np.ndarray:
    """Exact match to our 4-pass GLSL Buffer A JPEG shader on full disk-oriented weights image."""
    if quality >= 99.5:
        return wtex_clean_bottomup.copy()
    disk = np.ascontiguousarray(wtex_clean_bottomup[::-1])
    h, w, _ = disk.shape
    hp = ((h + 7) // 8) * 8
    img = disk.astype(np.float32)
    if hp > h:
        img = np.concatenate([img, np.repeat(img[-1:, :, :], hp - h, axis=0)], axis=0)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    y = np.clip(np.floor(0.299 * r + 0.587 * g + 0.114 * b + 0.5), 0.0, 255.0) - 128.0
    cb = np.clip(np.floor(-0.168735892 * r - 0.331264108 * g + 0.5 * b + 128.5), 0.0, 255.0) - 128.0
    cr = np.clip(np.floor(0.5 * r - 0.418687589 * g - 0.081312411 * b + 128.5), 0.0, 255.0) - 128.0
    ycc = np.stack([y, cb, cr], axis=-1)
    bh, bw = hp // 8, w // 8
    blocks = ycc.reshape(bh, 8, bw, 8, 3).transpose(0, 2, 4, 1, 3)
    coeffs = np.einsum("ij,abcpj->abcpi", DCT_M, blocks)
    coeffs = np.einsum("ij,abcjp->abcip", DCT_M, coeffs)
    qt = np.stack([ijg_qtable(Q_LUMA, quality), ijg_qtable(Q_CHROMA, quality), ijg_qtable(Q_CHROMA, quality)], axis=0)
    x = coeffs / qt[None, None, :, :, :]
    coeffs_q = np.sign(x) * np.floor(np.abs(x) + 0.5) * qt[None, None, :, :, :]
    rec = np.einsum("ji,abcpj->abcpi", DCT_M, coeffs_q)
    rec = np.einsum("ji,abcjp->abcip", DCT_M, rec)
    rec = rec.transpose(0, 3, 1, 4, 2).reshape(hp, w, 3)[:h, :w, :]
    yr = np.clip(np.floor(rec[..., 0] + 128.5), 0.0, 255.0)
    cbr = np.clip(np.floor(rec[..., 1] + 128.5), 0.0, 255.0) - 128.0
    crr = np.clip(np.floor(rec[..., 2] + 128.5), 0.0, 255.0) - 128.0
    rr = yr + 1.402 * crr
    gr = yr - 0.344136286 * cbr - 0.714136286 * crr
    br = yr + 1.772 * cbr
    rec_disk = np.clip(np.floor(np.stack([rr, gr, br], axis=-1) + 0.5), 0.0, 255.0).astype(np.uint8)
    out = np.ascontiguousarray(rec_disk[::-1])
    out[f24_y0:] = wtex_clean_bottomup[f24_y0:]
    return out


class FastStyleGANRenderer:
    """Unpacks a Folium packed RGB weights texture (bottom-up uint8) into PyTorch CPU tensors
    and runs exact-parity batched forward passes matching Buffer A/B/C GLSL math."""

    def __init__(self, wtex_bottomup: np.ndarray, layout: dict):
        self.layout = layout
        wtex_w = layout["wtex_w"]
        f24_y0 = layout["f24_y0"]
        f24_offs = layout["f24_offsets"]
        k_groups = layout["k_groups"]
        k_pca = k_groups * 4
        self.k_pca = k_pca
        self.num_seeds = layout["num_seeds"]

        def load_f24(start: int, count: int) -> np.ndarray:
            idxs = np.arange(start, start + count, dtype=np.int64)
            return sf.decode_float24_rgb(wtex_bottomup[f24_y0 + idxs // wtex_w, idxs % wtex_w, :])

        self.seeds = torch.from_numpy(load_f24(f24_offs["OFF_SEEDS"], self.num_seeds * k_pca).reshape(self.num_seeds, k_pca))
        self.pca_stds = torch.from_numpy(load_f24(f24_offs["OFF_STDS"], k_pca))
        c0 = layout["layer_tables"][0]["cin"]
        const_raw = load_f24(f24_offs["OFF_CONST"], c0 * 16).reshape(c0 // 4, 4, 4, 4)
        self.const4x4 = torch.from_numpy(const_raw.transpose(0, 3, 1, 2).reshape(1, c0, 4, 4).copy())

        aff_y0 = layout["aff_y0"]
        aff_per_row = layout["aff_per_row"]
        aff_stride = layout["aff_stride"]
        dense_y0 = layout["dense_y0"]

        self.layers = []
        for lt in layout["layer_tables"]:
            cin, cout = lt["cin"], lt["cout"]
            in_g, out_g = cin // 4, cout // 4
            aff_mat = np.zeros((cin, k_pca), dtype=np.float32)
            for g in range(in_g):
                ar = lt["aff_row"] + g
                aff_mat[g * 4 : (g + 1) * 4, :] = sf._unpack_4x4_from_png(
                    wtex_bottomup, (ar % aff_per_row) * aff_stride, aff_y0 + ar // aff_per_row, k_groups
                )
            aff_s = load_f24(f24_offs["OFF_AFFS"] + lt["affs_off"], cin)
            aff_b = load_f24(f24_offs["OFF_AFFB"] + lt["affs_off"], cin)
            out_s = load_f24(f24_offs["OFF_OUTS"] + lt["outs_off"], cout)
            out_b = load_f24(f24_offs["OFF_OUTB"] + lt["outs_off"], cout)

            entry = {
                "kind": lt["kind"],
                "upsample": lt["upsample"],
                "res": lt["res"],
                "cin": cin,
                "cout": cout,
                "aff_w": torch.from_numpy(aff_mat),
                "aff_s": torch.from_numpy(aff_s),
                "aff_b": torch.from_numpy(aff_b),
                "out_s": torch.from_numpy(out_s),
                "out_b": torch.from_numpy(out_b),
            }
            if lt["kind"] == 2:
                W_q = np.zeros((cout, 3, 3, cin), dtype=np.float32)
                for g_out in range(out_g):
                    base_row = dense_y0 + lt["dense_row"] + g_out * 3
                    for ky in range(3):
                        w_row = sf._unpack_4x4_from_png(wtex_bottomup, 0, base_row + ky, in_g * 3)
                        W_q[g_out * 4 : (g_out + 1) * 4, ky, :, :] = (
                            w_row.reshape(4, in_g, 3, 4).transpose(0, 2, 1, 3).reshape(4, 3, cin)
                        )
                W_t = torch.from_numpy(W_q.transpose(0, 3, 1, 2).copy())
                entry["w_dense"] = W_t
                entry["w_dense_sq_sum"] = (W_t * W_t).sum(dim=(2, 3))
            elif lt["kind"] == 0:
                dw = load_f24(f24_offs["OFF_DW"] + lt["dw_row"] * 36, cin * 9).reshape(in_g, 9, 4)
                dw = dw.transpose(0, 2, 1).reshape(cin, 1, 3, 3).copy()
                W_pw = np.zeros((cout, cin), dtype=np.float32)
                for g_out in range(out_g):
                    W_pw[g_out * 4 : (g_out + 1) * 4, :] = sf._unpack_4x4_from_png(
                        wtex_bottomup, 0, lt["pw_row"] + g_out, in_g
                    )
                entry["dw"] = torch.from_numpy(dw)
                entry["w_pw"] = torch.from_numpy(W_pw)
                entry["w_pw_sq"] = entry["w_pw"] * entry["w_pw"]
            else:
                W_pw = sf._unpack_4x4_from_png(wtex_bottomup, 0, lt["pw_row"], in_g)[:3].copy()
                entry["w_rgb"] = torch.from_numpy(W_pw)
            self.layers.append(entry)

    @torch.no_grad()
    def forward_latents(self, c_vecs: torch.Tensor, out_size: int = 256) -> np.ndarray:
        """c_vecs: (B, K_pca) -> (B, out_size, out_size, 3) uint8."""
        B = c_vecs.shape[0]
        sqrt2 = math.sqrt(2.0)
        feat = self.const4x4.expand(B, -1, -1, -1).contiguous()
        rgb = None
        for lyr in self.layers:
            s = (c_vecs @ lyr["aff_w"].T) * lyr["aff_s"] + lyr["aff_b"]
            kind = lyr["kind"]
            if kind == 2:
                if lyr["upsample"]:
                    feat = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)
                out_s = lyr["out_s"]
                acc = (s * s) @ lyr["w_dense_sq_sum"].T
                d_eff = sqrt2 * out_s * torch.rsqrt(out_s * out_s * acc + 1e-8)
                b_eff = sqrt2 * lyr["out_b"]
                xm = feat * s[:, :, None, None]
                out = F.conv2d(xm, lyr["w_dense"], padding=1)
                out = out * d_eff[:, :, None, None] + b_eff[None, :, None, None]
                feat = F.leaky_relu(out, negative_slope=0.2)
            elif kind == 0:
                if lyr["upsample"]:
                    feat = F.interpolate(feat, scale_factor=2, mode="bilinear", align_corners=False)
                dwo = F.conv2d(feat, lyr["dw"], padding=1, groups=lyr["cin"])
                out_s = lyr["out_s"]
                acc = (s * s) @ lyr["w_pw_sq"].T
                d_eff = sqrt2 * out_s * torch.rsqrt(out_s * out_s * acc + 1e-8)
                b_eff = sqrt2 * lyr["out_b"]
                xm = dwo * s[:, :, None, None]
                out = F.conv2d(xm, lyr["w_pw"][:, :, None, None])
                out = out * d_eff[:, :, None, None] + b_eff[None, :, None, None]
                feat = F.leaky_relu(out, negative_slope=0.2)
            else:
                xm = feat * s[:, :, None, None]
                cur = F.conv2d(xm, lyr["w_rgb"][:, :, None, None])
                cur = cur * lyr["out_s"][:3][None, :, None, None] + lyr["out_b"][:3][None, :, None, None]
                if rgb is not None:
                    cur = cur + F.interpolate(rgb, scale_factor=2, mode="bilinear", align_corners=False)
                rgb = cur
        imgs = (rgb * 0.5 + 0.5).clamp(0.0, 1.0)
        if out_size != imgs.shape[-1]:
            imgs = F.interpolate(imgs, size=(out_size, out_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        return (imgs.permute(0, 2, 3, 1).numpy() * 255.0 + 0.5).astype(np.uint8)


def build_walk_latents(seeds_tensor: torch.Tensor, key_indices: list[int], frames_per_key: int, psi: float = 0.70) -> torch.Tensor:
    """Periodic Catmull-Rom cubic spline with variance-preserving norm matching for seamless looping."""
    keys = seeds_tensor[key_indices] * psi  # (M, K)
    M = keys.shape[0]
    norms = torch.linalg.norm(keys, dim=-1, keepdim=True).clamp(min=1e-6)
    vecs = []
    for i in range(M):
        p0 = keys[(i - 1) % M]
        p1 = keys[i]
        p2 = keys[(i + 1) % M]
        p3 = keys[(i + 2) % M]
        n1 = norms[i]
        n2 = norms[(i + 1) % M]
        for f in range(frames_per_key):
            u = f / float(frames_per_key)
            u2 = u * u
            u3 = u2 * u
            raw = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * u
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
            )
            tgt_n = (1.0 - u) * n1 + u * n2
            cur_n = torch.linalg.norm(raw).clamp(min=1e-6)
            vecs.append(raw * (tgt_n / cur_n))
    return torch.stack(vecs, dim=0)


def render_mp4(renderer: FastStyleGANRenderer, walk_vecs: torch.Tensor, out_mp4: str, fps: int = 30, size: int = 512, batch_size: int = 32) -> None:
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{size}x{size}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "slow", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out_mp4,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    n = walk_vecs.shape[0]
    for i in range(0, n, batch_size):
        frames = renderer.forward_latents(walk_vecs[i : i + batch_size], out_size=size)
        proc.stdin.write(np.ascontiguousarray(frames).tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with status {rc} for {out_mp4}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", default="/home/deer/projects/stylegan/models/animefaces_glsl_final.zip")
    ap.add_argument("--out-root", default="/home/deer/projects/stylegan/outputs/animefaces-512-bitrot")
    ap.add_argument("--qualities", nargs="+", type=int, default=[89, 88, 87, 86, 85])
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--sec-per-key", type=float, default=1.5)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--psi", type=float, default=0.70)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    torch.set_num_threads(min(20, os.cpu_count() or 8))
    payload = sf.load_bin_bytes(args.bin)
    wtex_clean, layout = sf.parse_and_pack(payload)
    f24_y0 = layout["f24_y0"]

    frames_per_key = int(round(args.fps * args.sec_per_key))
    t_start = time.time()

    for q in args.qualities:
        tq = time.time()
        q_dir = os.path.join(args.out_root, f"Q{q}")
        os.makedirs(q_dir, exist_ok=True)
        wt_q = apply_gpu_jpeg_full_disk(wtex_clean, f24_y0, q)
        renderer = FastStyleGANRenderer(wt_q, layout)

        # 1. Render 16 curated latent images
        seed_vecs = renderer.seeds[IMAGE_SEEDS] * args.psi
        imgs = renderer.forward_latents(seed_vecs, out_size=args.size)
        for idx, s in enumerate(IMAGE_SEEDS):
            img_path = os.path.join(q_dir, f"animefaces-512-bitrot-Q{q}-seed{s:02d}.png")
            Image.fromarray(imgs[idx]).save(img_path)

        # 2. Render seamless looping latent walk video
        walk_vecs = build_walk_latents(renderer.seeds, WALK_SEEDS, frames_per_key=frames_per_key, psi=args.psi)
        mp4_path = os.path.join(q_dir, f"animefaces-512-bitrot-Q{q}-walk.mp4")
        render_mp4(renderer, walk_vecs, mp4_path, fps=args.fps, size=args.size, batch_size=args.batch_size)
        sz_mb = os.path.getsize(mp4_path) / 1e6
        print(f"Q={q}: wrote {len(IMAGE_SEEDS)} PNGs + {mp4_path} ({walk_vecs.shape[0]} frames, {sz_mb:.2f} MB) in {time.time() - tq:.1f}s", flush=True)

    print(f"ALL DONE in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
