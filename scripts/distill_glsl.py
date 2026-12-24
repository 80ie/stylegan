#!/usr/bin/env python3
"""Reusable StyleGAN2/3 -> Hybrid WebGL2 GLSL v2 distillation & export script.

Runs directly on Colab (via `colab exec -s <name> -f scripts/distill_glsl.py`) or locally.
Uses the exact v2 HybridGLSLStyleGAN2 architecture, binary format, and WebGL2 GLSL shaders
from notebooks/lsundog_glsl_distill.ipynb.
"""
import argparse
import base64
import copy
import json
import math
import os
import struct
import subprocess
import sys
import time
import types
import urllib.request
import zipfile

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

TEACHER_CATALOG = {
    "afhqdog-512": (
        "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/afhqdog.pkl",
        0.70,
    ),
    "afhqv2-512-sg3": (
        "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/"
        "stylegan3-t-afhqv2-512x512.pkl",
        0.70,
    ),
    "lsundog-256": (
        "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/"
        "stylegan2-lsundog-256x256.pkl",
        0.65,
    ),
    "ffhq-256": (
        "https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/"
        "stylegan2-ffhq-256x256.pkl",
        0.70,
    ),
    "metfaces-1024": (
        "https://nvlabs-fi-cdn.nvidia.com/stylegan2-ada-pytorch/pretrained/metfaces.pkl",
        0.70,
    ),
}

PRESET_SPECS = {
    "hybrid_compact": dict(channels=(128, 128, 128, 128, 64, 32, 32), dense_up_to=32),
    "hybrid_hq":      dict(channels=(192, 192, 192, 192, 96, 64, 32), dense_up_to=32),
    "full_dense":     dict(channels=(128, 128, 128, 128, 64, 32, 16), dense_up_to=256),
    "tiny":           dict(channels=(128, 128, 128, 128, 64, 32, 16), dense_up_to=8),
}


def setup_stylegan3_loader(sg3_dir: str, try_cuda_ops: bool = True):
    if not os.path.isdir(sg3_dir):
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/NVlabs/stylegan3.git", sg3_dir],
            check=True,
        )
    if sg3_dir not in sys.path:
        sys.path.insert(0, sg3_dir)

    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        from packaging.version import parse as _parse_version
        _pr = types.ModuleType("pkg_resources")
        _pr.parse_version = _parse_version
        sys.modules["pkg_resources"] = _pr

    from torch_utils.ops import bias_act, upfirdn2d, conv2d_gradfix, filtered_lrelu

    # Compile & inject fused CUDA ops directly via torch.utils.cpp_extension.load()
    # (bypasses StyleGAN3's 2021 custom_ops.py subdir import issue on Python 3.13 / PyTorch 2.x).
    if try_cuda_ops:
        try:
            import torch.utils.cpp_extension as ce
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
            ops_dir = os.path.join(sg3_dir, "torch_utils", "ops")
            cflags = ["--use_fast_math", "--allow-unsupported-compiler"]
            ba_mod = ce.load(
                name="bias_act_plugin_v2",
                sources=[os.path.join(ops_dir, "bias_act.cpp"), os.path.join(ops_dir, "bias_act.cu")],
                extra_cuda_cflags=cflags,
                verbose=False,
            )
            uf_mod = ce.load(
                name="upfirdn2d_plugin_v2",
                sources=[os.path.join(ops_dir, "upfirdn2d.cpp"), os.path.join(ops_dir, "upfirdn2d.cu")],
                extra_cuda_cflags=cflags,
                verbose=False,
            )
            bias_act._plugin = ba_mod
            bias_act._init = lambda: True
            upfirdn2d._plugin = uf_mod
            upfirdn2d._init = lambda: True
            conv2d_gradfix.enabled = False
            try:
                fl_mod = ce.load(
                    name="filtered_lrelu_plugin_v2",
                    sources=[
                        os.path.join(ops_dir, "filtered_lrelu.cpp"),
                        os.path.join(ops_dir, "filtered_lrelu_wr.cu"),
                        os.path.join(ops_dir, "filtered_lrelu_rd.cu"),
                        os.path.join(ops_dir, "filtered_lrelu_ns.cu"),
                    ],
                    extra_cuda_cflags=cflags,
                    verbose=False,
                )
                filtered_lrelu._plugin = fl_mod
                filtered_lrelu._init = lambda: True
                print("StyleGAN3 fused CUDA ops (bias_act + upfirdn2d + filtered_lrelu) ENABLED!", flush=True)
            except Exception as fl_exc:
                filtered_lrelu._init = lambda: False
                print(
                    f"StyleGAN2 fused CUDA ops (bias_act + upfirdn2d) ENABLED! "
                    f"(filtered_lrelu fallback: {fl_exc})",
                    flush=True,
                )
            return
        except Exception as exc:
            print(f"Fused CUDA ops unavailable ({exc}); using pure-PyTorch ref ops.", flush=True)

    bias_act._init = lambda: False
    upfirdn2d._init = lambda: False
    filtered_lrelu._init = lambda: False
    conv2d_gradfix.enabled = False


class TeacherWrapper:
    def __init__(self, G, student_num_ws: int = 14, out_res: int = 256, class_idx: int = -1):
        self.G = G
        self.z_dim = int(G.z_dim)
        self.w_dim = int(G.w_dim)
        self.c_dim = int(G.c_dim)
        self.t_num_ws = int(G.num_ws)
        self.t_res = int(G.img_resolution)
        self.student_num_ws = int(student_num_ws)
        self.out_res = int(out_res)
        self.class_idx = int(class_idx)
        self.is_sg2 = hasattr(G.synthesis, "b4")
        self.ws_map_idx = torch.linspace(0, self.t_num_ws - 1, self.student_num_ws).round().long()

    def sample_labels(self, batch_size: int, device: torch.device, generator=None):
        if self.c_dim <= 0:
            return None
        if self.class_idx >= 0:
            idx = torch.full((batch_size,), self.class_idx, dtype=torch.long, device=device)
        else:
            idx = torch.randint(0, self.c_dim, (batch_size,), generator=generator, device=device)
        return F.one_hot(idx, num_classes=self.c_dim).float()

    @torch.no_grad()
    def map_w(self, z: torch.Tensor, c=None, truncation_psi: float = 1.0) -> torch.Tensor:
        return self.G.mapping(z, c, truncation_psi=truncation_psi)

    def to_student_ws(self, ws_teacher: torch.Tensor) -> torch.Tensor:
        return ws_teacher[:, self.ws_map_idx.to(ws_teacher.device), :]

    @torch.no_grad()
    def synthesize_256(self, ws_teacher: torch.Tensor, max_chunk: int = 8) -> torch.Tensor:
        use_fp32 = self.t_res <= 256
        kwargs = {"force_fp32": use_fp32}
        if self.is_sg2:
            kwargs["noise_mode"] = "const"
        # Chunk to <=8 images so StyleGAN3 512px 2x-upsampled buffers stay below upfirdn2d's INT32 numel limit.
        outs = []
        for i in range(0, ws_teacher.shape[0], max_chunk):
            img = self.G.synthesis(ws_teacher[i : i + max_chunk], **kwargs).float()
            if img.shape[-1] != self.out_res:
                img = F.interpolate(img, size=(self.out_res, self.out_res), mode="area")
            outs.append(img.clamp(-1.0, 1.0))
        return torch.cat(outs, dim=0)


class EqLinear(nn.Module):
    """Exact StyleGAN2 equalized-LR linear layer (lr_mul=1.0 for synthesis affine layers)."""

    def __init__(self, in_features: int, out_features: int, bias_init: float = 1.0, lr_mul: float = 1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.25)
        self.weight_scale = lr_mul / math.sqrt(in_features)
        self.bias = nn.Parameter(torch.full((out_features,), bias_init / lr_mul))
        self.bias_scale = lr_mul

    def effective_w(self) -> torch.Tensor:
        return self.weight * self.weight_scale

    def effective_b(self) -> torch.Tensor:
        return self.bias * self.bias_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_w(), self.effective_b())


class DenseModConv3x3Layer(nn.Module):
    def __init__(self, cin: int, cout: int, w_dim: int, upsample: bool = False):
        super().__init__()
        assert cin % 4 == 0 and cout % 4 == 0
        self.cin = cin
        self.cout = cout
        self.w_dim = w_dim
        self.upsample = upsample
        self.weight = nn.Parameter(torch.randn(cout, cin, 3, 3))
        self.w_scale = 1.0 / math.sqrt(cin * 9)
        self.bias = nn.Parameter(torch.zeros(cout))
        self.affine = EqLinear(w_dim, cin, bias_init=1.0, lr_mul=1.0)

    def effective_w(self) -> torch.Tensor:
        return self.weight * self.w_scale

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        s = self.affine(w)
        W = self.effective_w()
        M = W.pow(2).sum(dim=(2, 3))
        d = torch.rsqrt((s * s) @ M.t() + 1e-8)
        y = F.conv2d(x * s[:, :, None, None], W, padding=1)
        y = y * d[:, :, None, None] + self.bias[None, :, None, None]
        return F.leaky_relu(y, 0.2) * math.sqrt(2.0)


class DWModPWLayer(nn.Module):
    def __init__(self, cin: int, cout: int, w_dim: int, upsample: bool = False):
        super().__init__()
        assert cin % 4 == 0 and cout % 4 == 0
        self.cin = cin
        self.cout = cout
        self.w_dim = w_dim
        self.upsample = upsample
        dw = torch.randn(cin, 1, 3, 3) * 0.25
        dw[:, :, 1, 1] += 0.5
        self.dw_weight = nn.Parameter(dw)
        self.pw_weight = nn.Parameter(torch.randn(cout, cin))
        self.pw_scale = 1.0 / math.sqrt(cin)
        self.pw_bias = nn.Parameter(torch.zeros(cout))
        self.affine = EqLinear(w_dim, cin, bias_init=1.0, lr_mul=1.0)

    def normalized_dw(self) -> torch.Tensor:
        norm = self.dw_weight.pow(2).sum(dim=(2, 3), keepdim=True).add(1e-8).sqrt()
        return self.dw_weight / norm

    def effective_pw(self) -> torch.Tensor:
        return self.pw_weight * self.pw_scale

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.conv2d(x, self.normalized_dw(), padding=1, groups=self.cin)
        s = self.affine(w)
        W = self.effective_pw()
        d = torch.rsqrt((s * s) @ (W * W).t() + 1e-8)
        y = F.conv2d(x * s[:, :, None, None], W[:, :, None, None])
        y = y * d[:, :, None, None] + self.pw_bias[None, :, None, None]
        return F.leaky_relu(y, 0.2) * math.sqrt(2.0)


class ModToRGBLayer(nn.Module):
    def __init__(self, cin: int, w_dim: int):
        super().__init__()
        assert cin % 4 == 0
        self.cin = cin
        self.w_dim = w_dim
        self.weight = nn.Parameter(torch.randn(3, cin))
        self.w_scale = 1.0 / math.sqrt(cin)
        self.bias = nn.Parameter(torch.zeros(3))
        self.affine = EqLinear(w_dim, cin, bias_init=1.0, lr_mul=1.0)

    def effective_w(self) -> torch.Tensor:
        return self.weight * self.w_scale

    def forward(self, x: torch.Tensor, w: torch.Tensor, prev_rgb: torch.Tensor = None) -> torch.Tensor:
        s = self.affine(w)
        W = self.effective_w()
        y = F.conv2d(x * s[:, :, None, None], W[:, :, None, None], bias=self.bias)
        if prev_rgb is not None:
            y = y + F.interpolate(prev_rgb, scale_factor=2, mode="bilinear", align_corners=False)
        return y


class HybridGLSLStyleGAN2(nn.Module):
    def __init__(self, channels=(192, 192, 192, 192, 96, 64, 32), dense_up_to: int = 32, w_dim: int = 512):
        super().__init__()
        self.channels = list(channels)
        self.dense_up_to = int(dense_up_to)
        self.resolutions = [4 * (2 ** i) for i in range(len(channels))]
        self.w_dim = w_dim
        self.num_ws = len(channels) * 2
        self.const4x4 = nn.Parameter(torch.randn(1, channels[0], 4, 4))

        self.blocks = nn.ModuleList()
        prev_c = channels[0]
        for i, (res, c) in enumerate(zip(self.resolutions, self.channels)):
            LayerCls = DenseModConv3x3Layer if res <= self.dense_up_to else DWModPWLayer
            block = nn.ModuleDict()
            if i == 0:
                block["conv0"] = LayerCls(prev_c, c, w_dim, upsample=False)
            else:
                block["conv0"] = LayerCls(prev_c, c, w_dim, upsample=True)
                block["conv1"] = LayerCls(c, c, w_dim, upsample=False)
            block["torgb"] = ModToRGBLayer(c, w_dim)
            self.blocks.append(block)
            prev_c = c

    def forward(self, ws: torch.Tensor, return_multiscale: bool = False):
        if ws.ndim == 2:
            ws = ws[:, None, :].expand(-1, self.num_ws, -1)
        x = self.const4x4.expand(ws.shape[0], -1, -1, -1)
        rgb = None
        ms_rgbs = {}
        w_idx = 0
        for i, (res, block) in enumerate(zip(self.resolutions, self.blocks)):
            if i == 0:
                x = block["conv0"](x, ws[:, w_idx])
                w_idx += 1
                rgb = block["torgb"](x, ws[:, w_idx], None)
            else:
                x = block["conv0"](x, ws[:, w_idx])
                w_idx += 1
                x = block["conv1"](x, ws[:, w_idx])
                w_idx += 1
                rgb = block["torgb"](x, ws[:, w_idx], rgb)
            if return_multiscale and res in (16, 32, 64, 128):
                ms_rgbs[res] = rgb
        if return_multiscale:
            return rgb, ms_rgbs
        return rgb

    def estimate_gflops(self) -> float:
        macs = 0
        prev_c = self.channels[0]
        for i, (r, c) in enumerate(zip(self.resolutions, self.channels)):
            convs = [(prev_c, c)] if i == 0 else [(prev_c, c), (c, c)]
            for cin, cout in convs:
                macs += r * r * (cin * cout * 9 if r <= self.dense_up_to else cin * 9 + cin * cout)
            macs += r * r * c * 3
            prev_c = c
        return 2.0 * macs / 1e9


class FallbackPatchDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(3, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(128, 256, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(256, 512, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(512, 1, 3, 1, 1)),
        )

    def forward(self, x: torch.Tensor, c=None, force_fp32: bool = False) -> torch.Tensor:
        return self.net(x)


class DiscriminatorAdapter(nn.Module):
    def __init__(self, teacher_D, use_teacher_d: bool = True):
        super().__init__()
        if use_teacher_d and teacher_D is not None and int(teacher_D.img_resolution) <= 512:
            self.D = copy.deepcopy(teacher_D).train().requires_grad_(True)
            self.d_res = int(teacher_D.img_resolution)
            self.is_teacher_d = True
        else:
            self.D = FallbackPatchDiscriminator()
            self.d_res = 256
            self.is_teacher_d = False

    def forward(self, img_256: torch.Tensor, c=None, force_fp32: bool = False) -> torch.Tensor:
        x = img_256
        if x.shape[-1] != self.d_res:
            x = F.interpolate(x, size=(self.d_res, self.d_res), mode="bilinear", align_corners=False)
        if self.is_teacher_d:
            with torch.amp.autocast("cuda", enabled=False):
                c_f32 = c.float() if c is not None else None
                return self.D(x.float(), c_f32, force_fp32=force_fp32)
        return self.D(x)


class PerceptualLoss(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.use_lpips = False
        try:
            import lpips
            self.fn = lpips.LPIPS(net="vgg").eval().requires_grad_(False).to(device)
            self.use_lpips = True
            print("Perceptual loss: LPIPS (VGG)", flush=True)
        except Exception as exc:
            print(f"lpips unavailable ({exc}); falling back to torchvision VGG16.", flush=True)
            from torchvision.models import vgg16, VGG16_Weights
            feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features.eval().requires_grad_(False).to(device)
            self.slices = nn.ModuleList([feats[:4], feats[4:9], feats[9:16], feats[16:23]])
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None])
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None])

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.use_lpips:
            return self.fn(pred, target).mean()
        x = (pred * 0.5 + 0.5 - self.mean) / self.std
        y = (target * 0.5 + 0.5 - self.mean) / self.std
        loss = pred.new_tensor(0.0)
        for sl in self.slices:
            x = sl(x)
            with torch.no_grad():
                y = sl(y)
            loss = loss + F.l1_loss(x, y)
        return loss * 0.25


def save_comparison_grid(teacher_imgs: torch.Tensor, student_imgs: torch.Tensor, path: str):
    """Saves 4-column top=Teacher, bottom=Student comparison PNG."""
    t_u8 = ((teacher_imgs[:4].detach().float().cpu().clamp(-1, 1) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
    s_u8 = ((student_imgs[:4].detach().float().cpu().clamp(-1, 1) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
    t_row = torch.cat([t_u8[i] for i in range(4)], dim=2)  # (3, 256, 1024)
    s_row = torch.cat([s_u8[i] for i in range(4)], dim=2)  # (3, 256, 1024)
    grid = torch.cat([t_row, s_row], dim=1).permute(1, 2, 0).numpy()  # (512, 1024, 3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(grid).save(path)


def quantize_rows_u8(mat: np.ndarray):
    mat = mat.astype(np.float32)
    flat = mat.reshape(mat.shape[0], -1)
    max_abs = np.max(np.abs(flat), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(flat / scales[:, None]), -127, 127).astype(np.int32)
    scales = np.where(max_abs > 1e-12, scales, 0.0).astype(np.float32)
    return (q + 128).astype(np.uint8).reshape(mat.shape), scales


def export_glsl_binary_v2(
    model: HybridGLSLStyleGAN2,
    w_mean: np.ndarray,
    V: np.ndarray,
    pca_stds: np.ndarray,
    seeds_pca: np.ndarray,
    run_name: str,
    preset: str,
    default_psi: float,
):
    model.eval()
    k_pca = V.shape[1]
    layers_meta = []
    dense_q_chunks, dense_s_chunks, dense_b_chunks = [], [], []
    dw_chunks, pw_q_chunks, pw_s_chunks, pw_b_chunks = [], [], [], []
    aff_q_chunks, aff_s_chunks, aff_b_chunks = [], [], []
    dense_row = dw_row = pw_row = max_dense_cin = max_pw_cin = w_idx = 0

    with torch.no_grad():
        const4x4 = model.const4x4[0].detach().cpu().numpy().astype(np.float16)
        for i, (res, block) in enumerate(zip(model.resolutions, model.blocks)):
            convs = [block["conv0"]] if i == 0 else [block["conv0"], block["conv1"]]
            for layer in convs:
                A = layer.affine.effective_w().detach().cpu().numpy().astype(np.float32)
                b = layer.affine.effective_b().detach().cpu().numpy().astype(np.float32)
                aff_u8, aff_sc = quantize_rows_u8(A @ V)
                aff_q_chunks.append(aff_u8.reshape(-1))
                aff_s_chunks.append(aff_sc)
                aff_b_chunks.append((A @ w_mean + b).astype(np.float32))

                if isinstance(layer, DenseModConv3x3Layer):
                    W = layer.effective_w().permute(0, 2, 3, 1).detach().cpu().numpy().astype(np.float32)
                    W_u8, W_sc = quantize_rows_u8(W)
                    dense_q_chunks.append(W_u8.reshape(-1))
                    dense_s_chunks.append(W_sc)
                    dense_b_chunks.append(layer.bias.detach().cpu().numpy().astype(np.float32))
                    layers_meta.append({
                        "kind": "dense", "block": i, "res": res, "upsample": bool(layer.upsample),
                        "cin": layer.cin, "cout": layer.cout, "w_idx": w_idx, "dense_row": dense_row,
                    })
                    dense_row += (layer.cout // 4) * 3
                    max_dense_cin = max(max_dense_cin, layer.cin)
                else:
                    dw = layer.normalized_dw().squeeze(1).detach().cpu().numpy().astype(np.float16)
                    pw = layer.effective_pw().detach().cpu().numpy().astype(np.float32)
                    pw_u8, pw_sc = quantize_rows_u8(pw)
                    dw_chunks.append(dw.reshape(-1))
                    pw_q_chunks.append(pw_u8.reshape(-1))
                    pw_s_chunks.append(pw_sc)
                    pw_b_chunks.append(layer.pw_bias.detach().cpu().numpy().astype(np.float32))
                    layers_meta.append({
                        "kind": "dw_pw", "block": i, "res": res, "upsample": bool(layer.upsample),
                        "cin": layer.cin, "cout": layer.cout, "w_idx": w_idx, "dw_row": dw_row, "pw_row": pw_row,
                    })
                    dw_row += layer.cin // 4
                    pw_row += layer.cout // 4
                    max_pw_cin = max(max_pw_cin, layer.cin)
                w_idx += 1

            torgb = block["torgb"]
            W_rgb = np.zeros((4, torgb.cin), dtype=np.float32)
            W_rgb[:3, :] = torgb.effective_w().detach().cpu().numpy().astype(np.float32)
            b_rgb = np.zeros((4,), dtype=np.float32)
            b_rgb[:3] = torgb.bias.detach().cpu().numpy().astype(np.float32)
            A = torgb.affine.effective_w().detach().cpu().numpy().astype(np.float32)
            b = torgb.affine.effective_b().detach().cpu().numpy().astype(np.float32)
            pw_u8, pw_sc = quantize_rows_u8(W_rgb)
            aff_u8, aff_sc = quantize_rows_u8(A @ V)
            pw_q_chunks.append(pw_u8.reshape(-1))
            pw_s_chunks.append(pw_sc)
            pw_b_chunks.append(b_rgb)
            aff_q_chunks.append(aff_u8.reshape(-1))
            aff_s_chunks.append(aff_sc)
            aff_b_chunks.append((A @ w_mean + b).astype(np.float32))
            layers_meta.append({
                "kind": "torgb", "block": i, "res": res, "cin": torgb.cin, "cout": 4,
                "w_idx": w_idx, "pw_row": pw_row,
            })
            pw_row += 1
            max_pw_cin = max(max_pw_cin, torgb.cin)

    def cat_bytes(chunks, dtype):
        return np.concatenate(chunks).astype(dtype).tobytes() if chunks else b""

    blobs = [
        ("const4x4", const4x4.tobytes()),
        ("dense_weights_q", cat_bytes(dense_q_chunks, np.uint8)),
        ("dense_scales", cat_bytes(dense_s_chunks, np.float32)),
        ("dense_biases", cat_bytes(dense_b_chunks, np.float32)),
        ("dw_weights", cat_bytes(dw_chunks, np.float16)),
        ("pw_weights_q", cat_bytes(pw_q_chunks, np.uint8)),
        ("pw_scales", cat_bytes(pw_s_chunks, np.float32)),
        ("pw_biases", cat_bytes(pw_b_chunks, np.float32)),
        ("aff_weights_q", cat_bytes(aff_q_chunks, np.uint8)),
        ("aff_scales", cat_bytes(aff_s_chunks, np.float32)),
        ("aff_biases", cat_bytes(aff_b_chunks, np.float32)),
        ("pca_stds", pca_stds.astype(np.float32).tobytes()),
        ("seeds_pca", seeds_pca.astype(np.float16).tobytes()),
    ]
    offsets, padded = {}, []
    cur = 0
    for name, b in blobs:
        pad = (4 - (cur % 4)) % 4
        if pad:
            padded.append(b"\x00" * pad)
            cur += pad
        offsets[name] = [cur, len(b)]
        padded.append(b)
        cur += len(b)

    meta = {
        "version": 2, "run_name": run_name, "preset": preset,
        "resolutions": model.resolutions, "channels": model.channels,
        "dense_up_to": model.dense_up_to, "num_ws": model.num_ws,
        "k_pca": int(k_pca), "num_seeds": int(seeds_pca.shape[0]),
        "default_psi": float(default_psi),
        "dense_rows": dense_row, "dw_rows": dw_row, "pw_rows": pw_row,
        "max_cin": max(model.channels), "max_dense_cin": max_dense_cin, "max_pw_cin": max_pw_cin,
        "layers": layers_meta, "offsets": offsets,
    }
    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    hdr += b" " * ((4 - ((4 + len(hdr)) % 4)) % 4)
    return struct.pack("<I", len(hdr)) + hdr + b"".join(padded), meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="afhqdog-512")
    p.add_argument("--preset", default="hybrid_hq", choices=list(PRESET_SPECS))
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr-g", type=float, default=1.5e-3)
    p.add_argument("--lr-g-min", type=float, default=1.5e-4)
    p.add_argument("--lr-d", type=float, default=1e-4)
    p.add_argument("--gan-start", type=int, default=1000)
    p.add_argument("--gan-weight", type=float, default=0.05)
    p.add_argument("--d-every", type=int, default=2, help="Run D update every N steps (saves ~35% wall time)")
    p.add_argument("--d-batch", type=int, default=8, help="Sub-batch size for D forward/backward (divisible by 4)")
    p.add_argument("--r1-gamma", type=float, default=2.0)
    p.add_argument("--r1-interval", type=int, default=16)
    p.add_argument("--psi-min", type=float, default=0.40)
    p.add_argument("--psi-max", type=float, default=0.85)
    p.add_argument("--k-pca", type=int, default=128)
    p.add_argument("--num-seeds", type=int, default=256)
    p.add_argument("--class-idx", type=int, default=-1)
    p.add_argument("--vis-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=5000)
    p.add_argument("--log-every", type=int, default=250)
    p.add_argument("--base-dir", default="/content/stylegan_glsl")
    p.add_argument("--sg3-dir", default="/content/stylegan3")
    p.add_argument("--no-teacher-d", action="store_true")
    p.add_argument("--no-cuda-ops", action="store_true")
    p.add_argument("--export-only", action="store_true")
    args = p.parse_args()

    assert args.batch % 4 == 0, "--batch must be divisible by 4"
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "lpips"], check=False)
    setup_stylegan3_loader(args.sg3_dir, try_cuda_ops=(not args.no_cuda_ops))
    import legacy

    device = torch.device("cuda")
    # Require native hardware bf16 Tensor Cores (Ampere+ sm_80); Turing T4 (sm_75) is 3-5x faster in fp16.
    has_native_bf16 = torch.cuda.get_device_capability(device)[0] >= 8 and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | AMP: {amp_dtype}", flush=True)

    if args.teacher in TEACHER_CATALOG:
        teacher_source, default_psi = TEACHER_CATALOG[args.teacher]
        teacher_slug = args.teacher
    else:
        teacher_source = args.teacher
        default_psi = 0.70
        teacher_slug = os.path.splitext(os.path.basename(teacher_source.split("?")[0]))[0]

    run_name = f"{teacher_slug}_{args.preset}"
    cache_dir = os.path.join(args.base_dir, "_teacher_cache")
    out_dir = os.path.join(args.base_dir, run_name)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    if teacher_source.startswith(("http://", "https://")):
        fname = os.path.basename(teacher_source.split("?")[0]) or f"{teacher_slug}.pkl"
        teacher_pkl = os.path.join(cache_dir, fname)
        if not os.path.exists(teacher_pkl):
            print(f"Downloading {teacher_source} -> {teacher_pkl} ...", flush=True)
            urllib.request.urlretrieve(teacher_source, teacher_pkl)
    else:
        teacher_pkl = teacher_source

    with open(teacher_pkl, "rb") as f:
        pkl = legacy.load_network_pkl(f)
    teacher_G = pkl["G_ema"].eval().requires_grad_(False).to(device)
    teacher_D_raw = pkl.get("D", None)
    del pkl

    spec = PRESET_SPECS[args.preset]
    teacher = TeacherWrapper(teacher_G, student_num_ws=len(spec["channels"]) * 2, out_res=256, class_idx=args.class_idx)
    student = HybridGLSLStyleGAN2(channels=spec["channels"], dense_up_to=spec["dense_up_to"], w_dim=teacher.w_dim).to(device)
    student_ema = copy.deepcopy(student).eval().requires_grad_(False)
    disc = DiscriminatorAdapter(teacher_D_raw, use_teacher_d=(not args.no_teacher_d)).to(device)
    del teacher_D_raw
    perc_loss_fn = PerceptualLoss(device)

    syn_params = sum(p.numel() for n, p in student.named_parameters() if "affine" not in n)
    print(
        f"Run: {run_name} | Teacher: {teacher.t_res}px ({'SG2' if teacher.is_sg2 else 'SG3'}) | "
        f"Student: {syn_params/1e6:.2f}M syn, {student.estimate_gflops():.2f} GFLOPs | "
        f"D: {'teacher '+str(disc.d_res)+'px' if disc.is_teacher_d else 'PatchGAN'}",
        flush=True,
    )

    val_rng = torch.Generator(device=device).manual_seed(2026)
    val_z = torch.randn(8, teacher.z_dim, generator=val_rng, device=device)
    val_c = teacher.sample_labels(8, device=device, generator=val_rng)
    with torch.no_grad():
        val_ws_untrunc = teacher.map_w(val_z, val_c, truncation_psi=1.0)
        val_ws_t = teacher.map_w(val_z, val_c, truncation_psi=default_psi)
        val_ws_s = teacher.to_student_ws(val_ws_t)
        val_teacher_imgs = teacher.synthesize_256(val_ws_t)

    ckpt_path = os.path.join(out_dir, f"student_{args.preset}_v2_ckpt.pt")
    opt_g = torch.optim.Adam(student.parameters(), lr=args.lr_g, betas=(0.0, 0.99))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr_d, betas=(0.0, 0.99))
    scaler_g = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    scaler_d = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_step = 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        student.load_state_dict(ckpt["student"])
        student_ema.load_state_dict(ckpt["student_ema"])
        opt_g.load_state_dict(ckpt["opt_g"])
        if ckpt.get("disc") is not None:
            disc.load_state_dict(ckpt["disc"])
            opt_d.load_state_dict(ckpt["opt_d"])
        start_step = int(ckpt["step"])
        print(f"Resumed from {ckpt_path} at step {start_step}/{args.steps}", flush=True)

    for pg in opt_g.param_groups:
        pg.setdefault("initial_lr", args.lr_g)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_g, T_max=max(args.steps, start_step + 1), eta_min=args.lr_g_min, last_epoch=start_step - 1
    )

    ms_weights = {16: 0.05, 32: 0.10, 64: 0.15, 128: 0.20}
    d_fp32 = disc.d_res <= 256
    d_bs = min(args.d_batch, args.batch)
    assert d_bs % 4 == 0, "--d-batch must be divisible by 4"

    def save_ckpt(step_now: int):
        torch.save(
            {
                "version": 2, "run_name": run_name, "step": step_now,
                "channels": list(spec["channels"]), "dense_up_to": spec["dense_up_to"],
                "student": student.state_dict(), "student_ema": student_ema.state_dict(),
                "opt_g": opt_g.state_dict(), "disc": disc.state_dict(), "opt_d": opt_d.state_dict(),
            },
            ckpt_path,
        )

    if not args.export_only:
        t0 = time.time()
        student.train()
        disc.train()
        last_d_real = last_d_fake = 0.0

        for step in range(start_step + 1, args.steps + 1):
            with torch.no_grad():
                z1 = torch.randn(args.batch, teacher.z_dim, device=device)
                c_lbl = teacher.sample_labels(args.batch, device=device)
                psi = float(
                    np.random.uniform(args.psi_min, args.psi_max)
                    if np.random.rand() < 0.90
                    else np.random.uniform(args.psi_max, min(1.0, args.psi_max + 0.15))
                )
                ws_t = teacher.map_w(z1, c_lbl, truncation_psi=psi)
                if np.random.rand() < 0.30:
                    z2 = torch.randn(args.batch, teacher.z_dim, device=device)
                    ws_t2 = teacher.map_w(z2, c_lbl, truncation_psi=psi)
                    cut = int(np.random.randint(2, teacher.t_num_ws - 2))
                    ws_t = torch.cat([ws_t[:, :cut], ws_t2[:, cut:]], dim=1)
                target = teacher.synthesize_256(ws_t)
                ws_s = teacher.to_student_ws(ws_t)

            # G step
            use_gan = step >= args.gan_start
            disc.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred, ms_rgbs = student(ws_s, return_multiscale=True)
                loss_l1 = F.l1_loss(pred, target)
                loss_ms = sum(
                    ms_weights[r] * F.l1_loss(rgb_r, F.interpolate(target, size=(r, r), mode="area"))
                    for r, rgb_r in ms_rgbs.items()
                )
                loss_perc = perc_loss_fn(pred.clamp(-1.5, 1.5), target)
                if use_gan:
                    c_d = c_lbl[:d_bs] if c_lbl is not None else None
                    loss_adv = F.softplus(-disc(pred[:d_bs].clamp(-1.5, 1.5), c_d, force_fp32=d_fp32)).mean() * args.gan_weight
                else:
                    loss_adv = pred.new_tensor(0.0)
                loss_g = loss_l1 + loss_perc + 0.25 * loss_ms + loss_adv

            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(loss_g).backward()
            scaler_g.unscale_(opt_g)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            scaler_g.step(opt_g)
            scaler_g.update()
            sched_g.step()

            ema_beta = min(0.999, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p_cur in zip(student_ema.parameters(), student.parameters()):
                    p_ema.lerp_(p_cur.detach(), 1.0 - ema_beta)

            # D step (every d_every steps on d_bs sub-batch + lazy R1)
            if step >= max(1, args.gan_start - 200) and (step % args.d_every == 0):
                disc.requires_grad_(True)
                opt_d.zero_grad(set_to_none=True)
                c_d = c_lbl[:d_bs] if c_lbl is not None else None
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out_r = disc(target[:d_bs], c_d, force_fp32=d_fp32)
                    loss_dr = F.softplus(-out_r).mean()
                scaler_d.scale(loss_dr).backward()
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out_f = disc(pred[:d_bs].detach().clamp(-1.5, 1.5), c_d, force_fp32=d_fp32)
                    loss_df = F.softplus(out_f).mean()
                scaler_d.scale(loss_df).backward()
                last_d_real = float(out_r.detach().mean().item())
                last_d_fake = float(out_f.detach().mean().item())
                scaler_d.unscale_(opt_d)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
                scaler_d.step(opt_d)
                scaler_d.update()

                if step % args.r1_interval == 0 and args.r1_gamma > 0.0:
                    opt_d.zero_grad(set_to_none=True)
                    r1_bs = 4 if disc.d_res >= 512 else min(8, args.batch)
                    real_r1 = target[:r1_bs].detach().float().requires_grad_(True)
                    c_r1 = c_lbl[:r1_bs] if c_lbl is not None else None
                    with torch.amp.autocast("cuda", enabled=False):
                        d_r1 = disc(real_r1, c_r1, force_fp32=d_fp32)
                        r1_grads = torch.autograd.grad(
                            outputs=[d_r1.sum()], inputs=[real_r1], create_graph=True, only_inputs=True
                        )[0]
                        loss_r1 = (0.5 * args.r1_gamma * args.r1_interval) * r1_grads.square().sum([1, 2, 3]).mean()
                    loss_r1.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 10.0)
                    opt_d.step()
                    opt_d.zero_grad(set_to_none=True)

            if step % args.log_every == 0 or step == 1 or step == args.steps:
                elapsed = time.time() - t0
                sps = (step - start_step) / max(elapsed, 1e-3)
                eta = (args.steps - step) / max(sps, 1e-3) / 60.0
                student_ema.eval()
                with torch.no_grad():
                    val_pred = student_ema(val_ws_s).clamp(-1, 1)
                    val_l1 = float(F.l1_loss(val_pred, val_teacher_imgs).item())
                student.train()
                print(
                    f"step {step:6d}/{args.steps} | {sps:5.2f} it/s | ETA {eta:5.1f}m | "
                    f"l1={loss_l1.item():.4f} lpips={loss_perc.item():.4f} val_l1={val_l1:.4f} "
                    f"d_r={last_d_real:+.2f} d_f={last_d_fake:+.2f}",
                    flush=True,
                )

            if step % args.vis_every == 0 or step == 1000 or step == args.steps:
                student_ema.eval()
                with torch.no_grad():
                    val_pred = student_ema(val_ws_s).clamp(-1, 1)
                save_comparison_grid(
                    val_teacher_imgs, val_pred, os.path.join(out_dir, "previews", f"step_{step:06d}.png")
                )
                student.train()

            if step % args.save_every == 0 or step == args.steps:
                save_ckpt(step)

    # --- Export v2 .bin + parity check ---
    print("Fitting GANSpace PCA basis on 20,000 teacher W samples ...", flush=True)
    ws_chunks = []
    with torch.no_grad():
        pca_rng = torch.Generator(device=device).manual_seed(1337)
        for _ in range(20):
            z = torch.randn(1000, teacher.z_dim, generator=pca_rng, device=device)
            c = teacher.sample_labels(1000, device=device, generator=pca_rng)
            ws_chunks.append(teacher.map_w(z, c, truncation_psi=1.0)[:, 0, :].cpu().numpy())
    ws_bank = np.concatenate(ws_chunks, axis=0).astype(np.float32)
    w_mean = ws_bank.mean(axis=0)
    _, S, Vt = np.linalg.svd(ws_bank - w_mean, full_matrices=False)
    V = Vt[: args.k_pca].T.astype(np.float32)
    pca_stds = (S[: args.k_pca] / math.sqrt(len(ws_bank))).astype(np.float32)
    explained = float((S[: args.k_pca] ** 2).sum() / (S ** 2).sum())
    print(f"Top-{args.k_pca} PCA explained variance: {explained*100:.2f}%", flush=True)

    val_w0 = val_ws_untrunc[:, 0, :].detach().cpu().numpy().astype(np.float32)
    all_seed_ws = np.concatenate([val_w0, ws_bank[: max(0, args.num_seeds - len(val_w0))]], axis=0)[: args.num_seeds]
    seeds_pca = ((all_seed_ws - w_mean[None, :]) @ V).astype(np.float32)

    web_dir = os.path.join(out_dir, "web_export")
    os.makedirs(web_dir, exist_ok=True)
    bin_name = f"{run_name}_glsl.bin"
    bin_path = os.path.join(web_dir, bin_name)
    payload, meta = export_glsl_binary_v2(
        student_ema, w_mean, V, pca_stds, seeds_pca, run_name=run_name, preset=args.preset, default_psi=default_psi
    )
    with open(bin_path, "wb") as f:
        f.write(payload)
    print(f"Exported {bin_path} ({len(payload)/1e6:.3f} MB)", flush=True)

    # Save final Teacher vs Student (PCA-128) comparison grid
    with torch.no_grad():
        w_pca_val = (
            torch.from_numpy(w_mean[None, :] + (seeds_pca[:8] * default_psi) @ V.T)
            .to(device)[:, None, :]
            .expand(-1, student_ema.num_ws, -1)
        )
        val_pca_imgs = student_ema(w_pca_val).clamp(-1, 1)
    save_comparison_grid(val_teacher_imgs, val_pca_imgs, os.path.join(out_dir, "final_teacher_vs_pca.png"))
    print("DONE!", flush=True)


if __name__ == "__main__":
    main()
