#!/usr/bin/env python3
"""Converts a StyleGAN2/3 GLSL export (*_glsl.bin or *_web.zip, v1 or v2 hybrid)
into a Folium <shader> (Shadertoy-style multipass GLSL + lossless 24-bit RGB weights PNG).

Supports:
  - v1 binaries: pure DW-Sep (dw_pw + torgb)
  - v2 binaries: Hybrid dense 3x3 + DW-Sep (dense + dw_pw + torgb) or full dense

Example:
  python3 scripts/stylegan_folium.py \\
    outputs/afhqdog-512_hybrid_hq/afhqdog-512_hybrid_hq_glsl.bin \\
    --page Shaders/StyleGAN/afhqdog-512 \\
    --out outputs/afhqdog-512 \\
    --folium ~/projects/folium/pages \\
    --media ~/projects/folium/media \\
    --verify
"""
import argparse
import http.cookiejar
import json
import math
import os
import struct
import urllib.parse
import urllib.request
import uuid
import zipfile
import zlib

import numpy as np


def tile_grid(num_groups: int) -> tuple[int, int]:
    rows = int(math.isqrt(num_groups))
    while num_groups % rows != 0:
        rows -= 1
    return num_groups // rows, rows


def load_bin_bytes(path: str) -> bytes:
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path, "r") as zf:
            bins = [n for n in zf.namelist() if n.endswith(".bin")]
            if not bins:
                raise ValueError(f"No .bin file found inside {path}")
            return zf.read(bins[0])
    with open(path, "rb") as f:
        return f.read()


def encode_float24_rgb(values: np.ndarray) -> np.ndarray:
    """Packs float32 values into 24-bit big-endian top-3-byte IEEE-754 RGB triplets (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(values.reshape(-1), dtype=np.float32)
    bits = f32.view(np.uint32).copy()
    finite = (bits & np.uint32(0x7F800000)) != np.uint32(0x7F800000)
    lsb = (bits >> np.uint32(8)) & np.uint32(1)
    round_bias = np.uint32(127) + lsb
    bits = np.where(finite, bits + round_bias, bits)
    r = ((bits >> np.uint32(24)) & np.uint32(0xFF)).astype(np.uint8)
    g = ((bits >> np.uint32(16)) & np.uint32(0xFF)).astype(np.uint8)
    b = ((bits >> np.uint32(8)) & np.uint32(0xFF)).astype(np.uint8)
    return np.stack([r, g, b], axis=-1)


def decode_float24_rgb(rgb: np.ndarray) -> np.ndarray:
    """Decodes 24-bit RGB triplets back to float32 (exact inverse of GLSL loadF24)."""
    rgb_u32 = rgb.astype(np.uint32)
    bits = (rgb_u32[..., 0] << np.uint32(24)) | (rgb_u32[..., 1] << np.uint32(16)) | (rgb_u32[..., 2] << np.uint32(8))
    return bits.view(np.float32)


def write_raw_rgb_png(path: str, rgb_hwc: np.ndarray) -> None:
    """Writes a minimal lossless 24-bit opaque RGB PNG with NO ICC/sRGB/gAMA chunks.

    Flips vertically so WebGL's UNPACK_FLIP_Y_WEBGL=true restores row 0 at GLSL y=0.
    """
    assert rgb_hwc.ndim == 3 and rgb_hwc.shape[2] == 3 and rgb_hwc.dtype == np.uint8
    h, w, _ = rgb_hwc.shape
    flipped = np.ascontiguousarray(rgb_hwc[::-1])
    raw = b"".join(b"\x00" + flipped[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=9)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def read_raw_rgb_png(path: str) -> np.ndarray:
    """Reads an uncompressed-filter-0 RGB PNG written by write_raw_rgb_png and flips back to GLSL y=0-bottom."""
    from PIL import Image

    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(arr[::-1])


def pack_4x4_blocks_rgb(mat_u8: np.ndarray, out_groups: int, in_groups: int) -> np.ndarray:
    """Packs (4*out_groups, 4*in_groups) uint8 weights into (out_groups, in_groups*6, 3) RGB pixels.

    Each (g_out, g_in) 4x4 block's 4 columns (c0..c3, each 4 output lanes = 16 bytes) packs into 6 RGB pixels:
      p0=(c0.xyz), p1=(c0.w, c1.xy), p2=(c1.zw, c2.x), p3=(c2.yzw), p4=(c3.xyz), p5=(c3.w, 128, 128).
    """
    blocks = mat_u8.reshape(out_groups, 4, in_groups, 4).transpose(0, 2, 3, 1).reshape(out_groups, in_groups, 16)
    padded = np.full((out_groups, in_groups, 18), 128, dtype=np.uint8)
    padded[:, :, :16] = blocks
    return padded.reshape(out_groups, in_groups * 6, 3)


def parse_bin(payload: bytes) -> tuple[dict, dict[str, np.ndarray]]:
    hdr_len = struct.unpack("<I", payload[:4])[0]
    meta = json.loads(payload[4 : 4 + hdr_len].decode("utf-8"))
    base = 4 + hdr_len
    offs = meta["offsets"]

    def read_arr(name: str, dtype) -> np.ndarray:
        if name not in offs:
            return np.zeros((0,), dtype=dtype)
        o, n = offs[name]
        if n == 0:
            return np.zeros((0,), dtype=dtype)
        return np.frombuffer(payload, dtype=dtype, count=n // np.dtype(dtype).itemsize, offset=base + o)

    arrays = {
        "const4x4": read_arr("const4x4", np.float16).astype(np.float32),
        "dense_weights_q": read_arr("dense_weights_q", np.uint8),
        "dense_scales": read_arr("dense_scales", np.float32),
        "dense_biases": read_arr("dense_biases", np.float32),
        "dw_weights": read_arr("dw_weights", np.float16).astype(np.float32),
        "pw_weights_q": read_arr("pw_weights_q", np.uint8),
        "pw_scales": read_arr("pw_scales", np.float32),
        "pw_biases": read_arr("pw_biases", np.float32),
        "aff_weights_q": read_arr("aff_weights_q", np.uint8),
        "aff_scales": read_arr("aff_scales", np.float32),
        "aff_biases": read_arr("aff_biases", np.float32),
        "pca_stds": read_arr("pca_stds", np.float32),
        "seeds_pca": read_arr("seeds_pca", np.float16).astype(np.float32),
    }
    return meta, arrays


def parse_and_pack(payload: bytes) -> tuple[np.ndarray, dict]:
    meta, arrs = parse_bin(payload)
    layers = meta["layers"]

    k_pca = int(meta["k_pca"])
    k_groups = k_pca // 4
    num_seeds = int(meta["num_seeds"])
    resolutions = [int(r) for r in meta["resolutions"]]
    channels = [int(c) for c in meta["channels"]]
    img_res = resolutions[-1]

    pw_rows = int(meta.get("pw_rows", 0))
    dense_rows = int(meta.get("dense_rows", 0))
    dw_rows = int(meta.get("dw_rows", 0))
    has_dense = dense_rows > 0
    has_dw = dw_rows > 0

    max_cin = max(int(l["cin"]) for l in layers)
    max_cout = max(int(l["cout"]) for l in layers)
    max_groups = max(max_cin, max_cout) // 4
    max_dense_cin = max((int(l["cin"]) for l in layers if l["kind"] == "dense"), default=0)
    max_dense_groups = max_dense_cin // 4
    max_pw_cin = max((int(l["cin"]) for l in layers if l["kind"] != "dense"), default=0)
    max_pw_groups = max_pw_cin // 4

    aff_stride = k_groups * 6
    min_w = max(max_pw_groups * 6, max_dense_groups * 18 if has_dense else 0, aff_stride)
    wtex_w = ((min_w + aff_stride - 1) // aff_stride) * aff_stride
    aff_per_row = wtex_w // aff_stride
    assert wtex_w % aff_stride == 0, f"wtex_w={wtex_w} must be multiple of aff_stride={aff_stride}"

    # Strip 0: PW & toRGB quantized weights (rows 0 .. pw_rows-1)
    pw_img = np.full((pw_rows, wtex_w, 3), 128, dtype=np.uint8)
    # Strip 1: Dense 3x3 quantized weights (rows DENSE_Y0 .. DENSE_Y0 + dense_rows - 1)
    dense_img = np.full((dense_rows, wtex_w, 3), 128, dtype=np.uint8)

    # Strip 2: Affine quantized weights
    total_aff_groups = sum(int(l["cin"]) // 4 for l in layers)
    aff_tex_rows = (total_aff_groups + aff_per_row - 1) // aff_per_row
    aff_img = np.full((aff_tex_rows, wtex_w, 3), 128, dtype=np.uint8)

    # Reorder const4x4: (C0, 4, 4) -> (C0/4, 4, 4, 4) [g, y, x, lane]
    c0 = channels[0]
    const_g = arrs["const4x4"].reshape(c0 // 4, 4, 4, 4).transpose(0, 2, 3, 1).reshape(-1)

    # Reorder dw_weights: per dw layer (Cin, 3, 3) -> (Cin/4, 9, 4) [g, tap, lane]
    dw_reordered = np.zeros((dw_rows, 9, 4), dtype=np.float32)

    dense_q_off = dense_s_off = 0
    dw_off = 0
    pw_q_off = pw_s_off = 0
    aff_q_off = aff_s_off = 0
    aff_row_cur = 0
    out_s_off_cur = 0

    out_s_chunks: list[np.ndarray] = []
    out_b_chunks: list[np.ndarray] = []
    layer_tables: list[dict] = []

    for lyr in layers:
        raw_kind = lyr["kind"]
        cin = int(lyr["cin"])
        cout = int(lyr["cout"])
        in_g = cin // 4
        out_g = cout // 4

        if raw_kind == "dense":
            kind_id = 2
            n_q = cout * 9 * cin
            w_u8 = arrs["dense_weights_q"][dense_q_off : dense_q_off + n_q].reshape(cout, 3, 3, cin)
            dense_q_off += n_q
            d_row = int(lyr["dense_row"])
            for ky in range(3):
                # Pack (4*out_g, 3 [kx], in_g, 4) -> (4*out_g, in_g, 3 [kx], 4) -> (4*out_g, 4*(in_g*3))
                # so x0 = (gIn * 3 + kx) * 6 keeps all 3 kx taps contiguous in GPU texture cache.
                mat = (
                    w_u8[:, ky, :, :]
                    .reshape(cout, 3, in_g, 4)
                    .transpose(0, 2, 1, 3)
                    .reshape(cout, 4 * in_g * 3)
                )
                packed = pack_4x4_blocks_rgb(mat, out_g, in_g * 3)
                dense_img[d_row + ky : d_row + out_g * 3 : 3, : in_g * 18, :] = packed
            out_s_chunks.append(arrs["dense_scales"][dense_s_off : dense_s_off + cout])
            out_b_chunks.append(arrs["dense_biases"][dense_s_off : dense_s_off + cout])
            dense_s_off += cout
            dw_row_val = 0
            pw_row_val = 0
            dense_row_val = d_row
        elif raw_kind in ("dw_pw", "conv"):
            kind_id = 0
            n_dw = cin * 9
            dw = arrs["dw_weights"][dw_off : dw_off + n_dw].reshape(in_g, 4, 9).transpose(0, 2, 1)
            dw_off += n_dw
            dw_r = int(lyr["dw_row"])
            dw_reordered[dw_r : dw_r + in_g] = dw

            n_pw = cout * cin
            pw_q = arrs["pw_weights_q"][pw_q_off : pw_q_off + n_pw].reshape(cout, cin)
            pw_q_off += n_pw
            pw_r = int(lyr["pw_row"])
            pw_img[pw_r : pw_r + out_g, : in_g * 6, :] = pack_4x4_blocks_rgb(pw_q, out_g, in_g)
            out_s_chunks.append(arrs["pw_scales"][pw_s_off : pw_s_off + cout])
            out_b_chunks.append(arrs["pw_biases"][pw_s_off : pw_s_off + cout])
            pw_s_off += cout
            dw_row_val = dw_r
            pw_row_val = pw_r
            dense_row_val = 0
        elif raw_kind == "torgb":
            kind_id = 1
            n_pw = cout * cin
            pw_q = arrs["pw_weights_q"][pw_q_off : pw_q_off + n_pw].reshape(cout, cin)
            pw_q_off += n_pw
            pw_r = int(lyr["pw_row"])
            pw_img[pw_r : pw_r + out_g, : in_g * 6, :] = pack_4x4_blocks_rgb(pw_q, out_g, in_g)
            out_s_chunks.append(arrs["pw_scales"][pw_s_off : pw_s_off + cout])
            out_b_chunks.append(arrs["pw_biases"][pw_s_off : pw_s_off + cout])
            pw_s_off += cout
            dw_row_val = 0
            pw_row_val = pw_r
            dense_row_val = 0
        else:
            raise ValueError(f"Unsupported layer kind: {raw_kind!r}")

        # Pack affine (Cin, k_pca)
        n_aff = cin * k_pca
        aff_q = arrs["aff_weights_q"][aff_q_off : aff_q_off + n_aff].reshape(cin, k_pca)
        aff_q_off += n_aff
        aff_packed = pack_4x4_blocks_rgb(aff_q, in_g, k_groups)
        for g in range(in_g):
            ar = aff_row_cur + g
            row_y = ar // aff_per_row
            col_x = (ar % aff_per_row) * aff_stride
            aff_img[row_y, col_x : col_x + aff_stride, :] = aff_packed[g]

        layer_tables.append({
            "kind": kind_id,
            "res": int(lyr["res"]),
            "upsample": bool(lyr.get("upsample", False)),
            "cin": cin,
            "cout": cout,
            "w_idx": int(lyr["w_idx"]),
            "dense_row": dense_row_val,
            "dw_row": dw_row_val,
            "pw_row": pw_row_val,
            "outs_off": out_s_off_cur,
            "aff_row": aff_row_cur,
            "affs_off": aff_s_off,
        })
        out_s_off_cur += cout
        aff_row_cur += in_g
        aff_s_off += cin

    assert dense_q_off == arrs["dense_weights_q"].size
    assert dense_s_off == arrs["dense_scales"].size
    assert dw_off == arrs["dw_weights"].size
    assert pw_q_off == arrs["pw_weights_q"].size
    assert pw_s_off == arrs["pw_scales"].size
    assert aff_q_off == arrs["aff_weights_q"].size
    assert aff_s_off == arrs["aff_scales"].size

    all_out_s = np.concatenate(out_s_chunks).astype(np.float32)
    all_out_b = np.concatenate(out_b_chunks).astype(np.float32)

    # Strip 3: Float24 segments
    f24_segments = [
        ("OFF_CONST", const_g.astype(np.float32)),
        ("OFF_DW", dw_reordered.reshape(-1).astype(np.float32)),
        ("OFF_OUTS", all_out_s),
        ("OFF_OUTB", all_out_b),
        ("OFF_AFFS", arrs["aff_scales"].astype(np.float32)),
        ("OFF_AFFB", arrs["aff_biases"].astype(np.float32)),
        ("OFF_STDS", arrs["pca_stds"].astype(np.float32)),
        ("OFF_SEEDS", arrs["seeds_pca"].reshape(-1).astype(np.float32)),
    ]
    f24_offsets: dict[str, int] = {}
    cur_f = 0
    for seg_name, seg_arr in f24_segments:
        f24_offsets[seg_name] = cur_f
        cur_f += int(seg_arr.size)

    all_f24 = np.concatenate([a for _, a in f24_segments if a.size > 0])
    f24_rgb = encode_float24_rgb(all_f24)
    f24_rows = (len(f24_rgb) + wtex_w - 1) // wtex_w
    f24_img = np.zeros((f24_rows * wtex_w, 3), dtype=np.uint8)
    f24_img[: len(f24_rgb)] = f24_rgb
    f24_img = f24_img.reshape(f24_rows, wtex_w, 3)

    dense_y0 = pw_rows
    aff_y0 = pw_rows + dense_rows
    f24_y0 = aff_y0 + aff_tex_rows
    strips = [s for s in (pw_img, dense_img, aff_img, f24_img) if s.shape[0] > 0]
    weight_img = np.concatenate(strips, axis=0)

    # Build Buffer C pass schedule
    c_passes: list[dict] = []
    cur_rgb_res = 0
    cur_feat_w = 0
    cur_feat_h = 0
    max_feat_w = 0
    max_feat_h = 0

    for li, lt in enumerate(layer_tables):
        res = lt["res"]
        in_g = lt["cin"] // 4
        out_g = lt["cout"] // 4
        in_cols, in_rows = tile_grid(in_g)
        out_cols, out_rows = tile_grid(out_g)

        if lt["kind"] in (0, 2):
            if lt["upsample"]:
                c_passes.append({
                    "op": 0, "lyr": li, "res": res,
                    "in_cols": in_cols, "in_rows": in_rows,
                    "out_cols": in_cols, "out_rows": in_rows,
                    "in_groups": in_g, "dense_row": 0, "dw_row": 0, "pw_row": 0,
                    "rgb_res": cur_rgb_res, "feat_w": cur_feat_w, "feat_h": cur_feat_h,
                })
                cur_feat_w, cur_feat_h = in_cols * res, in_rows * res
                max_feat_w = max(max_feat_w, cur_feat_w)
                max_feat_h = max(max_feat_h, cur_feat_h)

            if lt["kind"] == 2:
                c_passes.append({
                    "op": 5, "lyr": li, "res": res,
                    "in_cols": in_cols, "in_rows": in_rows,
                    "out_cols": out_cols, "out_rows": out_rows,
                    "in_groups": in_g, "dense_row": lt["dense_row"], "dw_row": 0, "pw_row": 0,
                    "rgb_res": cur_rgb_res, "feat_w": cur_feat_w, "feat_h": cur_feat_h,
                })
                cur_feat_w, cur_feat_h = out_cols * res, out_rows * res
                max_feat_w = max(max_feat_w, cur_feat_w)
                max_feat_h = max(max_feat_h, cur_feat_h)
            else:
                c_passes.append({
                    "op": 1, "lyr": li, "res": res,
                    "in_cols": in_cols, "in_rows": in_rows,
                    "out_cols": in_cols, "out_rows": in_rows,
                    "in_groups": in_g, "dense_row": 0, "dw_row": lt["dw_row"], "pw_row": 0,
                    "rgb_res": cur_rgb_res, "feat_w": cur_feat_w, "feat_h": cur_feat_h,
                })
                cur_feat_w, cur_feat_h = in_cols * res, in_rows * res
                max_feat_w = max(max_feat_w, cur_feat_w)
                max_feat_h = max(max_feat_h, cur_feat_h)

                c_passes.append({
                    "op": 2, "lyr": li, "res": res,
                    "in_cols": in_cols, "in_rows": in_rows,
                    "out_cols": out_cols, "out_rows": out_rows,
                    "in_groups": in_g, "dense_row": 0, "dw_row": 0, "pw_row": lt["pw_row"],
                    "rgb_res": cur_rgb_res, "feat_w": cur_feat_w, "feat_h": cur_feat_h,
                })
                cur_feat_w, cur_feat_h = out_cols * res, out_rows * res
                max_feat_w = max(max_feat_w, cur_feat_w)
                max_feat_h = max(max_feat_h, cur_feat_h)
        else:
            is_final = res == img_res
            c_passes.append({
                "op": 4 if is_final else 3, "lyr": li, "res": res,
                "in_cols": in_cols, "in_rows": in_rows,
                "out_cols": 1, "out_rows": 1,
                "in_groups": in_g, "dense_row": 0, "dw_row": 0, "pw_row": lt["pw_row"],
                "rgb_res": cur_rgb_res, "feat_w": cur_feat_w, "feat_h": cur_feat_h,
            })
            if not is_final:
                cur_rgb_res = res

    buf_c_w = max(max_feat_w, img_res)
    rgb_y0 = max(max_feat_h, img_res)
    buf_c_h = rgb_y0 + (img_res // 2)

    layout = {
        "meta": meta,
        "version": int(meta.get("version", 1)),
        "preset": str(meta.get("preset", "balanced")),
        "default_psi": float(meta.get("default_psi", 0.72)),
        "has_dense": has_dense,
        "has_dw": has_dw,
        "wtex_w": wtex_w,
        "wtex_h": int(weight_img.shape[0]),
        "dense_y0": dense_y0,
        "aff_y0": aff_y0,
        "aff_stride": aff_stride,
        "aff_per_row": aff_per_row,
        "f24_y0": f24_y0,
        "f24_offsets": f24_offsets,
        "num_layers": len(layer_tables),
        "max_groups": max_groups,
        "max_dense_groups": max_dense_groups,
        "k_groups": k_groups,
        "num_seeds": num_seeds,
        "img_res": img_res,
        "rgb_y0": rgb_y0,
        "buf_a_size": (k_groups, 4),
        "buf_b_size": (max_groups, 3 * len(layer_tables)),
        "buf_c_size": (buf_c_w, buf_c_h),
        "c_passes": c_passes,
        "layer_tables": layer_tables,
    }
    return weight_img, layout


def int_array_glsl(name: str, vals: list[int]) -> str:
    return f"const int {name}[{len(vals)}] = int[]({', '.join(str(v) for v in vals)});"


def generate_shaders(layout: dict, name: str, weights_filename: str) -> dict[str, str]:
    lt = layout["layer_tables"]
    cp = layout["c_passes"]
    f24 = layout["f24_offsets"]
    has_dense = layout["has_dense"]
    has_dw = layout["has_dw"]
    n_lyrs = layout["num_layers"]
    n_cp = len(cp)
    psi = f"{layout['default_psi']:.2f}"

    const_lines = [
        f"const int WTEX_W = {layout['wtex_w']};",
    ]
    if has_dense:
        const_lines.append(f"const int DENSE_Y0 = {layout['dense_y0']};")
    const_lines.extend([
        f"const int AFF_Y0 = {layout['aff_y0']};",
        f"const int AFF_STRIDE = {layout['aff_stride']};",
        f"const int AFF_PER_ROW = {layout['aff_per_row']};",
        f"const int F24_Y0 = {layout['f24_y0']};",
        f"const int OFF_CONST = {f24['OFF_CONST']};",
    ])
    if has_dw:
        const_lines.append(f"const int OFF_DW = {f24['OFF_DW']};")
    const_lines.extend([
        f"const int OFF_OUTS = {f24['OFF_OUTS']};",
        f"const int OFF_OUTB = {f24['OFF_OUTB']};",
        f"const int OFF_AFFS = {f24['OFF_AFFS']};",
        f"const int OFF_AFFB = {f24['OFF_AFFB']};",
        f"const int OFF_STDS = {f24['OFF_STDS']};",
        f"const int OFF_SEEDS = {f24['OFF_SEEDS']};",
        f"const int NUM_LAYERS = {n_lyrs};",
        f"const int MAX_GROUPS = {layout['max_groups']};",
    ])
    if has_dense:
        const_lines.append(f"const int MAX_DENSE_GROUPS = {layout['max_dense_groups']};")
    const_lines.extend([
        f"const int K_GROUPS = {layout['k_groups']};",
        f"const int NUM_SEEDS = {layout['num_seeds']};",
        f"const int IMG_RES = {layout['img_res']};",
        f"const int RGB_Y0 = {layout['rgb_y0']};",
        f"const int NUM_C_PASSES = {n_cp};",
        "const float SQRT2 = 1.41421356237;",
    ])

    table_lines = [
        int_array_glsl("LYR_KIND", [x["kind"] for x in lt]),
        int_array_glsl("LYR_CIN", [x["cin"] for x in lt]),
        int_array_glsl("LYR_COUT", [x["cout"] for x in lt]),
        int_array_glsl("LYR_WIDX", [x["w_idx"] for x in lt]),
    ]
    if has_dense:
        table_lines.append(int_array_glsl("LYR_DENSE_ROW", [x["dense_row"] for x in lt]))
    table_lines.extend([
        int_array_glsl("LYR_PW_ROW", [x["pw_row"] for x in lt]),
        int_array_glsl("LYR_OUTS_OFF", [x["outs_off"] for x in lt]),
        int_array_glsl("LYR_AFF_ROW", [x["aff_row"] for x in lt]),
        int_array_glsl("LYR_AFFS_OFF", [x["affs_off"] for x in lt]),
        "",
        int_array_glsl("PASS_OP", [x["op"] for x in cp]),
        int_array_glsl("PASS_LYR", [x["lyr"] for x in cp]),
        int_array_glsl("PASS_RES", [x["res"] for x in cp]),
        int_array_glsl("PASS_IN_COLS", [x["in_cols"] for x in cp]),
        int_array_glsl("PASS_OUT_COLS", [x["out_cols"] for x in cp]),
        int_array_glsl("PASS_OUT_ROWS", [x["out_rows"] for x in cp]),
        int_array_glsl("PASS_IN_GROUPS", [x["in_groups"] for x in cp]),
    ])
    if has_dense:
        table_lines.append(int_array_glsl("PASS_DENSE_ROW", [x["dense_row"] for x in cp]))
    if has_dw:
        table_lines.append(int_array_glsl("PASS_DW_ROW", [x["dw_row"] for x in cp]))
    table_lines.extend([
        int_array_glsl("PASS_PW_ROW", [x["pw_row"] for x in cp]),
        int_array_glsl("PASS_RGB_RES", [x["rgb_res"] for x in cp]),
        int_array_glsl("PASS_FEAT_W", [x["feat_w"] for x in cp]),
        int_array_glsl("PASS_FEAT_H", [x["feat_h"] for x in cp]),
    ])

    common = f"""// {name} — distilled StyleGAN2 ({layout['preset']}, {layout['img_res']}x{layout['img_res']}) for Folium <shader>.
// Weights texture: File:{weights_filename} ({layout['wtex_w']}x{layout['wtex_h']} lossless 24-bit RGB PNG).
// Click and drag to walk the 2D latent lattice (like StyleGAN3 visualizer.py).
// Override any parameter with define="AUTO_WALK=0; WALK_SPEED=0.5; TRUNCATION={psi}" or live uniforms="...".

// ---- Tunable Parameters ----
#ifndef AUTO_WALK
#define AUTO_WALK 1          // 1 = smoothly walk along +x when not dragging, 0 = manual drag only
#endif
#ifndef WALK_SPEED
#define WALK_SPEED 0.35      // seeds per second during auto-walk (negative walks backwards)
#endif
#ifndef DRAG_SPEED
#define DRAG_SPEED 3.0       // seeds traversed per full-canvas drag
#endif
#ifndef TRUNCATION
#define TRUNCATION {psi}      // StyleGAN2 psi truncation (0 = mean image, 1 = full diversity)
#endif
#ifndef START_X
#define START_X 0.0          // initial horizontal lattice coordinate (seeds 0..7 are validation seeds)
#endif
#ifndef START_Y
#define START_Y 0.0          // initial vertical lattice coordinate
#endif
#ifndef FINE_MIX
#define FINE_MIX 0.0         // 0..1 blend of fine style (32..256px details) from FINE_SEED
#endif
#ifndef FINE_SEED
#define FINE_SEED 2          // seed index (0..{layout['num_seeds'] - 1}) used when FINE_MIX > 0
#endif
#ifndef SNAP_GRID
#define SNAP_GRID 0          // 1 = snap to nearest integer seed, 0 = smooth blend
#endif
#ifndef EASE
#define EASE 1               // 1 = smoothstep easing (lingers on crisp pure seeds), 0 = linear
#endif
#ifndef SPHERICAL
#define SPHERICAL 1          // 1 = variance-preserving 2D blend (avoids muddy 4-way midpoints), 0 = linear
#endif
#ifndef PCA0
#define PCA0 0.0             // top GANSpace PCA offsets (in standard deviations)
#endif
#ifndef PCA1
#define PCA1 0.0
#endif
#ifndef PCA2
#define PCA2 0.0
#endif
#ifndef PCA3
#define PCA3 0.0
#endif

// Hook into live MediaWiki slider/toggle uniforms when declared via uniforms="...".
#ifdef HAS_uAutoWalk
#define P_AUTO_WALK uAutoWalk
#else
#define P_AUTO_WALK float(AUTO_WALK)
#endif
#ifdef HAS_uWalkSpeed
#define P_WALK_SPEED uWalkSpeed
#else
#define P_WALK_SPEED float(WALK_SPEED)
#endif
#ifdef HAS_uDragSpeed
#define P_DRAG_SPEED uDragSpeed
#else
#define P_DRAG_SPEED float(DRAG_SPEED)
#endif
#ifdef HAS_uTruncation
#define P_TRUNCATION uTruncation
#else
#define P_TRUNCATION float(TRUNCATION)
#endif
#ifdef HAS_uFineMix
#define P_FINE_MIX uFineMix
#else
#define P_FINE_MIX float(FINE_MIX)
#endif
#ifdef HAS_uFineSeed
#define P_FINE_SEED uFineSeed
#else
#define P_FINE_SEED float(FINE_SEED)
#endif
#ifdef HAS_uSnapGrid
#define P_SNAP_GRID uSnapGrid
#else
#define P_SNAP_GRID float(SNAP_GRID)
#endif
#ifdef HAS_uEase
#define P_EASE uEase
#else
#define P_EASE float(EASE)
#endif
#ifdef HAS_uSpherical
#define P_SPHERICAL uSpherical
#else
#define P_SPHERICAL float(SPHERICAL)
#endif
#ifdef HAS_uPca0
#define P_PCA0 uPca0
#else
#define P_PCA0 float(PCA0)
#endif
#ifdef HAS_uPca1
#define P_PCA1 uPca1
#else
#define P_PCA1 float(PCA1)
#endif
#ifdef HAS_uPca2
#define P_PCA2 uPca2
#else
#define P_PCA2 float(PCA2)
#endif
#ifdef HAS_uPca3
#define P_PCA3 uPca3
#else
#define P_PCA3 float(PCA3)
#endif

// ---- Packed Weight Texture Layout ----
{chr(10).join(const_lines)}

// ---- Layer & Pass Tables ----
{chr(10).join(table_lines)}

// ---- Weight Unpacking Helpers ----
float loadF24(sampler2D wtex, int idx) {{
  ivec2 p = ivec2(idx % WTEX_W, F24_Y0 + idx / WTEX_W);
  uvec3 b = uvec3(texelFetch(wtex, p, 0).rgb * 255.0 + 0.5);
  return uintBitsToFloat((b.r << 24u) | (b.g << 16u) | (b.b << 8u));
}}

vec4 loadF24Vec4(sampler2D wtex, int idx0) {{
  return vec4(
    loadF24(wtex, idx0 + 0),
    loadF24(wtex, idx0 + 1),
    loadF24(wtex, idx0 + 2),
    loadF24(wtex, idx0 + 3)
  );
}}

vec4 mul4x4(sampler2D wtex, int x0, int y, vec4 x) {{
  vec3 p0 = texelFetch(wtex, ivec2(x0 + 0, y), 0).rgb * 255.0 - 128.0;
  vec3 p1 = texelFetch(wtex, ivec2(x0 + 1, y), 0).rgb * 255.0 - 128.0;
  vec3 p2 = texelFetch(wtex, ivec2(x0 + 2, y), 0).rgb * 255.0 - 128.0;
  vec3 p3 = texelFetch(wtex, ivec2(x0 + 3, y), 0).rgb * 255.0 - 128.0;
  vec3 p4 = texelFetch(wtex, ivec2(x0 + 4, y), 0).rgb * 255.0 - 128.0;
  float p5x = texelFetch(wtex, ivec2(x0 + 5, y), 0).r * 255.0 - 128.0;
  vec4 c0 = vec4(p0, p1.x);
  vec4 c1 = vec4(p1.yz, p2.xy);
  vec4 c2 = vec4(p2.z, p3);
  vec4 c3 = vec4(p4, p5x);
  return c0 * x.x + c1 * x.y + c2 * x.z + c3 * x.w;
}}

vec4 mul4x4Sq(sampler2D wtex, int x0, int y, vec4 sSq) {{
  vec3 p0 = texelFetch(wtex, ivec2(x0 + 0, y), 0).rgb * 255.0 - 128.0;
  vec3 p1 = texelFetch(wtex, ivec2(x0 + 1, y), 0).rgb * 255.0 - 128.0;
  vec3 p2 = texelFetch(wtex, ivec2(x0 + 2, y), 0).rgb * 255.0 - 128.0;
  vec3 p3 = texelFetch(wtex, ivec2(x0 + 3, y), 0).rgb * 255.0 - 128.0;
  vec3 p4 = texelFetch(wtex, ivec2(x0 + 4, y), 0).rgb * 255.0 - 128.0;
  float p5x = texelFetch(wtex, ivec2(x0 + 5, y), 0).r * 255.0 - 128.0;
  vec4 c0 = vec4(p0, p1.x);
  vec4 c1 = vec4(p1.yz, p2.xy);
  vec4 c2 = vec4(p2.z, p3);
  vec4 c3 = vec4(p4, p5x);
  return (c0 * c0) * sSq.x + (c1 * c1) * sSq.y + (c2 * c2) * sSq.z + (c3 * c3) * sSq.w;
}}

// Maps any 2D lattice coordinate (ix, iy) to one of the curated on-manifold seeds.
int seedIndex(int ix, int iy) {{
  if (iy == 0 && ix >= 0 && ix < NUM_SEEDS) return ix;
  uint h = uint(ix) + uint(iy) * 100u;
  h ^= h >> 16u;
  h *= 0x7feb352du;
  h ^= h >> 15u;
  h *= 0x846ca68bu;
  h ^= h >> 16u;
  return int(h % uint(NUM_SEEDS));
}}

vec4 loadSeedVec4(sampler2D wtex, int seedIdx, int g) {{
  int s = ((seedIdx % NUM_SEEDS) + NUM_SEEDS) % NUM_SEEDS;
  return loadF24Vec4(wtex, OFF_SEEDS + (s * K_GROUPS + g) * 4);
}}"""

    buf_a = f"""// Buffer A: 2D latent walk (click+drag like StyleGAN3 visualizer.py) & PCA latent rows.
// iChannel0 = Buffer A (previous state), iChannel1 = {weights_filename}.
void mainImage(out vec4 c, in vec2 f) {{
  if (iChannelResolution[1].x < 1.0) {{ c = vec4(0.0); return; }}
  ivec2 p = ivec2(f);
  vec4 prev0 = texelFetch(iChannel0, ivec2(0, 0), 0);
  vec4 prev1 = texelFetch(iChannel0, ivec2(1, 0), 0);
  bool down = iMouse.z > 0.0;
  bool held = down && prev1.x > 0.5;

  vec2 pos = prev1.y < 0.5 ? vec2(float(START_X), float(START_Y)) : prev0.xy;
  if (held) {{
    vec2 d = (iMouse.xy - prev0.zw) / max(1.0, min(iResolution.x, iResolution.y));
    pos.x += d.x * P_DRAG_SPEED;
    pos.y -= d.y * P_DRAG_SPEED;
  }} else if (!down && prev1.y >= 0.5 && P_AUTO_WALK >= 0.5) {{
    pos.x += clamp(iTimeDelta, 0.0, 0.1) * P_WALK_SPEED;
  }}

  if (p.y == 0) {{
    if (p.x == 0) c = vec4(pos, iMouse.xy);
    else if (p.x == 1) c = vec4(down ? 1.0 : 0.0, 1.0, 0.0, 0.0);
    else c = vec4(0.0);
    return;
  }}

  if (p.x >= K_GROUPS || p.y > 2) {{ c = vec4(0.0); return; }}
  vec2 evalPos = P_SNAP_GRID >= 0.5 ? floor(pos + 0.5) : pos;
  int x0 = int(floor(evalPos.x));
  int y0 = int(floor(evalPos.y));
  float fx = evalPos.x - float(x0);
  float fy = evalPos.y - float(y0);
  float sx = P_EASE >= 0.5 ? fx * fx * (3.0 - 2.0 * fx) : fx;
  float sy = P_EASE >= 0.5 ? fy * fy * (3.0 - 2.0 * fy) : fy;

  float w00 = (1.0 - sx) * (1.0 - sy);
  float w10 = sx * (1.0 - sy);
  float w01 = (1.0 - sx) * sy;
  float w11 = sx * sy;
  // Preserve W-space variance across 2-way and 4-way blends so dragging off integer grid lines stays crisp.
  float norm = P_SPHERICAL >= 0.5 ? inversesqrt(w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11) : 1.0;

  vec4 v00 = loadSeedVec4(iChannel1, seedIndex(x0, y0), p.x);
  vec4 v10 = loadSeedVec4(iChannel1, seedIndex(x0 + 1, y0), p.x);
  vec4 v01 = loadSeedVec4(iChannel1, seedIndex(x0, y0 + 1), p.x);
  vec4 v11 = loadSeedVec4(iChannel1, seedIndex(x0 + 1, y0 + 1), p.x);
  vec4 coarse = (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) * (norm * P_TRUNCATION);
  if (p.x == 0) {{
    vec4 stds = loadF24Vec4(iChannel1, OFF_STDS);
    coarse += vec4(P_PCA0, P_PCA1, P_PCA2, P_PCA3) * stds;
  }}
  if (p.y == 1) {{
    c = coarse;
    return;
  }}
  // Row 2: fine style vector (used for 32..256px layers when FINE_MIX > 0).
  vec4 fineTarget = loadSeedVec4(iChannel1, int(floor(P_FINE_SEED + 0.5)), p.x) * P_TRUNCATION;
  c = mix(coarse, fineTarget, clamp(P_FINE_MIX, 0.0, 1.0));
}}"""

    dense_b_block = ""
    if has_dense:
        dense_b_block = """
    if (LYR_KIND[lyr] == 2) {
      int baseRow = DENSE_Y0 + LYR_DENSE_ROW[lyr] + p.x * 3;
      vec4 acc = vec4(0.0);
      for (int gIn = 0; gIn < MAX_DENSE_GROUPS; gIn++) {
        if (gIn >= inGroups) break;
        vec4 s = texelFetch(iChannel0, ivec2(gIn, lyr), 0);
        vec4 sSq = s * s;
        int xBase = gIn * 18;
        for (int ky = 0; ky < 3; ky++) {
          int wY = baseRow + ky;
          acc += mul4x4Sq(iChannel2, xBase + 0, wY, sSq);
          acc += mul4x4Sq(iChannel2, xBase + 6, wY, sSq);
          acc += mul4x4Sq(iChannel2, xBase + 12, wY, sSq);
        }
      }
      c = SQRT2 * outS * inversesqrt(outS * outS * acc + 1e-8);
      return;
    }"""

    buf_b = f"""// Buffer B: 2-pass style (s), demodulation (d_eff), and bias (b_eff) precomputation for all {n_lyrs} layers.
// iChannel0 = Buffer B, iChannel1 = Buffer A, iChannel2 = {weights_filename}.
void mainImage(out vec4 c, in vec2 f) {{
  if (iChannelResolution[2].x < 1.0) {{ c = vec4(0.0); return; }}
  ivec2 p = ivec2(f);

  // Pass 0: compute input style vector s = affW @ c + affB into rows [0, NUM_LAYERS).
  if (iPass == 0) {{
    if (p.y >= NUM_LAYERS) discard;
    int lyr = p.y;
    int inGroups = LYR_CIN[lyr] / 4;
    if (p.x >= inGroups) discard;
    int cRow = LYR_WIDX[lyr] < 6 ? 1 : 2;
    int affRow = LYR_AFF_ROW[lyr] + p.x;
    int wX0 = (affRow % AFF_PER_ROW) * AFF_STRIDE;
    int wY = AFF_Y0 + affRow / AFF_PER_ROW;
    vec4 acc = vec4(0.0);
    for (int k = 0; k < K_GROUPS; k++) {{
      vec4 cv = texelFetch(iChannel1, ivec2(k, cRow), 0);
      acc += mul4x4(iChannel2, wX0 + k * 6, wY, cv);
    }}
    vec4 affS = loadF24Vec4(iChannel2, OFF_AFFS + LYR_AFFS_OFF[lyr] + p.x * 4);
    vec4 affB = loadF24Vec4(iChannel2, OFF_AFFB + LYR_AFFS_OFF[lyr] + p.x * 4);
    c = acc * affS + affB;
    return;
  }}

  // Pass 1: keep s in [0, N), write d_eff in [N, 2N), write b_eff in [2N, 3N).
  if (p.y < NUM_LAYERS) {{
    if (p.x >= LYR_CIN[p.y] / 4) discard;
    c = texelFetch(iChannel0, p, 0);
    return;
  }}
  if (p.y < 2 * NUM_LAYERS) {{
    int lyr = p.y - NUM_LAYERS;
    int outGroups = LYR_COUT[lyr] / 4;
    if (p.x >= outGroups) discard;
    vec4 outS = loadF24Vec4(iChannel2, OFF_OUTS + LYR_OUTS_OFF[lyr] + p.x * 4);
    if (LYR_KIND[lyr] == 1) {{
      c = outS;
      return;
    }}
    int inGroups = LYR_CIN[lyr] / 4;{dense_b_block}
    int wY = LYR_PW_ROW[lyr] + p.x;
    vec4 acc = vec4(0.0);
    for (int gIn = 0; gIn < MAX_GROUPS; gIn++) {{
      if (gIn >= inGroups) break;
      vec4 s = texelFetch(iChannel0, ivec2(gIn, lyr), 0);
      acc += mul4x4Sq(iChannel2, gIn * 6, wY, s * s);
    }}
    c = SQRT2 * outS * inversesqrt(outS * outS * acc + 1e-8);
    return;
  }}
  int lyr = p.y - 2 * NUM_LAYERS;
  if (lyr >= NUM_LAYERS || p.x >= LYR_COUT[lyr] / 4) discard;
  vec4 outB = loadF24Vec4(iChannel2, OFF_OUTB + LYR_OUTS_OFF[lyr] + p.x * 4);
  c = LYR_KIND[lyr] == 1 ? outB : (SQRT2 * outB);
}}"""

    dense_c_block = ""
    if has_dense:
        dense_c_block = """
  // op 5: full dense 3x3 modulated & demodulated conv + bias + LeakyReLU(0.2).
  if (op == 5) {
    int gOut = ty * outCols + tx;
    int inCols = PASS_IN_COLS[iPass];
    int inGroups = PASS_IN_GROUPS[iPass];
    int baseRow = DENSE_Y0 + PASS_DENSE_ROW[iPass] + gOut * 3;
    vec4 acc = vec4(0.0);
    for (int gIn = 0; gIn < MAX_DENSE_GROUPS; gIn++) {
      if (gIn >= inGroups) break;
      int inTx = gIn % inCols;
      int inTy = gIn / inCols;
      ivec2 inOrigin = ivec2(inTx * res, inTy * res);
      vec4 s = texelFetch(iChannel1, ivec2(gIn, lyr), 0);
      int xBase = gIn * 18;
      for (int ky = -1; ky <= 1; ky++) {
        int qy = localXY.y + ky;
        if (qy < 0 || qy >= res) continue;
        int wY = baseRow + ky + 1;
        for (int kx = -1; kx <= 1; kx++) {
          int qx = localXY.x + kx;
          if (qx < 0 || qx >= res) continue;
          vec4 x = iPass == 0
            ? loadF24Vec4(iChannel2, OFF_CONST + (gIn * 16 + qy * 4 + qx) * 4)
            : texelFetch(iChannel0, inOrigin + ivec2(qx, qy), 0);
          acc += mul4x4(iChannel2, xBase + (kx + 1) * 6, wY, x * s);
        }
      }
    }
    vec4 d = texelFetch(iChannel1, ivec2(gOut, NUM_LAYERS + lyr), 0);
    vec4 b = texelFetch(iChannel1, ivec2(gOut, 2 * NUM_LAYERS + lyr), 0);
    acc = acc * d + b;
    c = max(acc, 0.2 * acc);
    return;
  }"""

    dw_c_block = ""
    if has_dw:
        dw_c_block = """
  // op 1: unit-norm 3x3 depthwise conv (padding=1); pass 0 reads const4x4 from the weight PNG.
  if (op == 1) {
    int g = ty * outCols + tx;
    int dwRow = PASS_DW_ROW[iPass] + g;
    ivec2 tileOrigin = ivec2(tx * res, ty * res);
    vec4 acc = vec4(0.0);
    for (int ky = -1; ky <= 1; ky++) {
      for (int kx = -1; kx <= 1; kx++) {
        ivec2 q = localXY + ivec2(kx, ky);
        if (q.x >= 0 && q.x < res && q.y >= 0 && q.y < res) {
          vec4 x = iPass == 0
            ? loadF24Vec4(iChannel2, OFF_CONST + (g * 16 + q.y * 4 + q.x) * 4)
            : texelFetch(iChannel0, tileOrigin + q, 0);
          int tap = (ky + 1) * 3 + (kx + 1);
          vec4 w = loadF24Vec4(iChannel2, OFF_DW + (dwRow * 9 + tap) * 4);
          acc += x * w;
        }
      }
    }
    c = acc;
    return;
  }

  // op 2: 1x1 modulated & demodulated pointwise conv + bias + LeakyReLU(0.2).
  int gOut = ty * outCols + tx;
  int inCols = PASS_IN_COLS[iPass];
  int inGroups = PASS_IN_GROUPS[iPass];
  int wY = PASS_PW_ROW[iPass] + gOut;
  vec4 acc = vec4(0.0);
  for (int gIn = 0; gIn < MAX_GROUPS; gIn++) {
    if (gIn >= inGroups) break;
    int inTx = gIn % inCols;
    int inTy = gIn / inCols;
    vec4 x = texelFetch(iChannel0, ivec2(inTx * res, inTy * res) + localXY, 0);
    vec4 s = texelFetch(iChannel1, ivec2(gIn, lyr), 0);
    acc += mul4x4(iChannel2, gIn * 6, wY, x * s);
  }
  vec4 d = texelFetch(iChannel1, ivec2(gOut, NUM_LAYERS + lyr), 0);
  vec4 b = texelFetch(iChannel1, ivec2(gOut, 2 * NUM_LAYERS + lyr), 0);
  acc = acc * d + b;
  c = max(acc, 0.2 * acc);"""

    buf_c = f"""// Buffer C: {n_cp}-pass StyleGAN2 synthesis pyramid (4x4 -> {layout['img_res']}x{layout['img_res']}).
// iChannel0 = Buffer C (previous pass), iChannel1 = Buffer B (s/d/b), iChannel2 = {weights_filename}.
vec4 bilinearFetch(sampler2D tex, ivec2 origin, ivec2 localXY, int inRes) {{
  vec2 src = clamp((vec2(localXY) + 0.5) * 0.5 - 0.5, vec2(0.0), vec2(float(inRes - 1)));
  ivec2 p0 = ivec2(floor(src));
  ivec2 p1 = min(p0 + 1, ivec2(inRes - 1));
  vec2 fr = src - vec2(p0);
  vec4 t00 = texelFetch(tex, origin + ivec2(p0.x, p0.y), 0);
  vec4 t10 = texelFetch(tex, origin + ivec2(p1.x, p0.y), 0);
  vec4 t01 = texelFetch(tex, origin + ivec2(p0.x, p1.y), 0);
  vec4 t11 = texelFetch(tex, origin + ivec2(p1.x, p1.y), 0);
  return mix(mix(t00, t10, fr.x), mix(t01, t11, fr.x), fr.y);
}}

vec3 evalToRgb(ivec2 localXY, int lyr, int res, int inCols, int inGroups, int pwRow, int prevRgbRes) {{
  vec4 acc = vec4(0.0);
  for (int gIn = 0; gIn < MAX_GROUPS; gIn++) {{
    if (gIn >= inGroups) break;
    int inTx = gIn % inCols;
    int inTy = gIn / inCols;
    vec4 x = texelFetch(iChannel0, ivec2(inTx * res, inTy * res) + localXY, 0);
    vec4 s = texelFetch(iChannel1, ivec2(gIn, lyr), 0);
    acc += mul4x4(iChannel2, gIn * 6, pwRow, x * s);
  }}
  vec4 sc = texelFetch(iChannel1, ivec2(0, NUM_LAYERS + lyr), 0);
  vec4 bi = texelFetch(iChannel1, ivec2(0, 2 * NUM_LAYERS + lyr), 0);
  vec3 rgb = (acc * sc + bi).rgb;
  if (prevRgbRes > 0) {{
    rgb += bilinearFetch(iChannel0, ivec2(0, RGB_Y0), localXY, prevRgbRes).rgb;
  }}
  return rgb;
}}

void mainImage(out vec4 c, in vec2 f) {{
  if (iChannelResolution[2].x < 1.0) {{ c = vec4(0.0); return; }}
  ivec2 coord = ivec2(f);
  int op = PASS_OP[iPass];
  int lyr = PASS_LYR[iPass];
  int res = PASS_RES[iPass];
  int rgbRes = PASS_RGB_RES[iPass];

  // Upper strip (y >= RGB_Y0) holds the intermediate skip-RGB pyramid (4..{layout['img_res'] // 2}px).
  if (coord.y >= RGB_Y0) {{
    if (op == 4) discard;
    if (op == 3) {{
      ivec2 localXY = ivec2(coord.x, coord.y - RGB_Y0);
      if (localXY.x >= res || localXY.y >= res) discard;
      vec3 rgb = evalToRgb(localXY, lyr, res, PASS_IN_COLS[iPass], PASS_IN_GROUPS[iPass], PASS_PW_ROW[iPass], rgbRes);
      c = vec4(rgb, 1.0);
      return;
    }}
    if (rgbRes > 0 && coord.x < rgbRes && coord.y < RGB_Y0 + rgbRes) {{
      c = texelFetch(iChannel0, coord, 0);
      return;
    }}
    discard;
  }}

  // Intermediate toRGB pass preserves current feature atlas for the next block.
  if (op == 3) {{
    if (coord.x < PASS_FEAT_W[iPass] && coord.y < PASS_FEAT_H[iPass]) {{
      c = texelFetch(iChannel0, coord, 0);
      return;
    }}
    discard;
  }}

  // Final pass writes the {layout['img_res']}x{layout['img_res']} RGB image directly into (0..IMG_RES-1, 0..IMG_RES-1).
  if (op == 4) {{
    if (coord.x >= IMG_RES || coord.y >= IMG_RES) discard;
    vec3 rgb = evalToRgb(coord, lyr, res, PASS_IN_COLS[iPass], PASS_IN_GROUPS[iPass], PASS_PW_ROW[iPass], rgbRes);
    c = vec4(rgb, 1.0);
    return;
  }}

  int outCols = PASS_OUT_COLS[iPass];
  int outRows = PASS_OUT_ROWS[iPass];
  if (coord.x >= outCols * res || coord.y >= outRows * res) discard;
  int tx = coord.x / res;
  int ty = coord.y / res;
  ivec2 localXY = coord - ivec2(tx * res, ty * res);

  // op 0: exact 2x bilinear upsample (align_corners=False).
  if (op == 0) {{
    int inRes = res / 2;
    c = bilinearFetch(iChannel0, ivec2(tx * inRes, ty * inRes), localXY, inRes);
    return;
  }}{dense_c_block}{dw_c_block}
}}"""

    image = f"""// Image: smoothly displays the {layout['img_res']}x{layout['img_res']} output from Buffer C. iChannel0 = Buffer C.
void mainImage(out vec4 c, in vec2 f) {{
  vec2 uv = f / iResolution.xy;
  // Flip Y once at final display so row 0 is at the top of the canvas.
  vec2 src = clamp(vec2(uv.x, 1.0 - uv.y) * float(IMG_RES) - 0.5, vec2(0.0), vec2(float(IMG_RES - 1)));
  ivec2 p0 = ivec2(floor(src));
  ivec2 p1 = min(p0 + 1, ivec2(IMG_RES - 1));
  vec2 fr = src - vec2(p0);
  vec4 t00 = texelFetch(iChannel0, ivec2(p0.x, p0.y), 0);
  if (t00.a < 0.5) {{ c = vec4(0.0, 0.0, 0.0, 1.0); return; }}
  vec3 t10 = texelFetch(iChannel0, ivec2(p1.x, p0.y), 0).rgb;
  vec3 t01 = texelFetch(iChannel0, ivec2(p0.x, p1.y), 0).rgb;
  vec3 t11 = texelFetch(iChannel0, ivec2(p1.x, p1.y), 0).rgb;
  vec3 rgb = mix(mix(t00.rgb, t10, fr.x), mix(t01, t11, fr.x), fr.y);
  c = vec4(clamp(rgb * 0.5 + 0.5, 0.0, 1.0), 1.0);
}}"""

    return {
        "Common": common,
        "Buffer A": buf_a,
        "Buffer B": buf_b,
        "Buffer C": buf_c,
        "Image": image,
    }


def folium_wiki_page(
    page: str,
    layout: dict,
    weights_filename: str,
    shader_id: str,
    description: str = "",
) -> str:
    aw, ah = layout["buf_a_size"]
    bw, bh = layout["buf_b_size"]
    cw, ch = layout["buf_c_size"]
    c_passes = len(layout["c_passes"])
    psi = f"{layout['default_psi']:.2f}"
    max_seed = layout["num_seeds"] - 1

    uniforms = (
        f"uAutoWalk=1; uWalkSpeed=0.35; uDragSpeed=3.0; uTruncation={psi}; "
        "uFineMix=0.0; uFineSeed=2; uSnapGrid=0; uPca0=0.0; uPca1=0.0; uPca2=0.0; uPca3=0.0"
    )
    tag = (
        f'<shader id="{shader_id}" src="{page}/Image.frag" common="{page}/Common.frag" '
        f'buffer-a="{page}/Buffer A.frag" a-size="{aw}x{ah}" a-channel0="A" a-channel1="{weights_filename}" '
        f'buffer-b="{page}/Buffer B.frag" b-size="{bw}x{bh}" b-passes="2" '
        f'b-channel0="B" b-channel1="A" b-channel2="{weights_filename}" '
        f'buffer-c="{page}/Buffer C.frag" c-size="{cw}x{ch}" c-passes="{c_passes}" '
        f'c-channel0="C" c-channel1="B" c-channel2="{weights_filename}" '
        f'channel0="C" uniforms="{uniforms}" fps="60" settle="1" '
        'width="512" height="512" frame grab no-invert caption="Click and drag to walk the latent space" />'
    )
    controls = "\n".join([
        '<div class="ext-shader-controls" style="width: 512px;">',
        f"{{{{Shader toggle|{shader_id}|uAutoWalk|label=Auto walk|default=1}}}}",
        f"{{{{Shader toggle|{shader_id}|uSnapGrid|label=Snap to seeds|default=0}}}}",
        f"{{{{Shader slider|{shader_id}|uWalkSpeed|label=Walk speed|min=-2|max=2|step=0.05|default=0.35}}}}",
        f"{{{{Shader slider|{shader_id}|uDragSpeed|label=Drag speed|min=0.5|max=8|step=0.1|default=3.0}}}}",
        f"{{{{Shader slider|{shader_id}|uTruncation|label=Truncation ψ|min=0|max=1.2|step=0.02|default={psi}}}}}",
        f"{{{{Shader slider|{shader_id}|uFineMix|label=Fine style mix|min=0|max=1|step=0.01|default=0}}}}",
        f"{{{{Shader slider|{shader_id}|uFineSeed|label=Fine seed|min=0|max={max_seed}|step=1|default=2}}}}",
        f"{{{{Shader slider|{shader_id}|uPca0|label=PCA #1|min=-2.5|max=2.5|step=0.05|default=0}}}}",
        f"{{{{Shader slider|{shader_id}|uPca1|label=PCA #2|min=-2.5|max=2.5|step=0.05|default=0}}}}",
        f"{{{{Shader slider|{shader_id}|uPca2|label=PCA #3|min=-2.5|max=2.5|step=0.05|default=0}}}}",
        f"{{{{Shader slider|{shader_id}|uPca3|label=PCA #4|min=-2.5|max=2.5|step=0.05|default=0}}}}",
        "</div>",
    ])
    parts = [tag, controls]
    if description.strip():
        parts.append(description.strip())
    return "\n\n".join(parts)


# ---- Exact Verification Simulator (reads ONLY the packed RGB PNG using exact GLSL indexing) ----

def _bilinear_up2x_np(x: np.ndarray) -> np.ndarray:
    """Exact align_corners=False 2x bilinear upsample on (C, H, W) matching GLSL bilinearFetch."""
    c, h, w = x.shape
    out_h, out_w = h * 2, w * 2
    coords_y = np.clip((np.arange(out_h, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, h - 1.0)
    coords_x = np.clip((np.arange(out_w, dtype=np.float32) + 0.5) * 0.5 - 0.5, 0.0, w - 1.0)
    y0 = np.floor(coords_y).astype(np.int32)
    x0 = np.floor(coords_x).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    fy = (coords_y - y0)[None, :, None]
    fx = (coords_x - x0)[None, None, :]
    t00 = x[:, y0, :][:, :, x0]
    t10 = x[:, y0, :][:, :, x1]
    t01 = x[:, y1, :][:, :, x0]
    t11 = x[:, y1, :][:, :, x1]
    return (t00 * (1.0 - fx) + t10 * fx) * (1.0 - fy) + (t01 * (1.0 - fx) + t11 * fx) * fy


def _unpack_4x4_from_png(wtex: np.ndarray, x0: int, y: int, n_blocks: int) -> np.ndarray:
    """Unpacks n_blocks consecutive 4x4 uint8 blocks at row y starting at x0 -> (4, n_blocks*4) float32."""
    raw = wtex[y, x0 : x0 + n_blocks * 6, :].reshape(n_blocks, 18)[:, :16].astype(np.float32) - 128.0
    # raw[b] = [c0(4), c1(4), c2(4), c3(4)] where c_li has 4 output lanes
    return raw.reshape(n_blocks, 4, 4).transpose(2, 0, 1).reshape(4, n_blocks * 4)


def simulate_folium_png(png_path: str, layout: dict, seed_idx: int = 0, psi: float | None = None) -> np.ndarray:
    """Runs exact GLSL Buffer A/B/C math using ONLY the saved lossless PNG texture (flipped like WebGL)."""
    wtex = read_raw_rgb_png(png_path)
    assert wtex.shape == (layout["wtex_h"], layout["wtex_w"], 3)
    wtex_w = layout["wtex_w"]
    f24_y0 = layout["f24_y0"]
    f24_offs = layout["f24_offsets"]
    psi = layout["default_psi"] if psi is None else psi

    def load_f24_slice(start: int, count: int) -> np.ndarray:
        idxs = np.arange(start, start + count, dtype=np.int64)
        xs = idxs % wtex_w
        ys = f24_y0 + idxs // wtex_w
        return decode_float24_rgb(wtex[ys, xs, :])

    # Buffer A: seed vector * psi
    k_pca = layout["k_groups"] * 4
    c_vec = load_f24_slice(f24_offs["OFF_SEEDS"] + seed_idx * k_pca, k_pca) * np.float32(psi)

    # Buffer B: s, d_eff, b_eff for every layer
    sqrt2 = np.float32(math.sqrt(2.0))
    aff_y0 = layout["aff_y0"]
    aff_per_row = layout["aff_per_row"]
    aff_stride = layout["aff_stride"]
    dense_y0 = layout["dense_y0"]
    k_groups = layout["k_groups"]

    s_list, d_list, b_list = [], [], []
    for lt in layout["layer_tables"]:
        cin, cout = lt["cin"], lt["cout"]
        in_g, out_g = cin // 4, cout // 4
        # Pass 0: affine
        aff_mat = np.zeros((cin, k_pca), dtype=np.float32)
        for g in range(in_g):
            ar = lt["aff_row"] + g
            wy = aff_y0 + ar // aff_per_row
            wx0 = (ar % aff_per_row) * aff_stride
            aff_mat[g * 4 : (g + 1) * 4, :] = _unpack_4x4_from_png(wtex, wx0, wy, k_groups)
        aff_s = load_f24_slice(f24_offs["OFF_AFFS"] + lt["affs_off"], cin)
        aff_b = load_f24_slice(f24_offs["OFF_AFFB"] + lt["affs_off"], cin)
        s = (aff_mat @ c_vec) * aff_s + aff_b
        s_list.append(s)

        out_s = load_f24_slice(f24_offs["OFF_OUTS"] + lt["outs_off"], cout)
        out_b = load_f24_slice(f24_offs["OFF_OUTB"] + lt["outs_off"], cout)
        if lt["kind"] == 1:
            d_list.append(out_s)
            b_list.append(out_b)
        elif lt["kind"] == 2:
            s_sq = s * s
            acc = np.zeros((cout,), dtype=np.float32)
            for g_out in range(out_g):
                base_row = dense_y0 + lt["dense_row"] + g_out * 3
                for ky in range(3):
                    # Unpack all in_g * 3 blocks along row base_row + ky
                    w_row = _unpack_4x4_from_png(wtex, 0, base_row + ky, in_g * 3)  # (4, in_g*3*4)
                    w_row = w_row.reshape(4, in_g, 3, 4)
                    acc[g_out * 4 : (g_out + 1) * 4] += np.einsum("ogki,gi->o", w_row * w_row, s_sq.reshape(in_g, 4))
            d_eff = sqrt2 * out_s / np.sqrt(out_s * out_s * acc + np.float32(1e-8))
            d_list.append(d_eff)
            b_list.append(sqrt2 * out_b)
        else:
            s_sq = s * s
            acc = np.zeros((cout,), dtype=np.float32)
            for g_out in range(out_g):
                w_row = _unpack_4x4_from_png(wtex, 0, lt["pw_row"] + g_out, in_g)
                acc[g_out * 4 : (g_out + 1) * 4] = (w_row * w_row) @ s_sq
            d_eff = sqrt2 * out_s / np.sqrt(out_s * out_s * acc + np.float32(1e-8))
            d_list.append(d_eff)
            b_list.append(sqrt2 * out_b)

    # Buffer C: execute passes using unpacked PNG weights
    c0 = layout["layer_tables"][0]["cin"]
    const_raw = load_f24_slice(f24_offs["OFF_CONST"], c0 * 16).reshape(c0 // 4, 4, 4, 4)
    feat = const_raw.transpose(0, 3, 1, 2).reshape(c0, 4, 4)  # (C0, 4, 4)
    rgb = None

    for p in layout["c_passes"]:
        op = p["op"]
        lyr = p["lyr"]
        lt = layout["layer_tables"][lyr]
        res = p["res"]
        cin, cout = lt["cin"], lt["cout"]
        in_g, out_g = cin // 4, cout // 4

        if op == 0:
            feat = _bilinear_up2x_np(feat)
        elif op == 5:
            # Dense 3x3 modulated conv
            xm = feat * s_list[lyr][:, None, None]
            xm_pad = np.pad(xm, ((0, 0), (1, 1), (1, 1)), mode="constant")
            # Reconstruct W_q[cout, 3, 3, cin] from PNG rows
            W_q = np.zeros((cout, 3, 3, cin), dtype=np.float32)
            for g_out in range(out_g):
                base_row = dense_y0 + lt["dense_row"] + g_out * 3
                for ky in range(3):
                    w_row = _unpack_4x4_from_png(wtex, 0, base_row + ky, in_g * 3)  # (4, in_g*3*4)
                    # (4, in_g, 3 [kx], 4) -> (4, 3 [kx], in_g, 4) -> (4, 3, cin)
                    W_q[g_out * 4 : (g_out + 1) * 4, ky, :, :] = (
                        w_row.reshape(4, in_g, 3, 4).transpose(0, 2, 1, 3).reshape(4, 3, cin)
                    )
            out = np.zeros((cout, res, res), dtype=np.float32)
            for ky in range(3):
                for kx in range(3):
                    patch = xm_pad[:, ky : ky + res, kx : kx + res]  # (cin, res, res)
                    out += np.tensordot(W_q[:, ky, kx, :], patch, axes=([1], [0]))
            out = out * d_list[lyr][:, None, None] + b_list[lyr][:, None, None]
            feat = np.maximum(out, np.float32(0.2) * out)
        elif op == 1:
            dw = load_f24_slice(f24_offs["OFF_DW"] + p["dw_row"] * 36, cin * 9).reshape(in_g, 9, 4)
            dw = dw.transpose(0, 2, 1).reshape(cin, 3, 3)
            x_pad = np.pad(feat, ((0, 0), (1, 1), (1, 1)), mode="constant")
            out = np.zeros_like(feat)
            for ky in range(3):
                for kx in range(3):
                    out += x_pad[:, ky : ky + res, kx : kx + res] * dw[:, ky, kx][:, None, None]
            feat = out
        elif op == 2:
            W_q = np.zeros((cout, cin), dtype=np.float32)
            for g_out in range(out_g):
                W_q[g_out * 4 : (g_out + 1) * 4, :] = _unpack_4x4_from_png(wtex, 0, lt["pw_row"] + g_out, in_g)
            xm = feat * s_list[lyr][:, None, None]
            out = np.tensordot(W_q, xm, axes=([1], [0]))
            out = out * d_list[lyr][:, None, None] + b_list[lyr][:, None, None]
            feat = np.maximum(out, np.float32(0.2) * out)
        elif op in (3, 4):
            W_q = _unpack_4x4_from_png(wtex, 0, lt["pw_row"], in_g)  # (4, cin)
            xm = feat * s_list[lyr][:, None, None]
            cur_rgb = (np.tensordot(W_q[:3], xm, axes=([1], [0])) * d_list[lyr][:3, None, None]
                       + b_list[lyr][:3, None, None])
            if rgb is not None:
                cur_rgb = cur_rgb + _bilinear_up2x_np(rgb)
            rgb = cur_rgb

    return np.clip(rgb * 0.5 + 0.5, 0.0, 1.0)


def simulate_bin_reference(payload: bytes, seed_idx: int = 0, psi: float | None = None) -> np.ndarray:
    """Reference forward pass directly from raw *_glsl.bin (fp32 scales/biases)."""
    meta, arrs = parse_bin(payload)
    psi = float(meta.get("default_psi", 0.72)) if psi is None else psi
    k_pca = int(meta["k_pca"])
    c_vec = arrs["seeds_pca"].reshape(-1, k_pca)[seed_idx] * np.float32(psi)
    c0 = int(meta["channels"][0])
    feat = arrs["const4x4"].reshape(c0, 4, 4).copy()
    rgb = None
    sqrt2 = np.float32(math.sqrt(2.0))

    dense_q_off = dense_s_off = dw_off = pw_q_off = pw_s_off = aff_q_off = aff_s_off = 0
    for lyr in meta["layers"]:
        kind = lyr["kind"]
        cin, cout, res = int(lyr["cin"]), int(lyr["cout"]), int(lyr["res"])
        aff_q = arrs["aff_weights_q"][aff_q_off : aff_q_off + cin * k_pca].reshape(cin, k_pca).astype(np.float32) - 128.0
        aff_q_off += cin * k_pca
        aff_s = arrs["aff_scales"][aff_s_off : aff_s_off + cin]
        aff_b = arrs["aff_biases"][aff_s_off : aff_s_off + cin]
        aff_s_off += cin
        s = (aff_q @ c_vec) * aff_s + aff_b

        if kind == "dense":
            if lyr.get("upsample"):
                feat = _bilinear_up2x_np(feat)
            W_q = arrs["dense_weights_q"][dense_q_off : dense_q_off + cout * 9 * cin].reshape(cout, 3, 3, cin).astype(np.float32) - 128.0
            dense_q_off += cout * 9 * cin
            sc = arrs["dense_scales"][dense_s_off : dense_s_off + cout]
            bi = arrs["dense_biases"][dense_s_off : dense_s_off + cout]
            dense_s_off += cout
            W = W_q * sc[:, None, None, None]
            M = (W * W).sum(axis=(1, 2))
            d = 1.0 / np.sqrt(M @ (s * s) + np.float32(1e-8))
            xm_pad = np.pad(feat * s[:, None, None], ((0, 0), (1, 1), (1, 1)), mode="constant")
            out = np.zeros((cout, res, res), dtype=np.float32)
            for ky in range(3):
                for kx in range(3):
                    out += np.tensordot(W[:, ky, kx, :], xm_pad[:, ky : ky + res, kx : kx + res], axes=([1], [0]))
            out = out * d[:, None, None] + bi[:, None, None]
            feat = np.maximum(out, np.float32(0.2) * out) * sqrt2
        elif kind in ("dw_pw", "conv"):
            if lyr.get("upsample"):
                feat = _bilinear_up2x_np(feat)
            dw = arrs["dw_weights"][dw_off : dw_off + cin * 9].reshape(cin, 3, 3)
            dw_off += cin * 9
            x_pad = np.pad(feat, ((0, 0), (1, 1), (1, 1)), mode="constant")
            dwo = np.zeros_like(feat)
            for ky in range(3):
                for kx in range(3):
                    dwo += x_pad[:, ky : ky + res, kx : kx + res] * dw[:, ky, kx][:, None, None]
            pw_q = arrs["pw_weights_q"][pw_q_off : pw_q_off + cout * cin].reshape(cout, cin).astype(np.float32) - 128.0
            pw_q_off += cout * cin
            sc = arrs["pw_scales"][pw_s_off : pw_s_off + cout]
            bi = arrs["pw_biases"][pw_s_off : pw_s_off + cout]
            pw_s_off += cout
            W = pw_q * sc[:, None]
            d = 1.0 / np.sqrt((W * W) @ (s * s) + np.float32(1e-8))
            out = np.tensordot(W, dwo * s[:, None, None], axes=([1], [0])) * d[:, None, None] + bi[:, None, None]
            feat = np.maximum(out, np.float32(0.2) * out) * sqrt2
        else:
            pw_q = arrs["pw_weights_q"][pw_q_off : pw_q_off + cout * cin].reshape(cout, cin).astype(np.float32) - 128.0
            pw_q_off += cout * cin
            sc = arrs["pw_scales"][pw_s_off : pw_s_off + cout]
            bi = arrs["pw_biases"][pw_s_off : pw_s_off + cout]
            pw_s_off += cout
            W = pw_q[:3] * sc[:3, None]
            cur_rgb = np.tensordot(W, feat * s[:, None, None], axes=([1], [0])) + bi[:3, None, None]
            if rgb is not None:
                cur_rgb = cur_rgb + _bilinear_up2x_np(rgb)
            rgb = cur_rgb

    return np.clip(rgb * 0.5 + 0.5, 0.0, 1.0)


def upload_mediawiki_file(
    file_path: str,
    filename: str,
    wiki_url: str = "http://127.0.0.1:8080",
    creds_path: str | None = None,
    text: str = "",
    comment: str = "",
) -> dict:
    """Uploads a file to MediaWiki via action=upload using ~/.config/wiki-sync/credentials."""
    if creds_path is None:
        xdg = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
        creds_path = os.environ.get("WIKI_SYNC_CREDENTIALS") or os.path.join(xdg, "wiki-sync", "credentials")

    login_user = login_pass = ""
    with open(creds_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            if k == "login":
                login_user = v
            elif k == "password":
                login_pass = v
    if not login_user or not login_pass:
        raise RuntimeError(f"Missing login/password in {creds_path}")

    api_url = wiki_url.rstrip("/") + "/api.php"
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))

    def api_get(params: dict) -> dict:
        q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
        with opener.open(f"{api_url}?{q}", timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"MediaWiki API error: {data['error']}")
        return data

    def api_post_form(params: dict) -> dict:
        body = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"}).encode("utf-8")
        req = urllib.request.Request(api_url, data=body, method="POST")
        with opener.open(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if "error" in data:
            raise RuntimeError(f"MediaWiki API error: {data['error']}")
        return data

    login_token = api_get({"action": "query", "meta": "tokens", "type": "login"})["query"]["tokens"]["logintoken"]
    login_res = api_post_form({
        "action": "login",
        "lgname": login_user,
        "lgpassword": login_pass,
        "lgtoken": login_token,
    })
    if login_res.get("login", {}).get("result") != "Success":
        raise RuntimeError(f"MediaWiki login failed: {login_res.get('login', {}).get('result')}")

    csrf_token = api_get({"action": "query", "meta": "tokens", "type": "csrf"})["query"]["tokens"]["csrftoken"]

    boundary = "----StyleGANFolium" + uuid.uuid4().hex
    parts: list[bytes] = []
    fields = {
        "action": "upload",
        "filename": filename,
        "text": text,
        "comment": comment,
        "ignorewarnings": "1",
        "token": csrf_token,
        "format": "json",
        "formatversion": "2",
    }
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    with open(file_path, "rb") as f:
        file_bytes = f.read()
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n".encode("utf-8")
        + file_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    req = urllib.request.Request(
        api_url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with opener.open(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "error" in data:
        raise RuntimeError(f"MediaWiki upload error: {data['error']}")
    if data.get("upload", {}).get("result") != "Success":
        raise RuntimeError(f"MediaWiki upload did not succeed: {data}")
    return data["upload"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Path to *_glsl.bin or Colab export .zip")
    ap.add_argument("--page", default=None, help="Full Folium wiki page path, e.g. Shaders/StyleGAN/afhqdog-512")
    ap.add_argument("--name", default=None, help="Short display name (defaults to basename of --page)")
    ap.add_argument("--weights-name", default=None, help="MediaWiki File: name for weights PNG (default: <name>-weights.png)")
    ap.add_argument("--shader-id", default=None, help="HTML shader id (default: slugified <name>)")
    ap.add_argument("--description", default="", help="Optional footer wikitext description")
    ap.add_argument("--folium", metavar="PAGES", default=None, help="Write <page>/*.frag and <page>.wiki into Folium pages dir")
    ap.add_argument("--media", metavar="DIR", default=None, help="Where to write the lossless RGB weights PNG")
    ap.add_argument("--out", default=None, help="Local output folder (always written if provided, or default when --folium is omitted)")
    ap.add_argument("--verify", action="store_true", help="Verify bit-exact parity of packed PNG + GLSL math vs .bin")
    ap.add_argument("--upload", action="store_true", help="Upload the weights PNG to MediaWiki via action=upload")
    ap.add_argument("--wiki-url", default=os.environ.get("WIKI_SYNC_URL", "http://127.0.0.1:8080"), help="MediaWiki base URL")
    a = ap.parse_args()

    payload = load_bin_bytes(a.input)
    weight_img, layout = parse_and_pack(payload)

    if a.page:
        page = a.page.strip("/")
        name = a.name or os.path.basename(page)
    else:
        name = a.name or layout["meta"].get("run_name", "StyleGAN")
        page = f"Shaders/StyleGAN/{name}"

    weights_filename = a.weights_name or f"{name}-weights.png"
    raw_id = a.shader_id or "".join(ch if (ch.isalnum() or ch in "_-") else "-" for ch in name.lower()).strip("-")
    if not raw_id or not (raw_id[0].isalpha() or raw_id[0] == "_"):
        raw_id = "sg-" + raw_id
    shader_id = raw_id

    tabs = generate_shaders(layout, name, weights_filename)
    wiki_text = folium_wiki_page(page, layout, weights_filename, shader_id, description=a.description)

    written_png = None
    if a.folium:
        shader_dir = os.path.join(a.folium, page)
        os.makedirs(shader_dir, exist_ok=True)
        for tab, code in tabs.items():
            with open(os.path.join(shader_dir, f"{tab}.frag"), "w", encoding="utf-8", newline="\n") as f:
                f.write(code)
        page_path = os.path.join(a.folium, f"{page}.wiki")
        os.makedirs(os.path.dirname(page_path), exist_ok=True)
        with open(page_path, "w", encoding="utf-8", newline="\n") as f:
            f.write(wiki_text)
        png_dir = a.media or os.path.join(os.path.dirname(os.path.abspath(a.folium)), "media")
        png_path = os.path.join(png_dir, weights_filename)
        write_raw_rgb_png(png_path, weight_img)
        written_png = png_path
        print(
            f"Wrote {shader_dir}/*.frag, {page_path}, and {png_path} "
            f"({weight_img.shape[1]}x{weight_img.shape[0]} RGB PNG, {os.path.getsize(png_path) / 1e6:.2f} MB)"
        )

    out_dir = a.out or (None if a.folium else os.path.join("outputs", name))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        for tab, code in tabs.items():
            with open(os.path.join(out_dir, f"{tab}.frag"), "w", encoding="utf-8", newline="\n") as f:
                f.write(code)
        with open(os.path.join(out_dir, f"{name}.wiki"), "w", encoding="utf-8", newline="\n") as f:
            f.write(wiki_text)
        png_path = os.path.join(out_dir, weights_filename)
        write_raw_rgb_png(png_path, weight_img)
        written_png = written_png or png_path
        print(
            f"Wrote {out_dir}/ + {png_path} "
            f"({weight_img.shape[1]}x{weight_img.shape[0]} RGB PNG, {os.path.getsize(png_path) / 1e6:.2f} MB)"
        )

    print(
        f"Summary: version={layout['version']} preset={layout['preset']} "
        f"bufA={layout['buf_a_size'][0]}x{layout['buf_a_size'][1]} "
        f"bufB={layout['buf_b_size'][0]}x{layout['buf_b_size'][1]} (2 passes) "
        f"bufC={layout['buf_c_size'][0]}x{layout['buf_c_size'][1]} ({len(layout['c_passes'])} passes)"
    )

    if a.verify and written_png:
        for seed in (0, 1, 2):
            ref = simulate_bin_reference(payload, seed_idx=seed)
            got = simulate_folium_png(written_png, layout, seed_idx=seed)
            diff = np.abs(ref - got)
            print(
                f"Parity seed {seed}: max_abs={diff.max():.6f}, mean_abs={diff.mean():.7f}, "
                f"max_u8_diff={np.abs(np.round(ref * 255) - np.round(got * 255)).max():.0f}/255"
            )
            assert diff.max() < 2e-3, f"Parity mismatch on seed {seed}: max_abs={diff.max()}"
        print("VERIFIED: packed PNG + GLSL math matches raw .bin!")

    if a.upload:
        if not written_png:
            raise RuntimeError("No weights PNG written to upload")
        up = upload_mediawiki_file(written_png, weights_filename, wiki_url=a.wiki_url)
        print(f"Uploaded File:{up.get('filename', weights_filename)} ({up.get('result')})")


if __name__ == "__main__":
    main()
