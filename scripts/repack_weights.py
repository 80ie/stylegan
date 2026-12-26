#!/home/deer/projects/stylegan/.venv/bin/python
"""Repack a glitch-edited StyleGAN Folium weights image (or Audacity .raw/.wav) cleanly and safely.

What it does:
  1. Loads edited images (PNG/JPG/WebP/GIF/BMP) OR Audacity audio exports (.raw unsigned 8-bit PCM,
     or .wav 8/16/24/32-bit float PCM).
  2. Exports editable int8 weights to headerless .raw (--to-raw) or .wav (--to-wav) for Audacity
     databending, printing an exact timestamp map of every layer band at 44100 Hz.
  3. Optionally restricts edits to a single layer band (--band) or row range (--rows Y0:Y1),
     blends softly with the original (--blend 0.15), and/or recenters mean brightness (--recenter).
  4. Always restores the lossless top IEEE-754 float24 header rows (e.g. y = 0..52) from --orig
     so scales, biases, and seeds can never overflow to NaN/Inf.
  5. Strips alpha/ICC/metadata and writes a minimal zlib-9 24-bit RGB PNG (~2.8-2.9 MB).
  6. Renders a quick 4-seed preview image on CPU (never touches GPUs).

Examples:
  # Image editor (KolourPaint/GIMP/Krita) round-trip:
  ./scripts/repack_weights.py edited.png out.png
  ./scripts/repack_weights.py edited.png out.png --blend 0.15
  ./scripts/repack_weights.py edited.png out.png --band highres

  # Audacity round-trip via .raw (Unsigned 8-bit PCM, Mono, 44100 Hz):
  ./scripts/repack_weights.py --to-raw weights.raw
  ./scripts/repack_weights.py weights_glitched.raw out.png --blend 0.35

  # Audacity round-trip via .wav (just File -> Open in Audacity, then Export Audio -> WAV):
  ./scripts/repack_weights.py --to-wav weights.wav
  ./scripts/repack_weights.py weights_glitched.wav out.png --blend 0.35

  # Generate a labeled visual band guide overlay to open as a reference layer:
  ./scripts/repack_weights.py --guide outputs/animefaces-512-bitrot/weights_band_guide.png
"""
import argparse
import os
import struct
import sys
import time
import wave

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stylegan_folium as sf

DEFAULT_BIN = "/home/deer/projects/stylegan/models/animefaces_glsl_final.zip"
DEFAULT_ORIG = "/home/deer/projects/stylegan/outputs/animefaces-512/animefaces-512-weights.png"
DEFAULT_SEEDS = [2, 8, 17, 27]


def compute_bands(layout: dict) -> dict[str, tuple[int, int]]:
    """Top-down (image-editor y=0 at top) row slices [y0, y1) for each layer group."""
    h = layout["wtex_h"]
    f24_y0 = layout["f24_y0"]
    aff_y0 = layout["aff_y0"]
    dense_y0 = layout["dense_y0"]

    def glsl_to_td(y_lo: int, y_hi_excl: int) -> tuple[int, int]:
        return (h - y_hi_excl, h - y_lo)

    bands = {
        "header": glsl_to_td(f24_y0, h),
        "all": glsl_to_td(0, f24_y0),
        "affine": glsl_to_td(aff_y0, f24_y0),
        "dense": glsl_to_td(dense_y0, aff_y0),
        "highres": glsl_to_td(0, dense_y0),
    }
    by_res: dict[int, list[int]] = {}
    torgb_rows = []
    for lt in layout["layer_tables"]:
        if lt["kind"] == 2:
            r0 = dense_y0 + lt["dense_row"]
            r1 = r0 + (lt["cout"] // 4) * 3
            by_res.setdefault(lt["res"], []).extend([r0, r1])
        elif lt["kind"] == 1:
            torgb_rows.append(lt["pw_row"])
    for res, vals in sorted(by_res.items()):
        bands[f"{res}px"] = glsl_to_td(min(vals), max(vals))
    if torgb_rows:
        coarse_torgb = [r for r in torgb_rows if r < 8]
        if coarse_torgb:
            bands["torgb_coarse"] = glsl_to_td(min(coarse_torgb), max(coarse_torgb) + 1)
    return bands


def print_audio_map(bands: dict[str, tuple[int, int]], y0: int, y1: int, width: int, sample_rate: int) -> None:
    bytes_per_row = width * 3
    total_sec = ((y1 - y0) * bytes_per_row) / float(sample_rate)
    row_ms = (bytes_per_row / float(sample_rate)) * 1000.0
    print(f"  Audio timeline ({sample_rate} Hz Mono Unsigned 8-bit PCM): {total_sec:.2f}s total ({row_ms:.2f} ms per row)")
    order = ["affine", "32px", "16px", "8px", "4px", "highres"]
    for name in order:
        if name not in bands:
            continue
        by0, by1 = bands[name]
        lo, hi = max(by0, y0), min(by1, y1)
        if hi <= lo:
            continue
        t0 = ((lo - y0) * bytes_per_row) / float(sample_rate)
        t1 = ((hi - y0) * bytes_per_row) / float(sample_rate)
        print(f"    {t0:5.2f}s - {t1:5.2f}s  {name:<8s} (y={lo}..{hi - 1})")


def write_raw_or_wav(patch_u8: np.ndarray, out_path: str, as_wav: bool, sample_rate: int) -> None:
    raw = np.ascontiguousarray(patch_u8, dtype=np.uint8).tobytes()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    if as_wav:
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(1)  # Unsigned 8-bit PCM: 128 = 0.0 silence (exact match to int8 + 128 weights!)
            wf.setframerate(sample_rate)
            wf.writeframes(raw)
    else:
        with open(out_path, "wb") as f:
            f.write(raw)


def read_wav_as_u8(path: str) -> np.ndarray:
    """Reads 8-bit unsigned, 16-bit/24-bit signed, or 32-bit float RIFF WAV into uint8 [0..255] centered at 128."""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a valid RIFF/WAVE file")
    pos = 12
    fmt_tag = bits = channels = None
    data = None
    while pos + 8 <= len(blob):
        cid = blob[pos : pos + 4]
        csz = struct.unpack_from("<I", blob, pos + 4)[0]
        cbody = blob[pos + 8 : pos + 8 + csz]
        pos += 8 + csz + (csz & 1)
        if cid == b"fmt " and len(cbody) >= 16:
            fmt_tag, channels, _, _, _, bits = struct.unpack_from("<HHIIHH", cbody, 0)
            if fmt_tag == 0xFFFE and len(cbody) >= 40:  # WAVE_FORMAT_EXTENSIBLE
                fmt_tag = struct.unpack_from("<H", cbody, 24)[0]
        elif cid == b"data":
            data = cbody
    if fmt_tag is None or data is None:
        raise ValueError(f"Incomplete WAV chunks in {path}")
    if fmt_tag == 1 and bits == 8:
        arr = np.frombuffer(data, dtype=np.uint8)
    elif fmt_tag == 1 and bits == 16:
        s16 = np.frombuffer(data, dtype="<i2").astype(np.float32)
        arr = np.clip(np.round(s16 / 256.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    elif fmt_tag == 1 and bits == 24:
        b = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3)
        s32 = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8) | (b[:, 2].astype(np.int8).astype(np.int32) << 16))
        arr = np.clip(np.round(s32 / 65536.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    elif fmt_tag == 1 and bits == 32:
        s32 = np.frombuffer(data, dtype="<i4").astype(np.float32)
        arr = np.clip(np.round(s32 / 16777216.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    elif fmt_tag == 3 and bits == 32:
        f32 = np.frombuffer(data, dtype="<f4")
        arr = np.clip(np.round(f32 * 128.0 + 128.0), 0.0, 255.0).astype(np.uint8)
    else:
        raise ValueError(f"Unsupported WAV format_tag={fmt_tag}, bits={bits} in {path}")
    if channels and channels > 1:
        # If Audacity exported stereo by mistake, take channel 0 (or average)
        arr = arr.reshape(-1, channels)[:, 0]
        print(f"Note: WAV has {channels} channels; using channel 0", file=sys.stderr)
    return arr


def load_edited_audio_into_td(
    path: str, orig_td: np.ndarray, header_rows: int, y0: int, y1: int, force_raw: bool = False
) -> np.ndarray:
    """Loads .raw or .wav bytes into a top-down (H, W, 3) uint8 array, handling reverb tails/padding."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav" and not force_raw:
        samples = read_wav_as_u8(path)
    else:
        with open(path, "rb") as f:
            samples = np.frombuffer(f.read(), dtype=np.uint8)

    h, w, _ = orig_td.shape
    band_bytes = (y1 - y0) * w * 3
    int8_bytes = (h - header_rows) * w * 3
    full_bytes = h * w * 3

    def fit_bytes(arr: np.ndarray, target: int) -> np.ndarray:
        if arr.size == target:
            return arr
        delta = arr.size - target
        if delta > 0:
            print(f"Note: trimming {delta} trailing audio bytes (e.g. reverb/echo tail) to fit {target}", file=sys.stderr)
            return arr[:target]
        print(f"Note: padding {-delta} missing audio bytes with 128 (zero weight) to fit {target}", file=sys.stderr)
        out = np.full(target, 128, dtype=np.uint8)
        out[: arr.size] = arr
        return out

    # Auto-detect whether user exported the selected band, all int8 rows, or the full image
    candidates = [
        ("band", band_bytes, y0, y1),
        ("all_int8", int8_bytes, header_rows, h),
        ("full", full_bytes, 0, h),
    ]
    kind, target, ty0, ty1 = min(candidates, key=lambda c: abs(samples.size - c[1]))
    fitted = fit_bytes(samples, target).reshape(ty1 - ty0, w, 3)
    ed_td = orig_td.copy()
    ed_td[ty0:ty1] = fitted
    return ed_td


def write_band_guide(orig_td: np.ndarray, bands: dict[str, tuple[int, int]], out_path: str) -> None:
    h, w, _ = orig_td.shape
    base = Image.fromarray(orig_td).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    specs = [
        ("header",  (220, 30, 30, 115),  "DO NOT EDIT - IEEE-754 float24 header (scales, biases, seeds)"),
        ("affine",  (255, 165, 0, 65),   "affine - style modulation (global palette / identity)"),
        ("32px",    (50, 180, 255, 55),  "32px dense 3x3 - mid-scale shading, bangs, expression"),
        ("16px",    (90, 220, 120, 55),  "16px dense 3x3 - eyes, nose/mouth, hair silhouette"),
        ("8px",     (180, 110, 255, 55), "8px dense 3x3 - head shape, feature placement"),
        ("4px",     (255, 90, 180, 55),  "4px dense 3x3 - coarse layout & head angle"),
        ("highres", (0, 220, 210, 75),   "highres - 64..256px pointwise + all toRGB (texture & color)"),
    ]
    for key, rgba, label in specs:
        if key not in bands:
            continue
        y0, y1 = bands[key]
        if y1 <= y0:
            continue
        draw.rectangle([0, y0, w - 1, y1 - 1], fill=rgba)
        draw.line([(0, y0), (w - 1, y0)], fill=(255, 255, 255, 220), width=2)
        tag = f"y={y0}..{y1 - 1} ({y1 - y0}px) | {label}"
        draw.rectangle([8, y0 + 4, min(w - 8, 8 + len(tag) * 6 + 10), min(y1 - 2, y0 + 20)], fill=(0, 0, 0, 185))
        draw.text((13, y0 + 6), tag, fill=(255, 255, 255, 255))

    out = Image.alpha_composite(base, overlay).convert("RGB")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    out.save(out_path)
    print(f"Wrote band guide: {out_path} ({w}x{h})")


def render_preview(wtex_bottomup: np.ndarray, layout: dict, seeds: list[int], psi: float, out_path: str, size: int = 256) -> None:
    t0 = time.time()
    try:
        import torch
        import render_bitrot as rb
        torch.set_num_threads(min(16, os.cpu_count() or 8))
        r = rb.FastStyleGANRenderer(wtex_bottomup, layout)
        imgs = r.forward_latents(r.seeds[seeds] * psi, out_size=size)
    except Exception:
        tmp_png = "/tmp/_repack_preview_tmp.png"
        sf.write_raw_rgb_png(tmp_png, wtex_bottomup)
        arrs = []
        for s in seeds:
            im = (sf.simulate_folium_png(tmp_png, layout, seed_idx=s, psi=psi).transpose(1, 2, 0) * 255.0 + 0.5).astype(np.uint8)
            if size != im.shape[0]:
                im = np.asarray(Image.fromarray(im).resize((size, size), Image.BICUBIC), dtype=np.uint8)
            arrs.append(im)
        imgs = np.stack(arrs, axis=0)

    n = len(seeds)
    cols = min(n, 4)
    rows = (n + cols - 1) // cols
    grid = Image.new("RGB", (cols * size, rows * size))
    for i in range(n):
        grid.paste(Image.fromarray(imgs[i]), ((i % cols) * size, (i // cols) * size))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    grid.save(out_path)
    print(f"Rendered {n}-seed preview ({cols}x{rows} @ {size}px) -> {out_path} ({time.time() - t0:.2f}s)")


def resolve_band(bands: dict[str, tuple[int, int]], header_rows: int, h: int, band: str, rows_arg: str | None) -> tuple[int, int, str]:
    if rows_arg:
        parts = rows_arg.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --rows {rows_arg!r}; expected Y0:Y1")
        y0 = max(header_rows, int(parts[0]) if parts[0] else header_rows)
        y1 = min(h, int(parts[1]) if parts[1] else h)
        return y0, y1, f"rows {y0}..{y1 - 1}"
    if band not in bands or band == "header":
        valid = [k for k in bands if k != "header"]
        raise ValueError(f"Unknown --band {band!r}. Choose from: {', '.join(valid)}")
    y0, y1 = bands[band]
    y0 = max(header_rows, y0)
    return y0, y1, f"{band} (y={y0}..{y1 - 1})"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("edited", nargs="?", help="Edited weights image (PNG/JPG/WebP/BMP) or Audacity audio (.raw/.wav)")
    ap.add_argument("output", nargs="?", help="Output minimal 24-bit RGB PNG (default: <edited>_repacked.png)")
    ap.add_argument("--orig", default=DEFAULT_ORIG, help="Original clean weights PNG (source of float24 header & unedited bands)")
    ap.add_argument("--bin", default=DEFAULT_BIN, help="Model *_glsl.bin or .zip (for band layout & preview rendering)")
    ap.add_argument("--header-rows", type=int, default=None, help="Override protected top float24 row count (default: auto from --bin)")
    ap.add_argument("--band", default="all", help="Layer band: all, affine, dense, 32px, 16px, 8px, 4px, highres, torgb_coarse")
    ap.add_argument("--rows", default=None, help="Custom top-down row slice Y0:Y1 (inclusive:exclusive), overrides --band")
    ap.add_argument("--blend", type=float, default=1.0, help="Blend factor 0..1 of edited over original (e.g. 0.15 for subtle glitch)")
    ap.add_argument("--recenter", action="store_true", help="Recenter edited region's per-channel mean back to original (~128)")
    ap.add_argument("--from-raw", action="store_true", help="Force reading edited input as headerless Unsigned 8-bit PCM .raw")
    ap.add_argument("--to-raw", metavar="OUT_RAW", default=None, help="Export editable int8 weights to headerless .raw for Audacity and exit")
    ap.add_argument("--to-wav", metavar="OUT_WAV", default=None, help="Export editable int8 weights to 8-bit unsigned PCM .wav for Audacity and exit")
    ap.add_argument("--sample-rate", type=int, default=44100, help="Sample rate for --to-wav / audio timeline printout (default: 44100)")
    ap.add_argument("--no-resize", action="store_true", help="Error instead of resizing if edited image dimensions differ from original")
    ap.add_argument("--preview", default=None, help="Preview output PNG path (default: <output_stem>_preview.png)")
    ap.add_argument("--no-preview", action="store_true", help="Skip rendering the preview image")
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS, help="Seed indices for preview (default: 2 8 17 27)")
    ap.add_argument("--images", type=int, default=0, help="Generate X individual latent PNGs into <out_stem>_out/ (in addition to contact sheet)")
    ap.add_argument("--lerp", type=float, default=0.0, help="Generate a Y-second seamless looping latent walk MP4 into <out_stem>_out/")
    ap.add_argument("--lerp-fps", type=int, default=30, help="FPS for --lerp video (default: 30)")
    ap.add_argument("--lerp-keys", type=int, default=8, help="Number of keyframe seeds in --lerp loop (default: 8)")
    ap.add_argument("--out-size", type=int, default=512, help="Resolution for --images and --lerp outputs (default: 512)")
    ap.add_argument("--start-seed", type=int, default=0, help="Starting seed index for --images / --lerp (default: 0)")
    ap.add_argument("--psi", type=float, default=0.70, help="Truncation psi for preview / --images / --lerp (default: 0.70)")
    ap.add_argument("--preview-size", type=int, default=256, help="Tile size in px for preview (default: 256)")
    ap.add_argument("--guide", metavar="OUT_PNG", default=None, help="Write labeled visual band guide PNG and exit")
    args = ap.parse_args()

    payload = sf.load_bin_bytes(args.bin)
    _, layout = sf.parse_and_pack(payload)
    bands = compute_bands(layout)

    orig_td = np.asarray(Image.open(args.orig).convert("RGB"), dtype=np.uint8)
    h, w, _ = orig_td.shape
    assert (h, w) == (layout["wtex_h"], layout["wtex_w"]), (
        f"--orig size {(w, h)} does not match --bin layout {(layout['wtex_w'], layout['wtex_h'])}"
    )
    header_rows = args.header_rows if args.header_rows is not None else (h - layout["f24_y0"])
    y0, y1, band_name = resolve_band(bands, header_rows, h, args.band, args.rows)
    if y1 <= y0:
        raise ValueError(f"Empty editable row range [{y0}, {y1})")

    exported_only = False
    if args.guide:
        write_band_guide(orig_td, bands, args.guide)
        exported_only = True
    if args.to_raw:
        write_raw_or_wav(orig_td[y0:y1], args.to_raw, as_wav=False, sample_rate=args.sample_rate)
        print(f"Exported [{band_name}] -> {args.to_raw} ({os.path.getsize(args.to_raw):,} bytes, headerless Unsigned 8-bit PCM)")
        print("  Audacity import: File -> Import -> Raw Data... -> Unsigned 8-bit PCM, 1 Channel (Mono), 44100 Hz")
        print_audio_map(bands, y0, y1, w, args.sample_rate)
        exported_only = True
    if args.to_wav:
        write_raw_or_wav(orig_td[y0:y1], args.to_wav, as_wav=True, sample_rate=args.sample_rate)
        print(f"Exported [{band_name}] -> {args.to_wav} ({os.path.getsize(args.to_wav):,} bytes, Unsigned 8-bit PCM WAV)")
        print("  Open directly in Audacity (File -> Open), apply effects, then File -> Export Audio -> WAV")
        print_audio_map(bands, y0, y1, w, args.sample_rate)
        exported_only = True

    if not args.edited:
        if exported_only:
            return
        ap.error("Provide an edited weights file (.png/.jpg/.raw/.wav), or use --to-raw / --to-wav / --guide.")

    out_path = args.output
    if not out_path:
        stem, _ = os.path.splitext(args.edited)
        out_path = stem + "_repacked.png"

    ext = os.path.splitext(args.edited)[1].lower()
    if args.from_raw or ext in (".raw", ".pcm", ".wav"):
        ed_td = load_edited_audio_into_td(args.edited, orig_td, header_rows, y0, y1, force_raw=args.from_raw)
    else:
        ed_img = Image.open(args.edited).convert("RGB")
        if ed_img.size != (w, h):
            if args.no_resize:
                raise ValueError(f"Edited image size {ed_img.size} != original {(w, h)}")
            print(f"Warning: resizing edited image from {ed_img.size} -> {(w, h)} (NEAREST)", file=sys.stderr)
            ed_img = ed_img.resize((w, h), Image.NEAREST)
        ed_td = np.asarray(ed_img, dtype=np.uint8)

    alpha = float(np.clip(args.blend, 0.0, 1.0))
    res_td = orig_td.copy()
    orig_patch = orig_td[y0:y1].astype(np.float32)
    ed_patch = ed_td[y0:y1].astype(np.float32)

    if args.recenter:
        shift = orig_patch.mean(axis=(0, 1), keepdims=True) - ed_patch.mean(axis=(0, 1), keepdims=True)
        ed_patch = np.clip(ed_patch + shift, 0.0, 255.0)
        print(f"Recentered RGB shift: {shift.reshape(-1).round(2).tolist()}")

    mixed = orig_patch * (1.0 - alpha) + ed_patch * alpha
    res_td[y0:y1] = np.clip(np.round(mixed), 0.0, 255.0).astype(np.uint8)

    # Always guarantee exact bit-for-bit float24 header preservation
    res_td[:header_rows] = orig_td[:header_rows]
    assert np.array_equal(res_td[:header_rows], orig_td[:header_rows])

    res_bu = np.ascontiguousarray(res_td[::-1])
    sf.write_raw_rgb_png(out_path, res_bu)

    diff = np.abs(res_td[header_rows:].astype(np.int16) - orig_td[header_rows:].astype(np.int16))
    band_diff = np.abs(res_td[y0:y1].astype(np.int16) - orig_td[y0:y1].astype(np.int16))
    in_mb = os.path.getsize(args.edited) / 1e6
    out_mb = os.path.getsize(out_path) / 1e6
    print(
        f"Repacked [{band_name}, blend={alpha:.2f}] -> {out_path}\n"
        f"  Header protected: y=0..{header_rows - 1} ({header_rows} rows, bit-exact)\n"
        f"  Size: {in_mb:.2f} MB -> {out_mb:.2f} MB (24-bit RGB, zlib-9, no alpha/ICC)\n"
        f"  Band diff: mean={band_diff.mean():.2f}/127, max={band_diff.max()}, changed={(band_diff > 0).mean() * 100:.1f}%\n"
        f"  Full int8 diff: mean={diff.mean():.2f}/127, max={diff.max()}"
    )

    if not args.no_preview:
        prev_path = args.preview or (os.path.splitext(out_path)[0] + "_preview.png")
        render_preview(res_bu, layout, args.seeds, args.psi, prev_path, size=args.preview_size)

    if args.images > 0 or args.lerp > 0.0:
        import torch
        import render_bitrot as rb

        torch.set_num_threads(min(20, os.cpu_count() or 8))
        out_dir = os.path.splitext(out_path)[0] + "_out"
        os.makedirs(out_dir, exist_ok=True)
        renderer = rb.FastStyleGANRenderer(res_bu, layout)
        num_seeds_avail = renderer.num_seeds

        if args.images > 0:
            t_img = time.time()
            img_seeds = [(args.start_seed + i) % num_seeds_avail for i in range(args.images)]
            vecs = renderer.seeds[img_seeds] * args.psi
            imgs_all = []
            for i in range(0, len(img_seeds), 32):
                batch = renderer.forward_latents(vecs[i : i + 32], out_size=args.out_size)
                for j, arr in enumerate(batch):
                    s = img_seeds[i + j]
                    Image.fromarray(arr).save(os.path.join(out_dir, f"seed{s:03d}.png"))
                    imgs_all.append(arr)
            # Also save a contact sheet
            cols = min(len(imgs_all), int(np.ceil(np.sqrt(len(imgs_all)))))
            rows = (len(imgs_all) + cols - 1) // cols
            tile = min(256, args.out_size)
            grid = Image.new("RGB", (cols * tile, rows * tile))
            for idx, arr in enumerate(imgs_all):
                im = Image.fromarray(arr)
                if tile != args.out_size:
                    im = im.resize((tile, tile), Image.BICUBIC)
                grid.paste(im, ((idx % cols) * tile, (idx // cols) * tile))
            grid.save(os.path.join(out_dir, "contact_sheet.png"))
            print(f"Generated {len(imgs_all)} images ({args.out_size}px) + contact_sheet.png -> {out_dir}/ ({time.time() - t_img:.1f}s)")

        if args.lerp > 0.0:
            t_vid = time.time()
            total_frames = max(2, int(round(args.lerp * args.lerp_fps)))
            k_keys = max(2, min(args.lerp_keys, total_frames))
            key_seeds = [(args.start_seed + i) % num_seeds_avail for i in range(k_keys)]
            # Sample periodic Catmull-Rom at exact total_frames evenly spaced points over [0, k_keys)
            keys = renderer.seeds[key_seeds] * args.psi
            norms = torch.linalg.norm(keys, dim=-1, keepdim=True).clamp(min=1e-6)
            walk_list = []
            for f in range(total_frames):
                pos = (f / float(total_frames)) * k_keys
                i0 = int(pos) % k_keys
                u = pos - int(pos)
                u2, u3 = u * u, u * u * u
                p0, p1, p2, p3 = keys[(i0 - 1) % k_keys], keys[i0], keys[(i0 + 1) % k_keys], keys[(i0 + 2) % k_keys]
                raw = 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u2 + (-p0 + 3 * p1 - 3 * p2 + p3) * u3)
                tgt_n = (1.0 - u) * norms[i0] + u * norms[(i0 + 1) % k_keys]
                walk_list.append(raw * (tgt_n / torch.linalg.norm(raw).clamp(min=1e-6)))
            walk_vecs = torch.stack(walk_list, dim=0)
            mp4_path = os.path.join(out_dir, f"lerp_{args.lerp:g}s.mp4")
            rb.render_mp4(renderer, walk_vecs, mp4_path, fps=args.lerp_fps, size=args.out_size, batch_size=32)
            print(f"Generated {args.lerp:g}s lerp ({total_frames} frames @ {args.lerp_fps}fps, {args.out_size}px, {os.path.getsize(mp4_path)/1e6:.2f} MB) -> {mp4_path} ({time.time() - t_vid:.1f}s)")


if __name__ == "__main__":
    main()
