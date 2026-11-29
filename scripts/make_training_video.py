#!/usr/bin/env python3
"""Stitch StyleGAN3 `fakes*.png` snapshot grids across a parent run dir into a video.

Walks numbered run subdirs (e.g. runs/fashion/00007-*, 00008-*, ...) in order, and
within each takes `fakes_init.png` followed by `fakes000010.png`, `fakes000020.png`, ...

Usage:
    python make_training_video.py runs/fashion progress.mp4 --fps 30
    python make_training_video.py runs/fashion/00010-* progress.mp4 --fps 24 --no-init
    python make_training_video.py runs/fashion progress.mp4 --max-dim 1920
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

# Training loop writes run subdirs as `NNNNN-<descr>` (see train.py). The numeric
# prefix is zero-padded so lexicographic sort matches chronological order.
RUN_DIR_RE = re.compile(r'^(\d{5})-')

# `fakes{cur_nimg//1000:06d}.png` from training_loop.py; `fakes_init.png` is the
# pre-training snapshot (or, for resumed runs, the snapshot at resume).
FAKES_RE = re.compile(r'^fakes(\d+)\.png$')


def gather_run_frames(run_dir, include_init):
    """Return ordered list of fakes paths within a single run dir."""
    frames = []
    if include_init:
        init = os.path.join(run_dir, 'fakes_init.png')
        if os.path.isfile(init):
            frames.append(init)
    numbered = []
    for entry in os.scandir(run_dir):
        m = FAKES_RE.match(entry.name)
        if m and entry.is_file():
            numbered.append((int(m.group(1)), entry.path))
    numbered.sort()
    frames.extend(p for _, p in numbered)
    return frames


def gather_all_frames(root, include_init):
    """If `root` has fakes directly, treat it as a single run; else walk numbered subdirs."""
    direct = gather_run_frames(root, include_init)
    if direct:
        return direct
    subdirs = []
    for entry in os.scandir(root):
        if entry.is_dir() and RUN_DIR_RE.match(entry.name):
            subdirs.append((entry.name, entry.path))
    subdirs.sort()
    frames = []
    for _, path in subdirs:
        frames.extend(gather_run_frames(path, include_init))
    return frames


def quote_for_concat(path):
    # ffmpeg concat demuxer quotes file paths with `'`; embedded `'` becomes `'\''`.
    return "'" + path.replace("'", r"'\''") + "'"


def write_concat_file(frames, fps, out_path):
    # Each still gets `duration 1/fps` so the demuxer emits one frame per image.
    # The last entry needs the file line repeated, otherwise ffmpeg drops the
    # final frame. See ffmpeg's concat-demuxer docs.
    # Absolute paths: ffmpeg resolves relative entries against the concat file's
    # directory (here /tmp/...), not the caller's cwd.
    dur = 1.0 / fps
    abs_frames = [os.path.abspath(p) for p in frames]
    with open(out_path, 'w') as f:
        for p in abs_frames:
            f.write(f"file {quote_for_concat(p)}\n")
            f.write(f"duration {dur}\n")
        f.write(f"file {quote_for_concat(abs_frames[-1])}\n")


def run_ffmpeg(concat_file, output, fps, max_dim, crf, preset):
    if max_dim is not None:
        # Two scale passes: cap height, then cap width, each preserving aspect
        # with `-2` (round to even). yuv420p requires even dims.
        scale = (
            f"scale=-2:'min(ih,{max_dim})',"
            f"scale='min(iw,{max_dim})':-2"
        )
    else:
        # Native res: just guarantee even dims for yuv420p.
        scale = "scale='trunc(iw/2)*2':'trunc(ih/2)*2'"
    vf = f"{scale},fps={fps}"
    cmd = [
        'ffmpeg', '-y',
        '-f', 'concat', '-safe', '0', '-i', concat_file,
        '-vf', vf,
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
        '-preset', preset, '-crf', str(crf),
        '-movflags', '+faststart',
        output,
    ]
    print('running:', ' '.join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('run_dir', help='Parent dir (e.g. runs/fashion) or a single run dir')
    p.add_argument('output', help='Output video path (e.g. progress.mp4)')
    p.add_argument('--fps', type=float, default=30.0, help='Output frame rate (default: 30)')
    p.add_argument('--no-init', action='store_true', help='Skip fakes_init.png frames')
    p.add_argument('--max-dim', type=int, default=None,
                   help='Cap longest side (px), e.g. 1920. Default: native resolution.')
    p.add_argument('--crf', type=int, default=18,
                   help='libx264 CRF, lower is higher quality (default: 18)')
    p.add_argument('--preset', default='medium', help='libx264 preset (default: medium)')
    p.add_argument('--dry-run', action='store_true', help='List frames and exit')
    args = p.parse_args()

    if not os.path.isdir(args.run_dir):
        sys.exit(f"not a directory: {args.run_dir}")

    frames = gather_all_frames(args.run_dir, include_init=not args.no_init)
    if not frames:
        sys.exit(f"no fakes*.png found under {args.run_dir}")
    print(f"found {len(frames)} frames", file=sys.stderr)
    print(f"  first: {frames[0]}", file=sys.stderr)
    print(f"  last:  {frames[-1]}", file=sys.stderr)
    duration_s = len(frames) / args.fps
    print(f"  duration at {args.fps} fps: {duration_s:.1f}s", file=sys.stderr)

    if args.dry_run:
        for f in frames:
            print(f)
        return

    with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False) as tf:
        concat_path = tf.name
    try:
        write_concat_file(frames, args.fps, concat_path)
        run_ffmpeg(concat_path, args.output, args.fps, args.max_dim, args.crf, args.preset)
    finally:
        os.unlink(concat_path)


if __name__ == '__main__':
    main()
