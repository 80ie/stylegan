#!/usr/bin/env bash
# Oh!X + LOGiN + Technopolis colour pages (scripts/pack_mags_dataset.py), plus an 'art' class for full-page artwork
# (scripts/clip_tag.py + scripts/art_labels.py). Runs 00000-00004 in runs/mags-color trained on the 4 magazine classes.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export DATA="${DATA:-$ROOT_DIR/datasets/mags-color-1024x1024.zip}"
export OUTDIR="${OUTDIR:-runs/mags-color-art}"
export DESC="${DESC:-mags-color-art}"
export INDEX_FILE="${INDEX_FILE:-$ROOT_DIR/datasets/subsets/mags-color-weighted-art.json}" # Ads, full-bleed and art pages 2x each.
export LABEL_FILE="${LABEL_FILE:-$ROOT_DIR/datasets/subsets/mags-color-labels-art.json}"   # ohx, login, login-wide, technopolis, art.
export BASE_PKL="${BASE_PKL:-$ROOT_DIR/models/mags-color-stylegan2-cond5-004500.pkl}"     # mags-color 00004 4500 (FID 11.5), widened by make_conditional.py.
export COND="${COND:-1}"
export RESUME_KIMG="${RESUME_KIMG:-auto}"
export KIMG="${KIMG:-6000}"
export GAMMA="${GAMMA:-40}"    # 80 blew up ohx-color run 00003.
export FREEZED="${FREEZED:-0}" # 10x the colour data; D's high-res blocks should learn the new magazines' print.
export GLR="${GLR:-0.00025}"   # Halved at each FID plateau: 1e-3 at ~14.7 (00001, 2400 kimg), 5e-4 at ~11.7 (00003, 3360 kimg).
export DLR="${DLR:-0.00025}"
export EMA_KIMG="${EMA_KIMG:-20}"
export AUG="${AUG:-fixed}"
export AUG_P="${AUG_P:-0.3}" # 0.55 held 3k pages; ~31k memorize far slower. Raise if the held-out D gap opens.
export AUG_PIPE="${AUG_PIPE:-bgfnc-norot}"
export SNAP="${SNAP:-15}" # Snapshot + FID every 60 kimg (~1.2 h duo); each FID costs ~7 min.
export IMG_SNAP="${IMG_SNAP:-5}"

exec "$ROOT_DIR/train_ohx.sh" "$@"
