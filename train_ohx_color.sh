#!/usr/bin/env bash
# Colour-page fine-tune of the full-magazine model. Same knobs as train_ohx.sh.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export OUTDIR="${OUTDIR:-runs/ohx-color}"
export DESC="${DESC:-ohx-color}"
export INDEX_FILE="${INDEX_FILE:-$ROOT_DIR/datasets/subsets/ohx-color-weighted.json}"
export BASE_PKL="${BASE_PKL:-$ROOT_DIR/models/ohx-stylegan2-000940.pkl}"
export RESUME_KIMG="${RESUME_KIMG:-auto}"
export GAMMA="${GAMMA:-40}"
export FREEZED="${FREEZED:-10}"  # D blocks 1024..256px frozen; 128px and below adapt to colour pages.
export GLR="${GLR:-0.001}"
export DLR="${DLR:-0.001}"
export EMA_KIMG="${EMA_KIMG:-20}"
export AUG="${AUG:-fixed}"  # ADA reads the honest real/fake gap as D overfitting; check scripts/eval_d_gap.py instead.
export AUG_P="${AUG_P:-0.55}"  # 0.45 (run 00005) let D start memorizing by 1180 kimg.
export AUG_PIPE="${AUG_PIPE:-bgfnc-norot}"  # Hue/sat aug at p=0.85 collapsed the palette.
export ADA_TARGET="${ADA_TARGET:-0.7}"
export SNAP="${SNAP:-10}"
export IMG_SNAP="${IMG_SNAP:-5}"
export TB_PORT="${TB_PORT:-6007}"

exec "$ROOT_DIR/train_ohx.sh" "$@"
