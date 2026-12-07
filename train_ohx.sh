#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
NVME_DATA="$ROOT_DIR/datasets/ohx-1024x1024.zip"
HDD_DATA="/mnt/storage/archives/OhX/ohx_stylegan_1024/ohx-1024x1024.zip"

if [[ -n "${DATA:-}" ]]; then
	DATASET="$DATA"
	WORKERS="${WORKERS:-3}"
elif [[ -f "$NVME_DATA" ]]; then
	DATASET="$NVME_DATA"
	WORKERS="${WORKERS:-3}"
else
	DATASET="$HDD_DATA"
	WORKERS="${WORKERS:-2}"
	echo "Warning: using HDD dataset at $DATASET (copy to $NVME_DATA to avoid I/O bottleneck)" >&2
fi

OUTDIR="${OUTDIR:-runs/ohx}"
if [[ "$OUTDIR" = /* ]]; then
	OUTDIR_ABS="$OUTDIR"
else
	OUTDIR_ABS="$ROOT_DIR/stylegan3/$OUTDIR"
fi

LOCAL_FFHQ_F="$ROOT_DIR/models/stylegan2/stylegan2-ffhq-1024x1024.pkl"
if [[ -f "$LOCAL_FFHQ_F" ]]; then
	FFHQ_PKL="$LOCAL_FFHQ_F"
else
	FFHQ_PKL="https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-1024x1024.pkl"
fi
BASE_PKL="${BASE_PKL:-$FFHQ_PKL}"

if [[ "${RESUME:-}" == "ffhq" ]]; then
	RESUME_PKL="$FFHQ_PKL"
elif [[ -f "${RESUME:-}" ]]; then
	RESUME_PKL="$(realpath "$RESUME")" # train.py runs from stylegan3/.
elif [[ -n "${RESUME:-}" ]]; then
	RESUME_PKL="$RESUME"
else
	LATEST_CKPT=""
	if [[ -d "$OUTDIR_ABS" ]]; then
		LATEST_CKPT=$(find "$OUTDIR_ABS" -maxdepth 2 -type f \
			-name 'network-snapshot-*.pkl' ! -name 'network-snapshot-000000.pkl' \
			-printf '%T@ %p\n' | sort -nr | awk 'NR==1 { sub(/^[^ ]+ /, ""); p=$0 } END { print p }')
	fi
	if [[ -n "$LATEST_CKPT" ]]; then
		RESUME_PKL="$LATEST_CKPT"
	else
		RESUME_PKL="$BASE_PKL"
	fi
fi

# RESUME_KIMG=auto reads the cumulative kimg from the pickle name (*-NNNNNN.pkl).
RESUME_KIMG="${RESUME_KIMG:-0}"
if [[ "$RESUME_KIMG" == "auto" ]]; then
	if [[ "$(basename "$RESUME_PKL")" =~ -([0-9]{6})\.pkl$ ]]; then
		RESUME_KIMG=$((10#${BASH_REMATCH[1]}))
	else
		RESUME_KIMG=0
	fi
fi

# MODE=duo  : both GPUs (default).
# MODE=solo : display-safe — pin everything to the non-display GPU,
#             auto-detected (override with SOLO_GPU).
MODE="${MODE:-duo}"
# Match CUDA numbering to nvidia-smi/PCI order so SOLO_GPU and BATCH_SPLIT are stable.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "$MODE" == "solo" ]]; then
	if [[ -z "${SOLO_GPU:-}" ]]; then
		SOLO_GPU=$(nvidia-smi --query-gpu=index,display_active --format=csv,noheader 2>/dev/null |
			awk -F', *' '$2=="Disabled"{print $1; exit}' || true)
		if [[ -z "${SOLO_GPU:-}" ]]; then
			echo "Warning: no display-free GPU detected, defaulting SOLO_GPU=1" >&2
			SOLO_GPU=1
		fi
	fi
	export CUDA_VISIBLE_DEVICES="$SOLO_GPU"
	GPUS=1
else
	GPUS="${GPUS:-2}"
	# GPU0 (4070 Ti S) is ~1.7x faster than GPU1 (5060 Ti); 20/12 balances --batch=32. Set empty for an equal split.
	BATCH_SPLIT="${BATCH_SPLIT-20,12}"
fi

BATCH="${BATCH:-32}"
BATCH_GPU="${BATCH_GPU:-4}"
GAMMA="${GAMMA:-40}"
GLR="${GLR:-0.001}"
DLR="${DLR:-0.001}"
EMA_KIMG="${EMA_KIMG:-25}"
AUG="${AUG:-ada}"
AUG_PIPE="${AUG_PIPE:-bgcfnc-norot}"
AUG_P="${AUG_P:-0.3}"
ADA_TARGET="${ADA_TARGET:-0.75}"
FREEZED="${FREEZED:-0}"
COND="${COND:-0}"
INDEX_FILE="${INDEX_FILE:-}"
LABEL_FILE="${LABEL_FILE:-}"
KIMG="${KIMG:-3000}"
SNAP="${SNAP:-15}"
IMG_SNAP="${IMG_SNAP:-5}"
METRICS="${METRICS:-fid50k_full}"
DESC="${DESC:-ohx-ffhq1024}"

DASH_HOST="${DASH_HOST:-0.0.0.0}"
DASH_PORT="${DASH_PORT:-6008}"
START_DASH="${START_DASH:-1}"

# Keep any temp artifacts off noexec /tmp.
export TMPDIR="${TMPDIR:-$HOME/.cache/stylegan-tmp}"
mkdir -p "$TMPDIR"

cd "$ROOT_DIR/stylegan3"

IS_DRY_RUN=0
for arg in "$@"; do
	if [[ "$arg" == "--dry-run" || "$arg" == "-n" ]]; then
		IS_DRY_RUN=1
		break
	fi
done

# One dashboard serves every run under stylegan3/runs, so any running instance will do.
if [[ "$START_DASH" == "1" && "$IS_DRY_RUN" == "0" ]]; then
	if pgrep -f "[s]cripts/dashboard\.py" >/dev/null; then
		echo "Dashboard already running"
	else
		DASH_LOG="$TMPDIR/dashboard-$DASH_PORT.log"
		nohup "$PYTHON" "$ROOT_DIR/scripts/dashboard.py" --host "$DASH_HOST" --port "$DASH_PORT" \
			>"$DASH_LOG" 2>&1 </dev/null &
		echo "Started dashboard on http://$DASH_HOST:$DASH_PORT (log: $DASH_LOG)"
	fi
fi

echo "Resuming from: $RESUME_PKL (kimg $RESUME_KIMG)"

AUG_ARGS=(--aug="$AUG")
if [[ "$AUG" == "fixed" ]]; then
	AUG_ARGS+=(--aug-pipe="$AUG_PIPE" --p="$AUG_P")
elif [[ "$AUG" == "ada" ]]; then
	AUG_ARGS+=(--aug-pipe="$AUG_PIPE" --target="$ADA_TARGET")
fi

EXTRA_ARGS=()
if [[ -n "${BATCH_SPLIT:-}" && "$GPUS" -gt 1 ]]; then
	EXTRA_ARGS+=(--batch-split="$BATCH_SPLIT")
fi
if [[ -n "$INDEX_FILE" ]]; then
	EXTRA_ARGS+=(--index-file="$INDEX_FILE")
fi
if [[ -n "$LABEL_FILE" ]]; then
	EXTRA_ARGS+=(--label-file="$LABEL_FILE")
fi

exec "$PYTHON" train.py \
	--outdir="$OUTDIR" \
	--cfg=stylegan2 \
	--data="$DATASET" \
	--gpus="$GPUS" \
	--batch="$BATCH" \
	--batch-gpu="$BATCH_GPU" \
	--mbstd-group=4 \
	--gamma="$GAMMA" \
	--glr="$GLR" \
	--dlr="$DLR" \
	--ema-kimg="$EMA_KIMG" \
	--mirror=0 \
	"${AUG_ARGS[@]}" \
	--resume="$RESUME_PKL" \
	--resume-kimg="$RESUME_KIMG" \
	--freezed="$FREEZED" \
	--cond="$COND" \
	--kimg="$KIMG" \
	--tick=4 \
	--snap="$SNAP" \
	--img-snap="$IMG_SNAP" \
	--metrics="$METRICS" \
	--workers="$WORKERS" \
	--desc="$DESC" \
	"${EXTRA_ARGS[@]}" \
	"$@"
