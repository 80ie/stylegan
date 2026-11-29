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

LOCAL_FFHQ_F="$ROOT_DIR/models/stylegan2/stylegan2-ffhq-1024x1024.pkl"
if [[ -n "${RESUME:-}" ]]; then
	RESUME_PKL="$RESUME"
elif [[ -f "$LOCAL_FFHQ_F" ]]; then
	RESUME_PKL="$LOCAL_FFHQ_F"
else
	RESUME_PKL="https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan2/versions/1/files/stylegan2-ffhq-1024x1024.pkl"
fi

OUTDIR="${OUTDIR:-runs/ohx}"

# MODE=duo  : both GPUs (default).
# MODE=solo : display-safe — pin everything to the non-display GPU,
#             auto-detected (override with SOLO_GPU).
MODE="${MODE:-duo}"
if [[ "$MODE" == "solo" ]]; then
	# Match CUDA numbering to nvidia-smi/PCI order so SOLO_GPU is stable.
	export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
fi

BATCH="${BATCH:-32}"
BATCH_GPU="${BATCH_GPU:-4}"
GAMMA="${GAMMA:-10}"
KIMG="${KIMG:-3000}"
SNAP="${SNAP:-25}"
IMG_SNAP="${IMG_SNAP:-5}"
METRICS="${METRICS:-fid50k_full}"
DESC="${DESC:-ohx-ffhq1024}"

TB_BIN="${TB_BIN:-$ROOT_DIR/.venv/bin/tensorboard}"
TB_HOST="${TB_HOST:-127.0.0.1}"
TB_PORT="${TB_PORT:-6006}"
START_TB="${START_TB:-1}"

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

if [[ "$START_TB" == "1" && "$IS_DRY_RUN" == "0" ]]; then
	if ss -tlnH "sport = :$TB_PORT" 2>/dev/null | grep -q . || pgrep -f "[t]ensorboard.*--port[= ]$TB_PORT" >/dev/null 2>&1; then
		echo "TensorBoard already running on port $TB_PORT (http://$TB_HOST:$TB_PORT)"
	else
		if [[ -n "${TB_LOGDIR:-}" ]]; then
			LOGDIR="$TB_LOGDIR"
		elif [[ "$OUTDIR" == runs/* ]]; then
			LOGDIR="$OUTDIR"
		else
			LOGDIR="$OUTDIR"
		fi
		mkdir -p "$LOGDIR"
		TB_LOG="$TMPDIR/tensorboard-$TB_PORT.log"
		nohup "$TB_BIN" --logdir "$LOGDIR" --host "$TB_HOST" --port "$TB_PORT" \
			>"$TB_LOG" 2>&1 </dev/null &
		echo "Started TensorBoard on http://$TB_HOST:$TB_PORT (logdir: $LOGDIR, log: $TB_LOG)"
	fi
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
	--mirror=0 \
	--aug=ada \
	--aug-pipe=bgc-norot \
	--target=0.6 \
	--resume="$RESUME_PKL" \
	--freezed=0 \
	--kimg="$KIMG" \
	--tick=4 \
	--snap="$SNAP" \
	--img-snap="$IMG_SNAP" \
	--metrics="$METRICS" \
	--workers="$WORKERS" \
	--desc="$DESC" \
	"$@"
