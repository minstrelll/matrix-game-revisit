#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [ -x venv/bin/python ]; then
    python_cmd=venv/bin/python
else
    python_cmd=python
fi
# On shared machines prefer low utilization among cards with the documented VRAM.
if [ -z "${CUDA_VISIBLE_DEVICES+x}" ] && command -v nvidia-smi >/dev/null; then
    cards=$(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits)
    selected=$(awk -F', *' '$2 >= 24576 {print $3, $2, $1}' <<<"$cards" | sort -k1,1n -k2,2nr | awk 'NR==1 {print $3}')
    if [ -n "$selected" ]; then
        export CUDA_VISIBLE_DEVICES="$selected"
        echo "Selected GPU $selected"
    fi
fi
image=${1:-inputs/road393.png}
blocks=${2:-5}
mkdir -p runs
session_dir=$(mktemp -d runs/session-XXXXXXXX)
export TORCH_COMPILE_DISABLE=${TORCH_COMPILE_DISABLE:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
exec "$python_cmd" interact.py --upstream upstream/Matrix-Game-2 --weights weights --image "$image" --blocks "$blocks" --output "$session_dir/video"
