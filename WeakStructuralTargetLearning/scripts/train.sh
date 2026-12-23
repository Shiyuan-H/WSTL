#!/usr/bin/env bash
set -euo pipefail
# Run from the repository root.
if [[ $# -lt 3 || $# -gt 6 ]]; then
    echo "Usage: bash scripts/train.sh <LA|Pancreas|brats19> <10|20> <seed> [gpu] [data_root] [output_dir]" >&2
    exit 2
fi
dataset="$1"
ratio="$2"
seed="$3"
gpu="${4:-0}"
data_root="${5:-../dataset/${dataset}/Flods}"
output_dir="${6:-runs/${dataset}_${ratio}pct_seed${seed}}"

case "${dataset}:${ratio}" in
    LA:10) labeled=8; total=80; iterations=14000 ;;
    LA:20) labeled=16; total=80; iterations=14000 ;;
    Pancreas:10) labeled=6; total=62; iterations=14000 ;;
    Pancreas:20) labeled=12; total=62; iterations=14000 ;;
    brats19:10) labeled=25; total=250; iterations=29000 ;;
    brats19:20) labeled=50; total=250; iterations=29000 ;;
    *) echo "Unsupported dataset or annotation ratio" >&2; exit 2 ;;
esac

python train.py --dataset "$dataset" --data-root "$data_root" \
    --labeled_idxs "$labeled" --total_idxs "$total" \
    --self_iterations 1000 --max_iterations "$iterations" \
    --batch_size 4 --labeled_bs 2 --base_lr 0.01 --deterministic 1 \
    --seed "$seed" --gpu "$gpu" --model WSTL --output-dir "$output_dir"
