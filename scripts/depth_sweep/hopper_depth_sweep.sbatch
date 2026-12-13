#!/bin/bash
#SBATCH --job-name=cs795-depth-sweep-qwen3
#SBATCH --account=ateniese
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.out
#SBATCH --error=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.err
# EXPLORATORY_POSTHOC_2026-11-22 — not prespecified as primary; does not replace any frozen result

set -euo pipefail
: "${CS795_RELEASE:?Set CS795_RELEASE to the immutable depth-sweep release directory}"
cd "$CS795_RELEASE"
export PYTHONPATH="$CS795_RELEASE/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/ygoonati/cs795-safety-probes/hf-home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
CS795_PYTHON=/scratch/ygoonati/cs795-safety-probes/.venv/bin/python
CS795_RUN=/scratch/ygoonati/cs795-safety-probes/runs/depth-sweep-qwen3-${SLURM_JOB_ID}
if [ -e "$CS795_RUN" ]; then
  echo "Run directory already exists" >&2
  exit 2
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"$CS795_PYTHON" scripts/depth_sweep/run_extraction.py \
  --release-root "$CS795_RELEASE" \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --run-dir "$CS795_RUN"
