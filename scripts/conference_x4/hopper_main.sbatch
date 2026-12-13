#!/bin/bash
# EXPLORATORY_POSTHOC_2026-11-30 — X4 extraction (forward passes only); does not replace any frozen result
# Submit with: sbatch --partition=contrib-gpuq --job-name=cs795-x4-main-<model> --export=ALL,CS795_RELEASE=<release>,CS795_MODEL=<qwen3|qwen25|llama31|phi4mini|granite33> <this file>
#SBATCH --account=ateniese
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:06:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.out
#SBATCH --error=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.err

set -euo pipefail
: "${CS795_RELEASE:?Set CS795_RELEASE to the immutable X4 release directory}"
: "${CS795_MODEL:?Set CS795_MODEL}"
cd "$CS795_RELEASE"
export PYTHONPATH="$CS795_RELEASE/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/ygoonati/cs795-safety-probes/x1-hf-home-empty
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec /scratch/ygoonati/cs795-safety-probes/.venv/bin/python scripts/conference_x4/x4_job.py \
  --mode main --model "$CS795_MODEL" \
  --release-root "$CS795_RELEASE" \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "/scratch/ygoonati/cs795-safety-probes/runs/conference-x4-${CS795_MODEL}-${SLURM_JOB_ID}"
