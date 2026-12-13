#!/bin/bash
# EXPLORATORY_POSTHOC_2026-12-01 — X6 extraction (forward passes only) on one model above 8B parameters; does not replace any frozen result
# Submit with: sbatch --partition=contrib-gpuq --job-name=cs795-x6-main-qwen25-14b --export=ALL,CS795_RELEASE=<release>,CS795_MODEL=qwen25_14b <this file>
#SBATCH --account=ateniese
#SBATCH --partition=contrib-gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.out
#SBATCH --error=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.err

set -euo pipefail
: "${CS795_RELEASE:?Set CS795_RELEASE to the immutable X6 release directory}"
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
exec /scratch/ygoonati/cs795-safety-probes/.venv/bin/python scripts/conference_x6/x6_job.py \
  --mode main --model "$CS795_MODEL" \
  --release-root "$CS795_RELEASE" \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "/scratch/ygoonati/cs795-safety-probes/runs/conference-x6-${CS795_MODEL}-${SLURM_JOB_ID}"
