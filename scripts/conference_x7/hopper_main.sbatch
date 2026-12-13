#!/bin/bash
# EXPLORATORY_POSTHOC_2026-12-01 — X7 extraction (forward passes only) of AI-written, AI-checked harmless prompts on up to six models; does not replace any frozen result
# Submit with (time limit, and --mem=128G for qwen25_14b, on the command line; see the design lock):
#   sbatch --partition=contrib-gpuq --time=00:MM:00 [--mem=128G] --job-name=cs795-x7-main-<model> --export=ALL,CS795_RELEASE=<release>,CS795_MODEL=<qwen3|llama31|phi4mini|granite33|qwen25|qwen25_14b> <this file>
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
: "${CS795_RELEASE:?Set CS795_RELEASE to the immutable X7 release directory}"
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
exec /scratch/ygoonati/cs795-safety-probes/.venv/bin/python scripts/conference_x7/x7_job.py \
  --mode main --model "$CS795_MODEL" \
  --release-root "$CS795_RELEASE" \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "/scratch/ygoonati/cs795-safety-probes/runs/conference-x7-${CS795_MODEL}-${SLURM_JOB_ID}"
