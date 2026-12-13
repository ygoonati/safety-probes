#!/bin/bash
# EXPLORATORY_POSTHOC_2026-11-29 — X1 two more model families (forward passes only); predictions PN1-PN4 written before any output; does not replace any frozen result
# Submit with: sbatch --job-name=cs795-x1-pilot-<model> [--time=<= limit below] --export=ALL,CS795_RELEASE=<release>,CS795_MODEL=<phi4mini|granite33> <this file>
#SBATCH --account=ateniese
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.out
#SBATCH --error=/scratch/ygoonati/cs795-safety-probes/logs/%x-%j.err

set -euo pipefail
: "${CS795_RELEASE:?Set CS795_RELEASE to the immutable pilot release directory}"
: "${CS795_MODEL:?Set CS795_MODEL to phi4mini or granite33}"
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
exec /scratch/ygoonati/cs795-safety-probes/.venv/bin/python scripts/conference_x1/run_job.py \
  --mode pilot --model "$CS795_MODEL" \
  --release-root "$CS795_RELEASE" \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "/scratch/ygoonati/cs795-safety-probes/runs/conference-x1-${CS795_MODEL}-pilot-${SLURM_JOB_ID}.json"
