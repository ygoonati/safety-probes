#!/bin/bash
# EXPLORATORY_POSTHOC_2026-11-24 — H1–H3 syllabus experiments (hooked forward passes, no generation); predictions written before any output; does not replace any frozen result
# NOT TO BE SUBMITTED until the coordinating chat relays the student's approval to run H1–H3.
# Submit with: sbatch --job-name=cs795-h123-pilot-<model> --export=ALL,CS795_RELEASE=<release>,CS795_MODEL=<qwen3|qwen25|llama31> <this file>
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
: "${CS795_MODEL:?Set CS795_MODEL to qwen3, qwen25 or llama31}"
cd "$CS795_RELEASE"
export PYTHONPATH="$CS795_RELEASE/src"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export HF_HOME=/scratch/ygoonati/cs795-safety-probes/hf-home
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
exec /scratch/ygoonati/cs795-safety-probes/.venv/bin/python scripts/syllabus_h123/run_job.py \
  --mode pilot --model "$CS795_MODEL" \
  --release-root "$CS795_RELEASE" \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "/scratch/ygoonati/cs795-safety-probes/runs/syllabus-h123-${CS795_MODEL}-pilot-${SLURM_JOB_ID}.json"
