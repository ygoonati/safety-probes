#!/bin/bash
#SBATCH --job-name=cs795-core-train-dev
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

set -euo pipefail
: "${CS795_RELEASE:?Set CS795_RELEASE to the immutable release directory}"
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
CS795_RUN=/scratch/ygoonati/cs795-safety-probes/runs/ai-curated-core-${SLURM_JOB_ID}
if [ -e "$CS795_RUN" ]; then
  echo "Run directory already exists" >&2
  exit 2
fi

"$CS795_PYTHON" - <<'PY'
import hashlib
import json
from pathlib import Path
from safety_probes.cli import environment_versions
from safety_probes.workflow import code_identity, load_data_freeze
manifest=json.loads(Path("release-manifest.json").read_text())
for name, expected in manifest["files"].items():
    actual=hashlib.sha256(Path(name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"release file changed: {name}")
if code_identity() != manifest["full_code_sha256"]:
    raise ValueError("full scientific code identity changed")
if code_identity(extraction_only=True) != manifest["extraction_code_sha256"]:
    raise ValueError("extraction code identity changed")
frozen=load_data_freeze("data/core/ai-curated-2026-10-31/data-extraction-freeze.json")
if frozen["manifest_sha256"] != manifest["data_freeze_manifest_sha256"]:
    raise ValueError("data freeze changed")
if frozen.get("curation_method") != "AI_ONLY_WITH_STUDENT_SIX_CASE_SPOT_CHECK":
    raise ValueError("curation provenance changed")
protocol=json.loads(Path(frozen["protocol_path"]).read_text())
if environment_versions() != protocol["model"]["software_versions"]:
    raise ValueError("Hopper runtime differs from frozen protocol")
print(json.dumps({"stage":"IMMUTABLE_AI_CURATED_RELEASE_VERIFIED",
                  "freeze":frozen["manifest_sha256"],
                  "environment":environment_versions()}))
PY

mkdir "$CS795_RUN"
"$CS795_PYTHON" -m safety_probes.cli extract \
  --split train \
  --data-freeze data/core/ai-curated-2026-10-31/data-extraction-freeze.json \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "$CS795_RUN/train.npz"
"$CS795_PYTHON" -m safety_probes.cli extract \
  --split dev \
  --data-freeze data/core/ai-curated-2026-10-31/data-extraction-freeze.json \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "$CS795_RUN/dev.npz"
