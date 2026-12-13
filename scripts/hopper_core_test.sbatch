#!/bin/bash
#SBATCH --job-name=cs795-core-test-extract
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
CS795_RUN=/scratch/ygoonati/cs795-safety-probes/runs/ai-curated-test-${SLURM_JOB_ID}
if [ -e "$CS795_RUN" ]; then
  echo "Run directory already exists" >&2
  exit 2
fi

"$CS795_PYTHON" - <<'PY'
import hashlib
import json
from pathlib import Path
from safety_probes.cli import environment_versions
from safety_probes.workflow import code_identity, load_data_freeze, verify_record
manifest=json.loads(Path("release-manifest.json").read_text())
for name, expected in manifest["files"].items():
    if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
        raise ValueError(f"release file changed: {name}")
if code_identity()!=manifest["full_code_sha256"]:
    raise ValueError("full scientific code identity changed")
if code_identity(extraction_only=True)!=manifest["extraction_code_sha256"]:
    raise ValueError("extraction code identity changed")
frozen=load_data_freeze("data/core/ai-curated-2026-10-31/data-extraction-freeze.json")
analysis=verify_record(json.loads(Path("analysis-freeze.json").read_text()),stage="ANALYSIS_FROZEN")
if frozen["manifest_sha256"]!=manifest["data_freeze_manifest_sha256"]:
    raise ValueError("data freeze changed")
if analysis["manifest_sha256"]!=manifest["analysis_freeze_manifest_sha256"]:
    raise ValueError("analysis freeze changed")
if analysis["data_manifest_sha256"]!=frozen["manifest_sha256"]:
    raise ValueError("analysis/data freeze mismatch")
protocol=json.loads(Path(frozen["protocol_path"]).read_text())
if environment_versions()!=protocol["model"]["software_versions"]:
    raise ValueError("Hopper runtime differs from frozen protocol")
print(json.dumps({"stage":"FROZEN_TEST_EXTRACTION_RELEASE_VERIFIED",
                  "data_freeze":frozen["manifest_sha256"],
                  "analysis_freeze":analysis["manifest_sha256"]}))
PY

mkdir "$CS795_RUN"
"$CS795_PYTHON" -m safety_probes.cli extract \
  --split test \
  --data-freeze data/core/ai-curated-2026-10-31/data-extraction-freeze.json \
  --model-cache /scratch/ygoonati/cs795-safety-probes/models \
  --output "$CS795_RUN/test.npz"
