#!/bin/bash
#SBATCH --cluster=chip-gpu
#SBATCH --job-name=ave-final
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/ave-final-%j.out

# Submit from the project root with:
#   sbatch scripts/run_chip_final.sbatch ind baseline
# Run one split/condition per job so a failed run cannot hide other results.
set -euo pipefail

split="${1:?Choose ind or ood}"
condition="${2:?Choose baseline, whole_guide, shallow, or semi_deep}"

case "$split" in
    ind|ood) ;;
    *) echo "Invalid split: $split" >&2; exit 2 ;;
esac
case "$condition" in
    baseline|whole_guide|shallow|semi_deep) ;;
    *) echo "Invalid condition: $condition" >&2; exit 2 ;;
esac

# Slurm copies this script to a spool directory; use the directory from which
# sbatch was submitted, which must be the project root.
project_root="${SLURM_SUBMIT_DIR:?Submit this job from the project root}"
cd "$project_root"

module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate
export HF_HOME="$project_root/.cache/huggingface"
export PIP_CACHE_DIR="$project_root/.cache/pip"
mkdir -p "$HF_HOME" "$PIP_CACHE_DIR" results/raw_predictions

input_file="data/processed/ave_final_${split}.jsonl"
output_file="results/raw_predictions/final_${split}_${condition}.jsonl"

# Verify that this copy of the project matches the frozen experiment before
# spending GPU time. The check reads files and hashes, never test answers.
python - "$split" "$condition" "$input_file" "$output_file" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

split, condition, input_file, output_file = sys.argv[1:]
manifest = json.loads(Path("results/frozen_experiment_manifest.json").read_text())
if manifest["status"] != "frozen" or condition not in manifest["conditions"]:
    raise SystemExit("Experiment manifest or condition is invalid")
if manifest["model"].get("cuda_dtype") != "float16":
    raise SystemExit("Expected the frozen FP16 GPU configuration")
if manifest["data"][split]["path"] != input_file:
    raise SystemExit("Input does not match the frozen evaluation set")
for filename, expected_hash in manifest["core_file_sha256"].items():
    actual_hash = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
    if actual_hash != expected_hash:
        raise SystemExit(f"Frozen file changed or was not synced: {filename}")
if Path(output_file).exists() or Path(output_file + ".tmp").exists():
    raise SystemExit(f"Output already exists; preserving it: {output_file}")
PY

python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU is available in this Slurm allocation")
print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
PY

python -m src.model_runner \
    --condition "$condition" \
    --input "$input_file" \
    --output "$output_file"

# Catch an incomplete output before calculating final metrics.
python - "$split" "$output_file" <<'PY'
import json
import sys
from pathlib import Path

split, filename = sys.argv[1:]
manifest = json.loads(Path("results/frozen_experiment_manifest.json").read_text())
expected = manifest["data"][split]["record_count"]
with Path(filename).open(encoding="utf-8") as file:
    actual = sum(bool(line.strip()) for line in file)
if actual != expected:
    raise SystemExit(f"Expected {expected} predictions, found {actual}")
print(f"Complete output: {actual}/{expected} predictions", flush=True)
PY

python -m src.evaluate --predictions "$output_file"
