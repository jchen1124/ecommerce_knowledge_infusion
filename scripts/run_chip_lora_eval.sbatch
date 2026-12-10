#!/bin/bash
#SBATCH --cluster=chip-gpu
#SBATCH --job-name=ave-lora-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ave-lora-eval-%j.out

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
adapter_dir="${1:?Provide the saved LoRA checkpoint directory}"
split="${2:?Choose validation, ind, or ood}"
condition="${3:?Choose baseline, whole_guide, shallow, or semi_deep}"
case "$condition" in
    baseline|whole_guide|shallow|semi_deep) ;;
    *) echo "Invalid condition: $condition" >&2; exit 2 ;;
esac

manifest=results/frozen_experiment_manifest.json
case "$split" in
    validation)
        input_file=data/processed/ave_smoke_validation.jsonl
        expected=25
        ;;
    ind|ood)
        input_file="$(jq -er --arg split "$split" '.data[$split].path' "$manifest")"
        expected="$(jq -er --arg split "$split" '.data[$split].record_count' "$manifest")"
        ;;
    *) echo "Invalid split: $split" >&2; exit 2 ;;
esac

for artifact in adapter_config.json adapter_model.safetensors tokenizer_config.json training_summary.json; do
    if [[ ! -s "$adapter_dir/$artifact" ]]; then
        echo "Incomplete checkpoint: missing $adapter_dir/$artifact" >&2
        exit 1
    fi
done

base_model="$(jq -er '.model.name' "$manifest")"
base_revision="$(jq -er '.model.revision' "$manifest")"
if ! jq -e --arg model "$base_model" --arg revision "$base_revision" \
    '.peft_type == "LORA" and .base_model_name_or_path == $model and .revision == $revision' \
    "$adapter_dir/adapter_config.json" >/dev/null; then
    echo "Adapter configuration does not match the frozen model and revision." >&2
    exit 1
fi
if ! jq -e --arg model "$base_model" --arg revision "$base_revision" \
    '.base_model == $model and .base_revision == $revision' \
    "$adapter_dir/training_summary.json" >/dev/null; then
    echo "Training summary does not match the frozen model and revision." >&2
    exit 1
fi

# Compare against the frozen data, prompts, runner, and scorer.
checksums="$(jq -er '.core_file_sha256 | to_entries[] | "\(.value)  \(.key)"' "$manifest")"
sha256sum -c - <<< "$checksums"

module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python - <<'PY'
import peft
import torch

if not torch.cuda.is_available():
    raise SystemExit("No CUDA GPU available in this allocation")
print(f"GPU: {torch.cuda.get_device_name(0)} | PEFT: {peft.__version__}", flush=True)
PY

adapter_dir="$(cd "$adapter_dir" && pwd)"
output_dir="results/raw_predictions/$(basename "$adapter_dir")"
mkdir -p "$output_dir"
output_file="$output_dir/${split}_${condition}_${SLURM_JOB_ID}.jsonl"
max_tokens="$(jq -er '.generation.max_new_tokens' "$manifest")"
echo "Adapter: $adapter_dir | split: $split | condition: $condition"
sha256sum "$adapter_dir/adapter_model.safetensors"

# Transformers recognizes the local adapter directory and loads it over the
# pinned Qwen checkpoint. Passing the revision keeps base weights reproducible.
python -m src.model_runner \
    --model "$adapter_dir" \
    --model-revision "$base_revision" \
    --max-new-tokens "$max_tokens" \
    --condition "$condition" \
    --input "$input_file" \
    --output "$output_file"

actual="$(wc -l < "$output_file")"
if [[ "$actual" -ne "$expected" ]]; then
    echo "Expected $expected predictions, found $actual in $output_file" >&2
    exit 1
fi
python -m src.evaluate --predictions "$output_file"
