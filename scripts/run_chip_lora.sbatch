#!/bin/bash
#SBATCH --cluster=chip-gpu
#SBATCH --job-name=ave-lora
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/ave-lora-%j.out

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit from the project root}"
module load Python/3.11.5-GCCcore-13.2.0
source .venv/bin/activate
export HF_HOME="$PWD/.cache/huggingface"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

mode="${1:-pilot}"
case "$mode" in
    pilot) training_args=(--pilot) ;;
    full) training_args=() ;;
    *) echo "Use pilot or full." >&2; exit 2 ;;
esac

# The project constraints preserve the existing inference package versions.
python -m pip install --quiet -c requirements.txt 'peft==0.22.0'
python -u -m scripts.train_lora "${training_args[@]}" \
    --output-dir "checkpoints/lora-${mode}-${SLURM_JOB_ID}"
