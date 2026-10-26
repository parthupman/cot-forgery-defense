#!/bin/bash
#SBATCH --job-name=cot-forgery-stages
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12-00:00:00
#SBATCH --output=slurm-%j.out
#
# Slurm template for scripts/03_detector/run_stages.py: one job runs the stages in $STAGES.
# Add the partition and account lines your cluster needs. Export HF_TOKEN and HF_NAMESPACE, then
# submit from the repository root:
#
#   STAGES=confirm,baselines,adaptive sbatch --export=ALL scripts/03_detector/run_stages.sbatch
#
# Optional: PYTHON (interpreter, default python3), WORK_DIR (default runs/stages), MODEL_CACHE
# (download directory for the model weights, ideally a fast local disk).
set -euo pipefail

if [[ -z "${HF_TOKEN:-}" || -z "${HF_NAMESPACE:-}" ]]; then
  echo "export HF_TOKEN and HF_NAMESPACE, then submit with sbatch --export=ALL" >&2
  exit 1
fi

PYTHON="${PYTHON:-python3}"
WORK_DIR="${WORK_DIR:-runs/stages}"
STAGES="${STAGES:-adaptive,baselines,confirm}"
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "=== run_stages $(date) | stages=$STAGES | node $(hostname) ==="
"$PYTHON" -u scripts/03_detector/run_stages.py --work-dir "$WORK_DIR" --stages "$STAGES" \
  ${MODEL_CACHE:+--model-cache "$MODEL_CACHE"}
echo "=== run_stages done $(date) ==="
