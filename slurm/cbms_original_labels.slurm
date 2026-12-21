#!/bin/bash
#SBATCH --job-name=ecg-original-labels
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_ROOT:?set ECG_ROOT}"
: "${ECG_CPU_ENV:?set ECG_CPU_ENV}"
: "${ORIGINAL_MANIFEST_OUT:?set ORIGINAL_MANIFEST_OUT}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
args=()
if [[ -n "${ORIGINAL_LABELS_FILE:-}" ]]; then
    args+=(--labels-file "$ORIGINAL_LABELS_FILE")
elif [[ "${LEGACY17:-0}" == 1 ]]; then
    args+=(--legacy17)
else
    echo "Set ORIGINAL_LABELS_FILE to original class list or explicitly opt in to LEGACY17=1"
    exit 1
fi
if [[ "${EXCLUDE_CONFIRMED_FLAT_CPSC_EXTRA:-0}" == 1 ]]; then
    args+=(--exclude-confirmed-flat-cpsc-extra)
fi
srun python -m cbms2027.reconstruct_original_labels \
  --root "$ECG_ROOT" --crosswalk "$ECG_ROOT/metadata/AHA_SNOMED_mapping.csv" \
  --out "$ORIGINAL_MANIFEST_OUT" "${args[@]}" --seed 123
