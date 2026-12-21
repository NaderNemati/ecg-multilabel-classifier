#!/bin/bash
#SBATCH --job-name=ecg-cv-paired
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_CPU_ENV:?set CPU environment}"
: "${MANIFEST:?set manifest}"
: "${LABELS_FILE:?set labels}"
: "${RUN_ROOT:?set results directory}"
: "${PAIRED_OUT:?set new report path}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
args=(--manifest "$MANIFEST" --labels-file "$LABELS_FILE" --root "$RUN_ROOT" --out "$PAIRED_OUT" --iterations "${ITERATIONS:-1000}" --seed "${SEED:-123}")
if [[ "${EXPLORATORY:-0}" == 1 ]]; then args+=(--allow-exploratory); fi
srun python -m cbms2027.cv_paired "${args[@]}"
