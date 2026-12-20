#!/bin/bash
#SBATCH --job-name=ecg-cbms
#SBATCH --account=project_2017011
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
module purge
module load python-pytorch/2.13
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
if [[ -n "${ECG_GPU_ENV:-}" ]]; then source "$ECG_GPU_ENV/bin/activate"; fi
: "${MANIFEST:?set MANIFEST}"
: "${CONFIG:?set CONFIG}"
: "${RUN_ROOT:?set RUN_ROOT}"
SEED=${SEED:-123}
PROTOCOL=${PROTOCOL:-loso}
FOLD=${SLURM_ARRAY_TASK_ID:-0}
args=(--manifest "$MANIFEST" --config "$CONFIG" --protocol "$PROTOCOL" --fold "$FOLD" --seed "$SEED" --output-dir "$RUN_ROOT" --require-gpu)
if [[ "${SMOKE:-0}" == 1 ]]; then args+=(--smoke); fi
if [[ "${RESUME:-0}" == 1 ]]; then args+=(--resume); fi
if [[ "${EXPLORATORY:-0}" == 1 ]]; then args+=(--allow-exploratory); fi
if [[ -n "${LABELS_FILE:-}" ]]; then args+=(--labels-file "$LABELS_FILE"); fi
srun python -m cbms2027.train "${args[@]}"
