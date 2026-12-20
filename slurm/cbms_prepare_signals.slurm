#!/bin/bash
#SBATCH --job-name=ecg-prep
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge
module load python-pytorch/2.13
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -n "${ECG_CPU_ENV:-}" ]]; then source "$ECG_CPU_ENV/bin/activate"; fi
: "${ECG_ROOT:?set ECG_ROOT}"
: "${DATASET:?set DATASET}"
: "${PREP_OUT:?set PREP_OUT}"
raw="${CINC_RAW:-$ECG_ROOT/raw/cinc2021}"
if [[ "$DATASET" == sph ]]; then raw="$ECG_ROOT/raw/sph"; fi
args=(--raw "$raw" --out "$PREP_OUT" --dataset "$DATASET")
if [[ -n "${LIMIT:-}" ]]; then args+=(--limit "$LIMIT"); fi
srun python -m cbms2027.prepare_signals "${args[@]}"
