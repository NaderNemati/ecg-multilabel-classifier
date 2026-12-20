#!/bin/bash
#SBATCH --job-name=ecg-audit
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
module purge
module load python-pytorch/2.13
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -n "${ECG_CPU_ENV:-}" ]]; then source "$ECG_CPU_ENV/bin/activate"; fi
: "${MANIFEST:?set MANIFEST}"
: "${RUN_ROOT:?set RUN_ROOT}"
srun python -m cbms2027.audit --manifest "$MANIFEST" --output "$RUN_ROOT/morphology_proxy_audit.json"
