#!/bin/bash
#SBATCH --job-name=ecg-ptbxl-links
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_CPU_ENV:?set CPU environment}"
: "${CINC_RAW:?set Challenge release directory}"
: "${PTBXL_META:?set original metadata directory}"
: "${PTBXL_AUDIT_OUT:?set audit output directory}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
args=(--cinc "$CINC_RAW" --metadata "$PTBXL_META" --out "$PTBXL_AUDIT_OUT" --limit 0 --workers "${LINK_WORKERS:-4}")
if [[ "${LINK_RESUME:-0}" == 1 ]]; then args+=(--resume); fi
srun python -m cbms2027.audit_ptbxl_links "${args[@]}"
