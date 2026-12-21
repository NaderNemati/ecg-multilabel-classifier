#!/bin/bash
#SBATCH --job-name=ecg-ptb-links
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_CPU_ENV:?set CPU environment}"
: "${CINC_RAW:?set Challenge release directory}"
: "${PTB_CHECKSUMS:?set original PTB checksum manifest}"
: "${PTB_AUDIT_OUT:?set new audit directory}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
srun python -m cbms2027.audit_ptb_links \
    --cinc "$CINC_RAW" --original-checksums "$PTB_CHECKSUMS" \
    --out "$PTB_AUDIT_OUT" --workers 4 --limit "${PTB_LIMIT:-24}"
