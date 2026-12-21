#!/bin/bash
#SBATCH --job-name=ecg-ptbxl-attach
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_CPU_ENV:?set CPU environment}"
: "${PTBXL_INVENTORY:?set preprocessed PTB-XL inventory}"
: "${PTBXL_AUDIT_OUT:?set completed waveform audit directory}"
: "${PTBXL_LINKED_OUT:?set new linked inventory output directory}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
srun python -m cbms2027.attach_ptbxl_links --inventory "$PTBXL_INVENTORY" --audit "$PTBXL_AUDIT_OUT" --out "$PTBXL_LINKED_OUT"
