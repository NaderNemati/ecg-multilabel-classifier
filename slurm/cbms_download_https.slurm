#!/bin/bash
#SBATCH --job-name=ecg-download
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_CPU_ENV:?set CPU environment}"
: "${CINC_RAW:?set Challenge release directory}"
: "${DOWNLOAD_DATASETS:?set space-separated dataset names}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
read -ra datasets <<< "$DOWNLOAD_DATASETS"
srun python -m cbms2027.download_cinc_https --out "$CINC_RAW" \
    --reuse-metadata --workers "${DOWNLOAD_WORKERS:-4}" \
    --passes "${DOWNLOAD_PASSES:-2}" --datasets "${datasets[@]}"
