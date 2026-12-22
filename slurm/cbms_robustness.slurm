#!/bin/bash
#SBATCH --job-name=ecg-robust
#SBATCH --account=project_2017011
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
test "$(uname -m)" = aarch64
: "${ROBUST_META:?}" "${ROBUST_RUN:?}" "${ECG_GPU_ENV:?}"
sources=(chapman_ningbo cpsc g12ec ptb sph)
models=(E10_physical_baseline E11_physical_triangle E12_physical_star)
i=${SLURM_ARRAY_TASK_ID:?}
if (( i < 15 )); then
    key=${sources[i/3]}; model=${models[i%3]}; fold=0
elif (( i < 20 )); then
    fold=$((i-15)); key=shuffle_$fold; model=E12_physical_star
elif (( i < 25 )); then
    fold=$((i-20)); key=clean_$fold; model=E12_physical_star
else
    exit 2
fi
module purge
module load python-pytorch/2.13
source "$ECG_GPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
manifest="$ROBUST_META/$key/manifest.csv"
labels="$ROBUST_META/$key/labels.json"
python - "$manifest" <<'PY'
import sys,json,hashlib
from pathlib import Path
p=Path(sys.argv[1]); r=json.loads((p.parent/'report.json').read_text())
if hashlib.sha256(p.read_bytes()).hexdigest()!=r['manifest_sha256']: raise ValueError('Frozen manifest mismatch')
PY
srun python -m cbms2027.train --manifest "$manifest" --labels-file "$labels" --config "configs/cbms2027/$model.yaml" --protocol cv --fold "$fold" --seed 123 --output-dir "$ROBUST_RUN/$key" --require-gpu --allow-exploratory
