#!/bin/bash
#SBATCH --job-name=ecg-augbench
#SBATCH --account=project_2017011
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
test "$(uname -m)" = aarch64
: "${BENCH_PLAN:?}" "${BENCH_RUN:?}" "${MANIFEST:?}" "${LABELS_FILE:?}" "${ECG_GPU_ENV:?}"
task=${SLURM_ARRAY_TASK_ID:?}
methods=(B01_noise B02_scale B03_shift B04_stretch B05_sine B06_uniform B07_triangle_matched)
seeds=(123 456 789)
if (( task < 105 )); then
    name=${methods[task/15]}
    seed=${seeds[task%15/5]}
    fold=$((task%5))
    config="$BENCH_PLAN/fold_$fold/$name.yaml"
elif (( task < 115 )); then
    name=E8_physical
    seed=${seeds[1+(task-105)/5]}
    fold=$(((task-105)%5))
    config="configs/cbms2027/$name.yaml"
else
    exit 2
fi
test -s "$config"
test -s "$BENCH_PLAN/plan.json"
module purge
module load python-pytorch/2.13
source "$ECG_GPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
echo "Method=$name Seed=$seed Fold=$fold"
srun python -m cbms2027.train --manifest "$MANIFEST" --labels-file "$LABELS_FILE" \
    --config "$config" --protocol cv --fold "$fold" --seed "$seed" \
    --output-dir "$BENCH_RUN" --require-gpu --allow-exploratory
