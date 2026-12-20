#!/bin/bash
#SBATCH --job-name=ecg-cv5
#SBATCH --account=project_2017011
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
test "$(uname -m)" = aarch64
: "${CONFIG_LIST:?comma-separated configuration stems required}"
: "${ECG_GPU_ENV:?set GPU environment}"
: "${MANIFEST:?set frozen manifest}"
: "${LABELS_FILE:?set label schema}"
: "${RUN_ROOT:?set results root}"
IFS=, read -ra configs <<< "$CONFIG_LIST"
task=${SLURM_ARRAY_TASK_ID:?submit as array}
index=$((task / 5))
fold=$((task % 5))
if (( index >= ${#configs[@]} )); then echo "Array index outside CONFIG_LIST" >&2; exit 1; fi
config="configs/cbms2027/${configs[index]}.yaml"
test -f "$config"
test -s "$MANIFEST"
test -s "$LABELS_FILE"
module purge
module load python-pytorch/2.13
source "$ECG_GPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
args=(--manifest "$MANIFEST" --config "$config" --protocol cv --fold "$fold" --seed "${SEED:-123}" --output-dir "$RUN_ROOT" --labels-file "$LABELS_FILE" --require-gpu)
if [[ "${EXPLORATORY:-0}" == 1 ]]; then args+=(--allow-exploratory); fi
if [[ "${SMOKE:-0}" == 1 ]]; then args+=(--smoke); fi
echo "Config=$config fold=$fold seed=${SEED:-123}"
srun python -m cbms2027.train "${args[@]}"
