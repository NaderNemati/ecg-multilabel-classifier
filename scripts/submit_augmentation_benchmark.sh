#!/bin/bash
# Run on a fresh Roihu GPU login, from repository root.
set -euo pipefail
test "$(uname -m)" = aarch64 || { echo "Use Roihu GPU login"; exit 1; }
export ROOT=/scratch/project_2017011
export ECG_CPU_ENV="$ROOT/ecg_cbms2027_envs/cpu"
export ECG_GPU_ENV="$ROOT/ecg_cbms2027_envs/gpu"
export MANIFEST="$ROOT/ecg_cbms2027_data/metadata/original_legacy17_cleanfolds_v1/manifest.csv"
export LABELS_FILE="$(dirname "$MANIFEST")/labels.json"
export REFERENCE_RUN="$ROOT/ecg_cbms2027_results/original_legacy17_cleanfolds_cv_v1"
test -s "$MANIFEST"; test -s "$LABELS_FILE"
for model in E10_physical_baseline E11_physical_triangle E12_physical_star E8_physical; do
  for seed in 123 456 789; do
    if [[ "$model" == E8_physical && "$seed" != 123 ]]; then continue; fi
    for fold in 0 1 2 3 4; do
      test -s "$REFERENCE_RUN/$model/cv/fold_$fold/seed_$seed/test_metrics.json"
      test -s "$REFERENCE_RUN/$model/cv/fold_$fold/seed_$seed/test_predictions.npz"
    done
  done
done
mkdir -p logs
export BENCH_RUN="$(mktemp -d "$ROOT/ecg_cbms2027_results/augmentation_benchmark_v1.XXXXXX")"
export BENCH_PLAN="$BENCH_RUN/calibration"
printf '%s\n' "$BENCH_RUN" > "$HOME/ecg_augmentation_benchmark_run.txt"
git rev-parse HEAD > "$BENCH_RUN/git_commit.txt"
prep=$(sbatch --parsable --export=ALL slurm/cbms_augmentation_cpu.slurm prepare)
prep=${prep%%;*}
echo "PREP=$prep" | tee "$BENCH_RUN/jobs.txt"
check=$(sbatch --parsable --export=ALL --dependency=afterok:"$prep" slurm/cbms_augmentation_preflight.slurm)
check=${check%%;*}
echo "CHECK=$check" | tee -a "$BENCH_RUN/jobs.txt"
gpu=$(sbatch --parsable --array=0-114%4 --dependency=afterok:"$check" --export=ALL slurm/cbms_augmentation_benchmark.slurm)
gpu=${gpu%%;*}
echo "GPU=$gpu" | tee -a "$BENCH_RUN/jobs.txt"
report=$(sbatch --parsable --export=ALL --dependency=afterok:"$gpu" slurm/cbms_augmentation_cpu.slurm report)
report=${report%%;*}
echo "REPORT=$report" | tee -a "$BENCH_RUN/jobs.txt"
echo "BENCH_RUN=$BENCH_RUN"
