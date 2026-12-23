#!/bin/bash
#SBATCH --job-name=ecg-augbench-cpu
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${BENCH_PLAN:?}" "${BENCH_RUN:?}" "${REFERENCE_RUN:?}" "${MANIFEST:?}" "${LABELS_FILE:?}" "${ECG_CPU_ENV:?}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
case "${1:?prepare or report}" in
 prepare)
  srun python -m cbms2027.augmentation_benchmark prepare --manifest "$MANIFEST" --labels-file "$LABELS_FILE" --reference "$REFERENCE_RUN" --out "$BENCH_PLAN"
  ;;
 report)
  srun python -m cbms2027.augmentation_benchmark report --manifest "$MANIFEST" --labels-file "$LABELS_FILE" --reference "$REFERENCE_RUN" --plan "$BENCH_PLAN" --root "$BENCH_RUN" --out "$BENCH_RUN/report"
  tar -czf "$BENCH_RUN/report.tar.gz" -C "$BENCH_RUN" report
  echo "Final manuscript evidence: $BENCH_RUN/report.tar.gz"
  ;;
 *) exit 2 ;;
esac
