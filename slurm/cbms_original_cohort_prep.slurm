#!/bin/bash
#SBATCH --job-name=ecg-original-prep
#SBATCH --account=project_2017011
#SBATCH --partition=small
#SBATCH --cpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
test "$(uname -m)" = x86_64
: "${ECG_ROOT:?set ECG_ROOT}"
: "${ECG_CPU_ENV:?set CPU environment}"
: "${CINC_RAW:?set Challenge raw directory}"
: "${PREP_DATASETS:?set space-separated dataset names}"
read -ra datasets <<< "$PREP_DATASETS"
task=${SLURM_ARRAY_TASK_ID:-0}
(( task < ${#datasets[@]} ))
dataset="${datasets[task]}"
module purge
module load python-pytorch/2.13
source "$ECG_CPU_ENV/bin/activate"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out="$ECG_ROOT/preprocessed/full_$dataset"
# Check the downloader checkpoint; a partial release must not become a full cohort.
python - "$CINC_RAW" "$dataset" <<'PY'
import json, sys
from pathlib import Path
from cbms2027.prepare_signals import COUNTS
raw, dataset = Path(sys.argv[1]), sys.argv[2]
r = json.loads((raw/".download_status"/f"{dataset}.json").read_text())
expected = 2*COUNTS[dataset]
if (r.get("dataset") != dataset or r.get("complete") is not True
    or r.get("expected_files") != expected or r.get("verified_files") != expected
    or r.get("failed_files")):
    raise SystemExit(f"Download not fully verified: {dataset}")
print(f"{dataset}: {expected} verified files")
PY
if [[ -e "$out" ]]; then
    python - "$out" "$dataset" <<'PY'
import sys,json
from pathlib import Path
from cbms2027.prepare_signals import COUNTS
p,d=Path(sys.argv[1]),sys.argv[2]
r=json.loads((p/"report.json").read_text())
if not (r.get("complete") is True and r.get("dataset")==d
        and r.get("written")==COUNTS[d] and r.get("pilot") is False):
    raise SystemExit(f"Existing output is incomplete; inspect, do not overwrite: {p}")
print(f"Already complete: {p}")
PY
else
    srun python -m cbms2027.prepare_signals --raw "$CINC_RAW" --dataset "$dataset" --out "$out"
fi
