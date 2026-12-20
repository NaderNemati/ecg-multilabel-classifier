# Roihu ECG experiments (research/cbms2027)

This is the new research runner; original scripts are retained for historical
comparison. No new ECG downloads or preprocessing are required if the original
preprocessed arrays and corresponding label CSVs exist. The new runner is a pilot
until full GPU smoke tests, data/label audits and physiological validation pass.

## 1. Locate and inspect data on Roihu-CPU

```bash
ssh roihu-cpu
cd /scratch/project_2017011
find . -maxdepth 5 -type d \( -iname '*preprocess*' -o -iname '*ecg*' -o -iname '*split_csv*' \)
find . -maxdepth 6 -type f -name '*.csv' | head -60
```

Clone into a new directory so prior files are untouched:

```bash
git clone -b research/cbms2027 https://github.com/NaderNemati/ecg-multilabel-classifier.git ecg-cbms2027
cd ecg-cbms2027
mkdir -p logs
```

## 2. Environment, separate CPU and GPU if packages are missing

CSC provides Python/PyTorch on both architectures. Load the module and check
imports separately on each login architecture.

```bash
module purge
module load python-pytorch/2.13
python -c 'import torch,numpy,scipy,pandas,sklearn,yaml,h5py,neurokit2; print(torch.__version__)'
```

If imports fail, create an architecture-specific environment according to CSC
module instructions (do not reinstall torch or share the CPU environment with
the ARM GPU nodes). Packages needed are in requirements-roihu.txt.

## 3. Manifest

Supply confirmed paths. The old CSVs should contain path, age, gender, fs and
numeric SNOMED columns. The builder deduplicates repeating legacy split files,
relocates paths by unique filename (also supports the _preprocessed suffix),
and checks sampling rates against existing headers. Use verified fs override
only if needed. No signal files are rewritten. CSVs with different label
schemas or conflicting labels are rejected.

```bash
export DATA_ROOT=/scratch/project_2017011/PREPROCESSED_DIRECTORY
export CSV_ROOT=/scratch/project_2017011/CONFIRMED_SPLIT_CSV_DIRECTORY
export RUN_ROOT=/scratch/project_2017011/ecg_cbms2027_runs
export MANIFEST="$RUN_ROOT/manifest.csv"
mkdir -p "$RUN_ROOT"
python -m cbms2027.manifest --csv "$CSV_ROOT"/*.csv \
    --data-root "$DATA_ROOT" --output "$MANIFEST" \
    --units arbitrary --allow-record-groups --assume-complete
```

The example is intentionally **exploratory**: missing patient IDs fall back to
record IDs, and legacy zero labels are assumed observed. This is not a
patient-independent or publication-grade result. For final experiments, supply
CSV patient_id and source columns and --coverage-json mapping each source to
verified annotated SNOMED classes. Use --units mv only if physical calibration
is verified. Cross-source duplicate recordings and label provenance must still
be audited independently. Approximate group-stratified holdout assignments are
frozen in the manifest; no test data is used for model selection.

Check the manifest.audit.json first. LOSO fold indices correspond to alphabetic
order of source identifiers in the manifest.

## 4. GPU smoke test

Run on the GPU login node, with the same repository and manifest paths:

```bash
ssh roihu-gpu
cd /scratch/project_2017011/ecg-cbms2027
mkdir -p logs
export MANIFEST=/scratch/project_2017011/ecg_cbms2027_runs/manifest.csv
export RUN_ROOT=/scratch/project_2017011/ecg_cbms2027_smoke
export CONFIG=configs/cbms2027/E0_baseline.yaml
sbatch --array=0 --export=ALL,SMOKE=1 slurm/cbms_train.slurm
```

Repeat with E5_star_pc.yaml using the same fold. Smoke runs use up to 64 samples
per partition and one epoch, so no performance interpretation is appropriate.
Check each run's history.json augmentation counts and test_metrics.json.

## 5. Production/pilot sweep only after gates pass

```bash
export RUN_ROOT=/scratch/project_2017011/ecg_cbms2027_runs/results
export PROTOCOL=loso
export SEED=123
export CONFIG=configs/cbms2027/E5_star_pc.yaml
# Example only for a manifest with exactly five sources:
sbatch --array=0-4%2 --export=ALL slurm/cbms_train.slurm
```

An explicit EXPLORATORY=1 is required for full-size runs without verified patient
groups or annotation coverage. Start with E0, E2 and E5 before expanding to E1,
E3, E4, E6 and E7. E8 requires calibrated mV data; E9 tests combined pooling.
Run CV separately with PROTOCOL=cv, same five frozen folds. Train a single GPU
per run, different seeds as separate jobs. Use unique output roots for smoke
and full runs. RESUME=1 allows continuation from last.pt, but worker RNG is not
bitwise replayed. The best validation macro AP checkpoint is always loaded for
test. Thresholds are validation-fitted; test metrics and logits are saved.

Audit on Roihu-CPU with sbatch slurm/cbms_audit.slurm (set MANIFEST, RUN_ROOT)
before the full sweep. It checks shapes and protected-region/RR proxies; it is
not clinical QRS/PR/QTc/ST validation. Rejection counts and source eligibility
must be reviewed.

```bash
python -m cbms2027.aggregate --root "$RUN_ROOT" --output "$RUN_ROOT/summary.csv"
```

For paper, predeclare common evaluable labels (JSON array, export LABELS_FILE to Slurm); compare identical fold sets and
report per-source/class support, paired patient-bootstrap CIs, seed variability
and missing label assumptions. Aggregate is descriptive, not a significance
test. Challenge score, clinical delineation, cross-source duplicate checking and
complete pooled multi-fold uncertainty analysis are not yet integrated. Matched, non-exploratory individual fold comparisons can use python -m cbms2027.paired --baseline BASE_RUN --candidate NEW_RUN --output paired.json. ECE and Brier scores are reported; ECE uses 10 equal-width probability bins.
