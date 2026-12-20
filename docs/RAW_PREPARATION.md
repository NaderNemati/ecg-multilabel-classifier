# Native ECG signal preparation (CBMS 2027)

Use the source release PhysioNet Challenge 2021 v1.0.3 and SPH Figshare v1.
The script creates full-length, 12-lead, 250 Hz float32 NPY arrays and per-source
inventories. It applies the WFDB gains, baselines, units, and lead ordering to
Challenge MATLAB arrays. For SPH it streams HDF5 members directly from records.tar
(no extraction), using the 12-lead order from the 2022 Scientific Data publication
and mV convention from the torch-ecg SPH reader. No additional filtering,
per-record normalization, fixed-window cropping or diagnosis mapping is applied.
The final training loader handles crop/padding and normalization. Native and
resampled exact-signal hashes are recorded; near-duplicate detection is still
needed. No assertion of patient independence is made from Challenge record IDs.

## CPU pilot on Roihu

Load python-pytorch/2.13 and use a separate CPU virtual environment if necessary.
Install wfdb and neurokit2 without replacing CSC's PyTorch stack. From the repo:

```bash
export ECG_ROOT=/scratch/project_2017011/ecg_cbms2027_data
export DATASET=sph
export PREP_OUT="$ECG_ROOT/preprocessed/pilot_sph"
export LIMIT=32
mkdir -p logs
sbatch --export=ALL slurm/cbms_prepare_signals.slurm
```

Only start after the corresponding download is complete. Inspect report.json,
errors.csv and inventory.csv. For Challenge, DATASET is one of cpsc_2018,
cpsc_2018_extra, chapman_shaoxing, ningbo, georgia, ptb or ptb-xl. Ensure verified
counts and release checksums before full preprocessing. For full preprocessing,
unset LIMIT and use a new dataset-specific PREP_OUT. Each job is single-threaded;
parallelize independent datasets rather than concurrent jobs on the same output.

The inventory is NOT a training manifest. It preserves AHA and SNOMED annotations
verbatim, without sinus-rhythm imputation or assumed equivalent codes. Patient IDs
for Challenge sources, AHA/SNOMED crosswalk (the original mapping CSV is currently
absent from its expected repository path), label coverage and duplicate audits
must be completed before building the final training manifest. Tests are synthetic;
real-file and morphology checks on Roihu remain required.

## Retrieved historical crosswalk

The related UTU Health Research repository contains the historical mapping at
https://github.com/UTU-Health-Research/ecg-transfer-learning/blob/main/data/AHA_SNOMED_mapping.csv
(Git blob 1c826b61b032df8703ddc7d646bd03f87a60fcf0 when inspected). The official
Challenge 2021 scored and unscored SNOMED dictionaries are in
https://github.com/physionetchallenges/evaluation-2021 . Download and retain their
versions or checksums with the study metadata. Review the historical mapping
against the SPH code dictionary including modifier-specific rows. It is not a
coverage declaration and does not include sinus rhythm; do not infer sinus
rhythm from normal ECG or train a label imputer on held-out data.
