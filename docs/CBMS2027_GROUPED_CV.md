# Five-fold grouped multilabel comparison

The original manuscript used source-aware five-fold evaluation. This new
protocol keeps the five-fold structure but assigns entire patients within
each declared source, approximately balancing source-specific positive,
negative and supported co-occurrence counts. It preserves unknown labels as
-1. One fold is test, the next is validation, and three folds train; each ECG
is tested once. The seed used for the manifest is fixed across all model runs.
This is **not** a byte-for-byte reconstruction of the original splits.

Freeze an already harmonized, verified-patient manifest using
`python -m cbms2027.stratify_grouped --manifest INPUT --out NEW_DIR`.
Inspect all source/fold and class support in NEW_DIR/report.json. The script
rejects record-as-patient proxies and exact signal hashes spanning folds
when hashes are present. Cross-source patient identities and annotation
coverage still require external validation. SPH normal-only labels are
exploratory and cannot become publication-ready by re-splitting them.

## Controls and extension

The fixed 2x4 factorial is E0/E10 (baseline), E1/E11 (triangle), E2/E12
(reconstructed STAR), E5/E8 (STAR-PC), with min-max vs physical units.
E13 adds train-only class-aware exposure to E12. E14 is E8 with explicit
head/tail preservation (STAR-PC-v2). E15 adds the same class-aware policy
to E14. The policies keep the expected mean attempt probability at 0.5,
cap per-record probability at 0.9 and use bounded square-root rarity
multipliers from training positives. Unknown targets do not create
positives or negatives. Realized acceptance can differ, so compare
augmentation counts as well. STAR-PC-v2 has shared warping/gain and protected
R-peak neighborhoods; these are mathematical proxies, not validated
preservation of clinical intervals or diagnoses.

Use slurm/cbms_cv_grid.slurm with CONFIG_LIST set to comma-separated
configuration stems; array index = 5 * configuration index + fold. Cap
array concurrency with e.g. --array=0-54%4 for 11 configs. Use a new result
root for the frozen split. EXPLORATORY=1 is required for SPH candidate
labels. Do not select or tune by held-out test metrics. The prior SPH
pilot already informed these hypotheses, so these results remain
developmental even after five folds.

Use cbms2027.cv_report to verify five matching test partitions against
the manifest and report fold mean/SD and pooled out-of-fold ranking metrics.
Do not treat fold SD as a confidence interval or pooled thresholds as a
replacement for fold-specific validation thresholds. A separate independent
cohort and label-coverage validation are required for confirmatory claims.
