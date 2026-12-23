# Expanded augmentation benchmark

Run from a fresh Roihu GPU login, after pulling research/cbms2027:
`bash scripts/submit_augmentation_benchmark.sh`.
It submits CPU calibration, a CUDA preflight, 115 additional GPU tasks (maximum
four concurrent), and a CPU report after successful completion. The previous
50 runs (45 baseline/Triangle/STAR + 5 STAR-PC seed 123) are reused only if the
audit confirms their split, targets, metrics and settings.

- 103,438 recordings, 17 historical labels, five fixed folds; test fold f,
  validation fold (f+1)%5; remaining three for training.
- Seeds 123, 456, 789. Physical mV, unchanged network, training configuration
  and augmentation probability 0.5. No test tuning.
- Seven new operators: Gaussian noise (independent lead noise scaled by global
  ECG RMS), log-amplitude gain, reflection-padded time shift, monotone
  piecewise stretch, smooth sinusoidal warp, uniform polyphase resampling
  with center crop/reflect padding, and positive triangular gain with a
  symmetric log-height distribution. These are explicit conventional
  implementations, not exact versions of the historical repository transforms.
- Per fold, sample up to 100 training records per source, randomly crop using
  the training width and seed, calculate source-weighted median relative L2
  of accepted original STAR outputs, and select each comparator's strength
  from an a priori finite grid by nearest median relative L2. Report all
  grid points, selected strengths, deviations, and STAR acceptance. A match
  may be unattainable on the bounded grid; the report explicitly shows gaps.
  Relative L2 is not a physiological distance and does not simultaneously
  match amplitude, timing, frequency or label invariance. The original
  Triangle remains separate; its gain law is different from the calibrated
  log-height variant. This is a training-only numerical calibration, not proof
  of an exact or clinical severity match.
- Baseline/Triangle/STAR unchanged. STAR-PC adds the missing seeds 456 and 789.
- Reporter audits every prediction, saved metric, split and configuration;
  generates CSV summaries, paired descriptive contrasts, per-class and
  per-source results, two-part ROC figures, vector comparison charts and
  LaTeX table/results fragments. It refuses to release a partial report.
- The archive is `$BENCH_RUN/report.tar.gz` (aggregate output only). Copy
  report contents into `benchmark/` alongside the manuscript main.tex
  to include the generated results and table. Results from other studies
  or older unpublished artifacts are not treated as matched comparisons.

Monitor with:
```bash
RUN=$(cat "$HOME/ecg_augmentation_benchmark_run.txt")
cat "$RUN/jobs.txt"
squeue --me -A project_2017011
find "$RUN" -name test_metrics.json | wc -l
# Expected 115 newly trained runs; final report after all are audited.
```
