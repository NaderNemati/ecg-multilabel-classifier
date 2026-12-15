# CBMS 2027 experimental protocol

## Status
Research prototype only. Main remains unchanged. No clinical or model performance claims yet.

## Baseline recovery
The existing EqualSegmentResampler in src/dataloader/transforms.py is a closer candidate for manuscript STAR than the class named STAR. Recover original configs, logs and checkpoints before claiming reproduction. Its hard-coded coefficient parameters, peak handling, length handling and sampling rate need auditing. Preserve legacy code unmodified.

## Primary hypothesis
A synchronized time warp protecting QRS neighborhoods and bounding RR and successive RR-ratio changes improves held-out-source macro average precision relative to original STAR without increasing clinically relevant distortions.

## Required gates
1. Inventory source, patient ID, record ID, physical units, sampling frequency, label availability and duplicate recordings. Do not equate missing annotations to negatives.
2. Freeze patient-grouped train/validation/test manifests, and separate held-out sources. Where patient IDs are unavailable report the limitation; do not claim verified patient independence.
3. Calibrate to mV using header information, explicitly resample with anti-aliasing, compare legacy and fixed training-only scaling. Apply augmentation before normalization and never to validation/test.
4. Validate R peaks across leads and reject low-quality records for augmentation (retain original sample). The current STAR-PC API requires validated peaks supplied by caller.
5. Check synthetic invariants, then real ECG feature changes: QRS width and voltage, PR/QTc, T polarity, RR variability, ST morphology. A protected R-centered window is not a verified QRS delineation. Measure rejection rates by source and diagnosis. Bound attempts and preserve original on rejection.
6. Run matched SE-ResNet-18 comparisons: no augmentation, original STAR reimplementation, time-only, amplitude-only, combined STAR-PC. Same partitions, preprocessing, seeds, training budget, augmentation exposure and validation checkpoint selection. Tune strengths only on development data.
7. Primary endpoint: held-out-source macro AP on a predeclared common label set; report per-source and per-label AP/AUROC, prevalence, paired patient bootstrap intervals, and seed variability. Report unsupported labels as unavailable.
8. Compare weighted BCE only after isolating augmentation. Foundation model comparison optional; audit pretraining overlap.

## Prototype
src/dataloader/star_pc.py implements a shared piecewise-linear monotonic warp with fixed endpoints, exact output length, protected R-centered windows, bounded RR changes, and independent smooth positive amplitude gain. These are engineering constraints, not proof of diagnosis preservation. Interpolation can distort unprotected waveform regions; anti-aliasing and real-data morphology validation remain open. No training integration yet.

Run synthetic tests from repository root:
```bash
python -m unittest discover -s tests -p 'test_star_pc.py' -v
```

Pilot defaults (8% temporal, 3% amplitude, 100 ms R-centered guard, 10% RR and RR-ratio bounds) are provisional engineering values, not clinical thresholds.
