# STAR-D (working name): fixed-landmark sinusoidal deformation
Status: experimental engineering prototype, not a clinically validated augmentation.

## Related work and novelty (targeted search, 22 Dec 2026)
- Raghu et al., Data Augmentation for Electrocardiograms (2022), TaskAug, already uses random shared diffeomorphic temporal warping via velocity-field integration. https://proceedings.mlr.press/v174/raghu22a.html
- Lustgarten et al., Data Augmentation for 12-Lead ECG Beat Classification (2021), retains peak times and applies equal scaling across all leads at selected peaks. https://doi.org/10.1007/s42979-021-00924-x
- ECGAug (2021) recombines/transforms annotated QRST waves with accurate resulting fiducial annotations. https://doi.org/10.1016/j.compbiomed.2021.104408
- ACL-ECG (2026) Physio-AUG explicitly targets rhythm/inter-lead coherence. https://doi.org/10.3390/s26031080
- Srivastava et al., Registration of Functional Data Using Fisher-Rao Metric, arXiv:1103.3817, mathematical precedent.
- Nemati, original STAR medRxiv https://doi.org/10.1101/2025.10.23.25338628 already discusses invertibility under assumptions and sinusoidal beat-wise resampling.
- The exact proposed specification was not identified in this targeted search; this is NOT proof of novelty or freedom from prior art. No first-ever claims for diffeomorphism, landmark protection, common lead warp or invertibility. Compare E19-22 to E10, E12, E8 and a matched TaskAug-style temporal baseline before claiming superiority.

## Operator
For eligible closed interval [a,b], L=b-a, u=(t-a)/L:
gamma(t)=t+alpha*L/(2*pi)*sin(pi*u)^2.
g(t)=exp(beta*sin(pi*u)^2). Outside eligible intervals, gamma(t)=t and g(t)=1.
Derivatives satisfy gamma'=1+(alpha/2)*sin(2*pi*u); for |alpha|<1 the map is increasing, fixes endpoints, and has derivative 1 there. g has value 1 and derivative 0 at endpoints. Concatenation is C1, not necessarily C2. Continuous inverse is well-defined, discrete inversion is not guaranteed. A shared linear interpolator and gain preserve exact homogeneous linear lead constraints in exact arithmetic; actual nonzero residuals may change within a gain bound.
The warp may introduce discretization/aliasing or perturb unprotected diagnostic morphology. No clinical label-invariance claim. R peaks come from existing multi-lead agreement detector; +/-120 ms windows are proxies, NOT verified QRS boundaries. The API accepts external trusted closed intervals but the training integration does not delineate P/QRS/T or use diagnostic protection. No claim of preserving PR/QT/ST or true R peaks without verification.

## Configurations
E19 time-only, E20 gain-only, E21 joint, E22 joint with per-lead max-absolute perturbation budget 5% of input max magnitude; deterministic geometric strength backoff, rejection on failure. All share physical mV, BCE, same training protocol. Strengths alpha=0.30 max, beta=0.05 max; these are initial engineering choices, not clinical thresholds. The budget is deliberately not diagnosis-aware or adversarial optimization. Each attempted augmentation logs reason, including rejected and no eligible gap. Only training data are augmented. Existing configurations unchanged.

## Before the grid
Run unit tests, then cbms2027.audit_star_d on fold-0 training data only. Review per-source acceptance and achieved distortion; an acceptance rate near zero or extreme shrinkage means the transform is ineffective and should not be called a useful augmentation. No numeric clinical acceptance claim. Do not select variants on held-out test results. Freeze settings before running the 20-run exploratory grid. Historical cohort limitations remain (record proxies, retrospective labels, conflicting duplicate groups). For clinical and generalization evidence, use verified patient folds/external sources and annotated delineation validation; distinct benchmark required.
