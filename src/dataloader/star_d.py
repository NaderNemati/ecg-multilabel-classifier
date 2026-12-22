"""Experimental fixed-landmark sinusoidal STAR-D, continuous-map guarantees only.

The default protects R-centred windows, NOT delineated P/QRS/T boundaries.
Optional trusted intervals may be supplied by an external delineation pipeline.
All channels use the same linear interpolation weights and positive gain.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StarDConfig:
    time_strength: float = .30
    amplitude_strength: float = .05
    guard_seconds: float = .12
    min_gap_seconds: float = .08
    relative_budget: float | None = None
    max_attempts: int = 8


def star_d(ecg, fs, r_peaks, rng, config=StarDConfig(), protected_intervals=()):
    """Return transformed signal and audit. Input shape (leads, samples).

    Closed integer protected intervals are unchanged exactly. Time_strength
    bounds |alpha| in gamma=t+alpha*L/(2*pi)*sin(pi*u)^2. Gain=exp(beta*sin(pi*u)^2).
    Adaptive budget is maximum absolute change relative to each lead's max
    absolute input (not a clinical threshold). A zero lead must stay zero.
    """
    x = np.asarray(ecg)
    c = config
    if x.ndim != 2 or x.shape[1] < 2 or not np.issubdtype(x.dtype, np.floating) or not np.isfinite(x).all():
        raise ValueError("Expected finite floating (leads, samples) ECG")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid fs")
    if not (0 <= c.time_strength < 1 and 0 <= c.amplitude_strength <= .2
            and np.isfinite(c.guard_seconds) and c.guard_seconds > 0
            and np.isfinite(c.min_gap_seconds) and c.min_gap_seconds > 0
            and isinstance(c.max_attempts, int) and c.max_attempts >= 1
            and (c.relative_budget is None or 0 < c.relative_budget <= 1)):
        raise ValueError("Invalid STAR-D configuration")
    n = x.shape[1]
    def reject(reason):
        return x.copy(), {"accepted": False, "reason": reason}
    p = np.asarray(r_peaks)
    if p.ndim != 1 or len(p) < 3 or not np.isfinite(p).all():
        return reject("insufficient_peaks")
    if np.any(p != np.floor(p)) or np.any(p < 0) or np.any(p >= n) or np.any(np.diff(p) <= 0):
        return reject("invalid_peaks")
    p = p.astype(int)
    guard = max(1, int(np.ceil(fs*c.guard_seconds)))
    # Prefix/suffix and union of all guards. Overlapping guards are merged.
    intervals = [(0,int(p[0])),(int(p[-1]),n-1)]
    intervals += [(max(0,int(r)-guard),min(n-1,int(r)+guard)) for r in p]
    for a,b in protected_intervals:
        if not (np.isfinite(a) and np.isfinite(b) and int(a)==a and int(b)==b and 0<=a<=b<n):
            raise ValueError("Invalid protected interval")
        intervals.append((int(a),int(b)))
    merged = []
    for a,b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0],max(b,merged[-1][1]))
        else:
            merged.append((a,b))
    gaps = [(b,a) for (_,b),(a,_) in zip(merged,merged[1:])
            if a-b >= max(2,int(np.ceil(fs*c.min_gap_seconds)))]
    if not gaps:
        return reject("no_eligible_gap")
    if c.time_strength == c.amplitude_strength == 0:
        return reject("identity")
    # Sinusoidal schedule across eligible gaps; independent phases.
    phase_t,phase_g = rng.uniform(0,2*np.pi,2)
    phase = 2*np.pi*np.arange(len(gaps))/len(gaps)
    alpha = c.time_strength*np.sin(phase+phase_t)
    beta = c.amplitude_strength*np.sin(phase+phase_g)
    t = np.arange(n,dtype=float)
    scale = np.max(np.abs(x.astype(float)),axis=1)
    for attempt in range(c.max_attempts):
        factor = .5**attempt
        warp = t.copy()
        gain = np.ones(n)
        for (a,b),at,bt in zip(gaps,alpha,beta):
            idx = np.arange(a+1,b)
            bump = np.sin(np.pi*(idx-a)/(b-a))**2
            warp[idx] += factor*at*(b-a)/(2*np.pi)*bump
            gain[idx] = np.exp(factor*bt*bump)
        if not np.all(np.diff(warp)>0):
            return reject("nonmonotone_grid")
        # Single shared piecewise-linear interpolator, no extrapolation.
        lo = np.floor(warp).astype(int)
        hi = np.minimum(lo+1,n-1)
        w = warp-lo
        y = ((1-w)*x[:,lo]+w*x[:,hi])*gain
        y = y.astype(x.dtype)
        if not np.isfinite(y).all():
            return reject("nonfinite_output")
        diff = np.max(np.abs(y.astype(float)-x),axis=1)
        ratios = np.divide(diff,scale,out=np.zeros_like(diff),where=scale>0)
        relative = float(ratios.max())
        if c.relative_budget is not None and relative > c.relative_budget:
            continue
        if not np.any(y != x):
            return reject("identity")
        return y, {"accepted":True,"reason":"accepted","attempts":attempt+1,
                   "eligible_gaps":len(gaps),"protected_intervals":merged,
                   "output_r_peaks":p.tolist(),"min_grid_step":float(np.diff(warp).min()),
                   "max_grid_step":float(np.diff(warp).max()),
                   "max_displacement_samples":float(np.max(np.abs(warp-t))),
                   "max_gain_deviation":float(np.max(np.abs(gain-1))),
                   "relative_peak_change":relative,"strength_scale":factor}
    return reject("budget_rejection")
