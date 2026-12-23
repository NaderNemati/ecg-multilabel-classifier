"""Conventional ECG perturbations for a matched-strength benchmark.

All operators preserve input shape, use a shared temporal map for the 12
leads, and do not inspect labels. Strength is a fold-specific maximum
selected from training waveforms only (see augmentation_benchmark).
"""
import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction

MODES = {
    "bench_noise": "amplitude",
    "bench_scale": "amplitude",
    "bench_shift": "time",
    "bench_stretch": "time",
    "bench_sine": "time",
    "bench_uniform": "time",
    "bench_triangle": "amplitude",
}
# Bounds are numerical design choices, not clinical tolerances.
GRIDS = {
    "bench_noise": (.005,.01,.025,.05,.1,.2,.3,.5,.75,1.),
    "bench_scale": (.01,.025,.05,.1,.2,.3,.5,.75,1.,1.5),
    "bench_shift": (.001,.002,.005,.01,.02,.03,.05,.075,.1,.15),
    "bench_stretch": (.005,.01,.025,.05,.1,.2,.3,.4,.5,.75),
    "bench_sine": (.001,.002,.005,.01,.02,.04,.06,.08,.1,.14),
    "bench_uniform": (.005,.01,.025,.05,.075,.1,.15,.25,.35,.5),
    "bench_triangle": (.01,.025,.05,.1,.2,.3,.5,.75,1.,1.5),
}

def relative_l2(x, y):
    x,y = np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64)
    denom = np.linalg.norm(x.ravel())
    if not denom > 0:
        raise ValueError("Zero signal energy")
    return float(np.linalg.norm((y-x).ravel())/denom)

def perturb(x, mode, strength, rng):
    n = x.shape[1]
    if mode not in MODES or not np.isfinite(strength) or not 0 <= strength <= max(GRIDS[mode]):
        raise ValueError(f"Invalid benchmark operator/strength: {mode}, {strength}")
    if n < 2:
        raise ValueError("ECG requires at least two samples")
    if strength == 0:
        return x.copy()
    t = np.linspace(0,1,n)
    # Symmetric signed draws for time maps and log-gains.
    u = rng.uniform(-1,1)*strength
    if mode == "bench_noise":
        # Per-record global RMS, independent Gaussian noise by lead and time.
        y = x + rng.normal(size=x.shape)*(abs(u)*np.sqrt(np.mean(x.astype(np.float64)**2)))
    elif mode == "bench_scale":
        y = x*np.exp(u)
    elif mode == "bench_triangle":
        gain = np.interp(t,[0,rng.uniform(.1,.9),1],[1,np.exp(u),1])
        y = x*gain
    elif mode == "bench_uniform":
        # Constant-rate resampling, anti-alias filtering on compression,
        # center crop / reflection pad back to the original length.
        target = max(2,round(n*(1+u)))
        ratio = Fraction(target,n).limit_denominator(128)
        y = resample_poly(x,ratio.numerator,ratio.denominator,axis=1)
        if y.shape[1] >= n:
            start=(y.shape[1]-n)//2
            y=y[:,start:start+n]
        else:
            d=n-y.shape[1]
            y=np.pad(y,((0,0),(d//2,d-d//2)),mode="reflect")
    else:
        if mode == "bench_shift":
            # Reflection boundaries, not a circular discontinuity.
            q = np.abs(t-u)
            q = np.where(q>1,2-q,q)
        elif mode == "bench_stretch":
            # One randomly placed internal knot; positive slopes.
            knot = rng.uniform(.25,.75)
            q = np.interp(t,[0,knot,1],[0,knot+u*min(knot,1-knot),1])
        elif mode == "bench_sine":
            # Endpoint-fixed smooth monotone warp: derivative >= 1-2*pi*.14.
            q = t+u*np.sin(2*np.pi*t)
        else:
            raise ValueError(mode)
        y = np.stack([np.interp(q,t,row) for row in x])
    y = np.asarray(y,dtype=x.dtype)
    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("Invalid benchmark output")
    return y
