"""Controlled augmentations. Legacy STAR is a manuscript-inspired reconstruction,
not an assertion that the historical implementation or results were reproduced.
"""
import numpy as np
from scipy.signal import resample_poly
from fractions import Fraction
from src.dataloader.star_pc import star_pc, StarPCConfig
from src.dataloader.star_d import star_d, StarDConfig
from .benchmark_augment import MODES, perturb

def resample(x, fs, target_fs):
    if fs == target_fs:
        return x
    ratio = Fraction(float(target_fs) / float(fs)).limit_denominator(10000)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=-1)

def detect_peaks(x, fs):
    import neurokit2 as nk
    candidates = []
    # Standard lead II, then I and V2 as fallback.
    for lead in [1, 0, 7]:
        try:
            cleaned = nk.ecg_clean(x[lead], sampling_rate=fs)
            _, info = nk.ecg_peaks(cleaned, sampling_rate=fs)
            p = np.asarray(info["ECG_R_Peaks"], dtype=int)
            if len(p) >= 3 and np.all(np.diff(p) > .20 * fs) and np.all(np.diff(p) < 3 * fs):
                candidates.append(p)
        except (ValueError, IndexError, ZeroDivisionError, RuntimeError):
            continue
    for p in candidates:
        for q in candidates:
            if p is q: continue
            agreement = np.mean(np.min(np.abs(p[:, None] - q[None, :]), axis=1) <= .08 * fs)
            reverse = np.mean(np.min(np.abs(q[:, None] - p[None, :]), axis=1) <= .08 * fs)
            if min(agreement, reverse) >= .8:
                return p
    return np.array([], dtype=int)

def original_star(x, peaks, rng, low=.8, high=1.3):
    """Shared R-R segmentation, sinusoidal time and gain coefficients.
    Preserve total length through weighted normalization and largest remainder.
    This differs from the paper's optional length equalization/padding."""
    if len(peaks) < 3:
        return x.copy(), False
    rr = np.diff(peaks)
    coeff = low + (high-low)*(1+np.sin(2*np.pi*np.arange(len(rr))/len(rr)+rng.uniform(0,2*np.pi)))/2
    exact = coeff * rr
    exact *= rr.sum()/exact.sum()
    lengths = np.floor(exact).astype(int)
    residual = rr.sum() - lengths.sum()
    lengths[np.argsort(-(exact-lengths))[:residual]] += 1
    if min(lengths) < 2:
        return x.copy(), False
    out = [x[:, :peaks[0]]]
    for a,b,n,c in zip(peaks[:-1],peaks[1:],lengths,coeff):
        out.append(np.stack([np.interp(np.linspace(0,b-a-1,n),np.arange(b-a),row[a:b]) for row in x])*c)
    out.append(x[:, peaks[-1]:])
    return np.concatenate(out, axis=1).astype(x.dtype), True

def augment(x, fs, mode, rng, probability=.5, time_strength=.08, amplitude_strength=.03):
    if mode == "none" or rng.random() >= probability:
        return x, "not_selected"
    if mode == "triangle":
        t = np.linspace(0,1,x.shape[1])
        gain = np.interp(t,[0,rng.uniform(.1,.9),1],[1,rng.uniform(.25,4),1])
        return (x*gain).astype(x.dtype), "accepted"
    if mode in MODES:
        strength = time_strength if MODES[mode] == "time" else amplitude_strength
        return perturb(x, mode, strength, rng), "accepted"
    p = detect_peaks(x, fs)
    if mode == "star":
        y, accepted = original_star(x,p,rng)
        return y, "accepted" if accepted else "peak_rejection"
    if mode in {"star_d_time", "star_d_amplitude", "star_d_joint", "star_d_adaptive"}:
        config = StarDConfig(
            time_strength=0 if mode=="star_d_amplitude" else time_strength,
            amplitude_strength=0 if mode=="star_d_time" else amplitude_strength,
            relative_budget=.05 if mode=="star_d_adaptive" else None)
        y, audit = star_d(x, fs, p, rng, config)
        return y, audit["reason"]
    if mode not in {"star_pc","star_pc_time","star_pc_amplitude","star_pc_v2"}:
        raise ValueError(mode)
    c = StarPCConfig(time_strength=0 if mode=="star_pc_amplitude" else time_strength,
                     amplitude_strength=0 if mode=="star_pc_time" else amplitude_strength,
                     preserve_edges=mode=="star_pc_v2")
    y, audit = star_pc(x, fs, p, rng, c)
    return y, "accepted" if audit["accepted"] else audit["reason"]
