"""Experimental STAR-PC: synchronized, bounded ECG deformation.

Input: calibrated ECG in mV, shape (leads, samples), explicit sampling rate
and externally validated R peaks. No peak detection or normalization here.
This is a research prototype, not a clinically validated transform.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class StarPCConfig:
    time_strength: float = 0.08
    amplitude_strength: float = 0.03
    qrs_guard_seconds: float = 0.10
    max_rr_relative_change: float = 0.10
    max_rr_ratio_change: float = 0.10
    max_attempts: int = 8
    preserve_edges: bool = False


def star_pc(ecg, fs, r_peaks, rng, config=StarPCConfig()):
    """Return (ECG, audit dict); reject unsafe candidates, never truncate.

    Warp maps output sample coordinates to input coordinates. Around each
    R peak a translated protected interval has exactly unit slope.
    Shared positive gain and time map preserve linear lead relationships.
    RR constraints are proxies, not guarantees of diagnosis preservation.
    """
    x = np.asarray(ecg)
    if x.ndim != 2 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected finite (leads, samples) ECG")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid sampling rate")
    c = config
    if not (0 <= c.time_strength <= .3 and
            0 <= c.amplitude_strength <= .2 and
            c.qrs_guard_seconds > 0 and
            0 <= c.max_rr_relative_change <= .3 and
            0 <= c.max_rr_ratio_change <= .3 and c.max_attempts >= 1):
        raise ValueError("Invalid STAR-PC configuration")
    n = x.shape[1]
    p = np.asarray(r_peaks)
    def reject(reason):
        return x.copy(), {"accepted": False, "reason": reason}
    if p.ndim != 1 or len(p) < 3 or not np.isfinite(p).all():
        return reject("insufficient_peaks")
    if np.any(p != np.floor(p)):
        return reject("noninteger_peaks")
    p = p.astype(int)
    guard = max(1, round(fs * c.qrs_guard_seconds))
    rr = np.diff(p).astype(float)
    if p[0] <= guard or p[-1] >= n - 1 - guard or np.any(rr <= 2 * guard):
        return reject("invalid_or_overlapping_guards")
    if c.time_strength == 0 and c.amplitude_strength == 0:
        return x.copy(), {"accepted": True, "reason": "identity"}
    t = np.arange(n, dtype=float)
    u = np.linspace(0, 1, len(rr), endpoint=False)
    for attempt in range(1, c.max_attempts + 1):
        delta = np.sin(2*np.pi*u + rng.uniform(0, 2*np.pi))
        delta -= np.average(delta, weights=rr)
        delta /= max(1., np.max(np.abs(delta)))
        new_rr = rr * (1 + c.time_strength * delta)
        q = np.rint(np.r_[p[0], p[0] + np.cumsum(new_rr)]).astype(int)
        q[-1] = p[-1]
        new_rr = np.diff(q).astype(float)
        rel = np.max(np.abs(new_rr/rr - 1))
        if np.any(new_rr <= 2*guard) or rel > c.max_rr_relative_change:
            continue
        ratio_change = np.max(np.abs(
            (new_rr[1:]/new_rr[:-1]) / (rr[1:]/rr[:-1]) - 1))
        if ratio_change > c.max_rr_ratio_change:
            continue
        src = np.r_[0, np.column_stack((p-guard,p,p+guard)).ravel(), n-1]
        dst = np.r_[0, np.column_stack((q-guard,q,q+guard)).ravel(), n-1]
        if np.any(np.diff(dst) <= 0):
            continue
        warp = np.interp(t, dst, src)
        # Shared smooth gain, fixed to unity inside all protected QRS regions.
        phase = rng.uniform(0, 2*np.pi)
        gain = 1 + c.amplitude_strength*np.sin(2*np.pi*t/(n-1)+phase)
        distance = np.min(np.abs(t[:,None]-q[None,:]), axis=1)
        ramp = np.clip((distance-guard)/guard, 0, 1)
        gain = 1 + (gain-1)*(.5-.5*np.cos(np.pi*ramp))
        if c.preserve_edges:
            gain[(t < p[0]) | (t > p[-1])] = 1.
        y = np.stack([np.interp(warp,t,lead) for lead in x])*gain
        if c.preserve_edges:
            y[:, :p[0]] = x[:, :p[0]]
            y[:, p[-1]+1:] = x[:, p[-1]+1:]
        return y.astype(np.result_type(x.dtype,np.float32)), {
            "accepted": True, "attempts": attempt,
            "max_rr_relative_change": float(rel),
            "max_rr_ratio_change": float(ratio_change),
            "max_gain_deviation": float(np.max(np.abs(gain-1))),
            "output_r_peaks": q.tolist(),
            "qrs_guard_samples": guard}
    return reject("constraint_rejection")

