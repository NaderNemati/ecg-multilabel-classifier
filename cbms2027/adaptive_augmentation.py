"""Training-only prevalence-informed augmentation exposure, matched mean attempt rate."""
import numpy as np


def class_aware_probabilities(y, probability=.5, power=.5, max_multiplier=3., cap=.9):
    """Use known training positives only. Bound rarity gain and match mean probability.

    For multilabel records, use the largest rarity multiplier among positive labels.
    Normal/unknown-only rows receive multiplier one before mean-rate normalization.
    Matching attempted exposure does not guarantee matching accepted transforms.
    """
    y = np.asarray(y)
    if y.ndim != 2 or not y.shape[0] or not y.shape[1] or not np.isin(y, [-1,0,1]).all():
        raise ValueError("Expected nonempty training label matrix with -1/0/1")
    if not (0 <= probability <= cap <= 1 and 0 <= power <= 1 and max_multiplier >= 1):
        raise ValueError("Invalid class-aware augmentation settings")
    pos = y == 1
    counts = pos.sum(axis=0)
    factors = np.ones(len(counts))
    if counts.any():
        known = counts > 0
        factors[known] = np.minimum(max_multiplier, (counts.max()/counts[known])**power)
    multiplier = np.max(np.where(pos, factors, 1.), axis=1)
    if probability == 0:
        return np.zeros(len(y))
    lo, hi = 0., cap
    for _ in range(60):
        mid = (lo + hi)/2
        if np.minimum(cap, mid*multiplier).mean() < probability:
            lo = mid
        else:
            hi = mid
    return np.minimum(cap, (lo+hi)/2*multiplier)
