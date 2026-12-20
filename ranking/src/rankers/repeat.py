"""Two experts, selected by whether this buyer viewed the candidate."""

import numpy as np
from .base import booster


def score(rows, x, profile, edges):
    # Profile columns 2: contain views, repeat/favorite/contact ratios and
    # number of distinct listings in the buyer's segment.
    seen = x[:, 0] > 0
    result = np.empty(len(x))
    for mask, name in [(seen, "repeat"), (~seen, "discovery")]:
        if mask.any():
            design = np.column_stack((x[mask], profile[mask, 2:]))
            result[mask] = booster(name, design)
    return result
