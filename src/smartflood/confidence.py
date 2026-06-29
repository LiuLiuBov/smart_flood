"""Per-pixel confidence layer.

WP2 requires SW1 to "assign confidence levels distinguishing easy-to-classify
cases and complicated ones". Two complementary, label-free signals:

1. Ensemble agreement  -- how consistently independent classifiers (S1 Otsu,
   S1 split, S2 index, ...) label a pixel. This mirrors the Copernicus GFM
   ensemble likelihood, the mean of independent classification likelihoods.
2. Class ambiguity     -- distance of a soft score (e.g. S2 water fraction) from
   its decision threshold (0.5). Pixels near 0.5 are ambiguous mixed pixels
   (the river bank), echoing class-ambiguity-index active learning.

Both are combined into a [0, 1] confidence raster; `hard_cases` flags the cells
that T2.2(d) should analyse and that later iterations should refine.
"""
from __future__ import annotations

import numpy as np


def ensemble_agreement(masks: list[np.ndarray]) -> np.ndarray:
    """Fraction of classifiers that agree with the majority vote, per pixel.

    Returns values in [0.5, 1.0]: 1.0 = unanimous, 0.5 = maximally split.
    """
    stack = np.stack([m.astype(float) for m in masks], axis=0)
    vote = stack.mean(axis=0)                      # fraction voting "water"
    agree = np.maximum(vote, 1.0 - vote)           # agreement with majority
    return agree


def class_ambiguity_confidence(fraction: np.ndarray) -> np.ndarray:
    """Confidence from a soft water fraction: |frac - 0.5| * 2 -> [0, 1]."""
    return np.clip(np.abs(fraction - 0.5) * 2.0, 0.0, 1.0)


def combine(masks: list[np.ndarray],
            fraction: np.ndarray | None = None,
            weights: tuple[float, float] = (0.6, 0.4)) -> np.ndarray:
    """Combine ensemble agreement and (optional) class-ambiguity confidence."""
    conf = ensemble_agreement(masks)
    # remap agreement [0.5,1] -> [0,1] so it is comparable to the ambiguity term
    conf = (conf - 0.5) * 2.0
    if fraction is not None:
        amb = class_ambiguity_confidence(fraction)
        w0, w1 = weights
        conf = (w0 * conf + w1 * amb) / (w0 + w1)
    return np.clip(conf, 0.0, 1.0)


def hard_cases(confidence: np.ndarray, q: float = 0.25) -> np.ndarray:
    """Boolean mask of the lowest-confidence cells (default: bottom quartile)."""
    finite = confidence[np.isfinite(confidence)]
    if finite.size == 0:
        return np.zeros_like(confidence, dtype=bool)
    thr = float(np.quantile(finite, q))
    return np.isfinite(confidence) & (confidence <= thr)
