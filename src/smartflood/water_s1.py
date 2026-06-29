"""Sentinel-1 SAR water extraction.

Two transparent, label-free thresholding strategies:

- `otsu_water`     : global Otsu on dB backscatter. Reliable when water occupies
                     a non-trivial scene fraction.
- `split_threshold`: split-based thresholding (Chini et al.; Martinis et al.).
                     The scene is tiled; only tiles with a clear bimodal
                     histogram contribute a threshold, which fixes the well-known
                     Otsu failure when water is <~10% of the image.

Open water acts as a specular reflector -> low backscatter -> the low mode of a
bimodal histogram.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu


def _ashman_d(values: np.ndarray, thr: float) -> float:
    """Ashman's D between the two sub-populations split at `thr`.

    D > ~2 indicates a clearly bimodal (separable) histogram.
    """
    lo = values[values <= thr]
    hi = values[values > thr]
    if lo.size < 8 or hi.size < 8:
        return 0.0
    s = np.sqrt(0.5 * (lo.var() + hi.var()))
    if s < 1e-9:
        return 0.0
    return float(abs(hi.mean() - lo.mean()) / s * np.sqrt(2.0) / 2.0 * np.sqrt(2.0))


def otsu_water(sigma0_db: np.ndarray, water_is_low: bool = True,
               smooth_sigma: float = 0.0,
               valid: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Global Otsu water mask on calibrated dB backscatter."""
    img = sigma0_db.astype(float)
    if smooth_sigma > 0:
        img = gaussian_filter(img, smooth_sigma)
    data = img[np.isfinite(img)] if valid is None else img[valid & np.isfinite(img)]
    thr = float(threshold_otsu(data)) if data.size > 16 else float(np.nanmedian(img))
    mask = img < thr if water_is_low else img > thr
    if valid is not None:
        mask &= valid
    return mask, thr


def split_threshold(sigma0_db: np.ndarray, tiles: int = 8,
                    min_bimodality: float = 0.55, water_is_low: bool = True,
                    valid: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Split-based thresholding.

    The image is split into `tiles` x `tiles` blocks; a per-block Otsu threshold
    is kept only for blocks whose histogram is sufficiently bimodal. The global
    threshold is the (bimodality-weighted) average of the retained thresholds.
    """
    img = sigma0_db.astype(float)
    H, W = img.shape
    hs, ws = max(H // tiles, 1), max(W // tiles, 1)
    thr_vals, weights = [], []
    for i in range(0, H, hs):
        for j in range(0, W, ws):
            block = img[i:i + hs, j:j + ws]
            b = block[np.isfinite(block)]
            if b.size < 64 or np.allclose(b.min(), b.max()):
                continue
            t = float(threshold_otsu(b))
            d = _ashman_d(b, t)
            if d >= min_bimodality:
                thr_vals.append(t)
                weights.append(d)
    if not thr_vals:  # fall back to the global estimate
        return otsu_water(img, water_is_low=water_is_low, valid=valid)
    thr = float(np.average(thr_vals, weights=weights))
    mask = img < thr if water_is_low else img > thr
    if valid is not None:
        mask &= valid
    return mask, thr
