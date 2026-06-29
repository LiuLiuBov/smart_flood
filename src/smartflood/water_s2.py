"""Sentinel-2 optical water extraction.

Implements the standard water indices and a simple sub-pixel water *fraction*.

References (see docs/T2.2_research.tex):
- McFeeters NDWI; Xu MNDWI; Feyisa et al. AWEI.
- Index inter-comparison shows no single index wins everywhere; AWEI_nsh and
  MNDWI are robust defaults, AWEI_sh is threshold-sensitive (H2Open 2025).
- The soft water fraction is a pragmatic stand-in for full spectral-unmixing
  sub-pixel mapping (RSE 2024; MDPI Water 2023), to be applied on the bank zone.
"""
from __future__ import annotations

import numpy as np
from skimage.filters import threshold_otsu


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = a - b
    den = a + b
    out = np.zeros_like(num, dtype=float)
    valid = np.abs(den) > 1e-12
    out[valid] = num[valid] / den[valid]
    return out


def ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    """Normalized Difference Water Index (McFeeters, 1996)."""
    return _safe_ratio(green.astype(float), nir.astype(float))


def mndwi(green: np.ndarray, swir: np.ndarray) -> np.ndarray:
    """Modified NDWI (Xu, 2006). Better suppression of built-up land."""
    return _safe_ratio(green.astype(float), swir.astype(float))


def awei_nsh(green, nir, swir1, swir2) -> np.ndarray:
    """Automated Water Extraction Index, no-shadow variant (Feyisa et al., 2014)."""
    g, n, s1, s2 = (x.astype(float) for x in (green, nir, swir1, swir2))
    return 4.0 * (g - s1) - (0.25 * n + 2.75 * s2)


def awei_sh(blue, green, nir, swir1, swir2) -> np.ndarray:
    """AWEI shadow variant (Feyisa et al., 2014)."""
    b, g, n, s1, s2 = (x.astype(float) for x in (blue, green, nir, swir1, swir2))
    return b + 2.5 * g - 1.5 * (n + s1) - 0.25 * s2


def compute_index(name: str, bands: dict[str, np.ndarray]) -> np.ndarray:
    """Dispatch by index name. `bands` keyed by 'blue','green','nir','swir1','swir2'."""
    name = name.upper()
    if name == "NDWI":
        return ndwi(bands["green"], bands["nir"])
    if name == "MNDWI":
        return mndwi(bands["green"], bands["swir1"])
    if name == "AWEINSH":
        return awei_nsh(bands["green"], bands["nir"], bands["swir1"], bands["swir2"])
    if name == "AWEISH":
        return awei_sh(bands["blue"], bands["green"], bands["nir"],
                       bands["swir1"], bands["swir2"])
    raise ValueError(f"Unknown index '{name}'")


def auto_threshold(index_img: np.ndarray, valid: np.ndarray | None = None) -> float:
    """Otsu threshold on a (finite) water index."""
    data = index_img[np.isfinite(index_img)] if valid is None else index_img[valid]
    data = data[np.isfinite(data)]
    if data.size < 16 or np.allclose(data.min(), data.max()):
        return float(np.nanmedian(index_img))
    return float(threshold_otsu(data))


def water_mask(index_img: np.ndarray, threshold: float | None = None,
               valid: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Binary water mask from a water index (water = index above threshold)."""
    thr = auto_threshold(index_img, valid) if threshold is None else threshold
    mask = index_img > thr
    if valid is not None:
        mask &= valid
    return mask, thr


def water_fraction(index_img: np.ndarray, thr: float,
                   spread: float | None = None) -> np.ndarray:
    """Soft sub-pixel water fraction in [0, 1] via a logistic around the threshold.

    A transparent surrogate for spectral-unmixing sub-pixel water mapping. The
    output doubles as a *certainty* signal: values near 0.5 are mixed/ambiguous
    pixels — exactly the bank cells that dominate IARSR error and that later
    iterations should refine with proper endmember unmixing.
    """
    x = index_img.astype(float)
    if spread is None:
        finite = x[np.isfinite(x)]
        spread = max(np.std(finite) * 0.5, 1e-3) if finite.size else 1.0
    frac = 1.0 / (1.0 + np.exp(-(x - thr) / spread))
    frac[~np.isfinite(x)] = np.nan
    return frac
