"""Synthetic terrain + imagery for tests and the demo (no real data needed).

A V-shaped river valley: a longitudinal slope along-stream and a parabolic
cross-section. For such terrain the inundation area at level h is analytic, so
we can check that the IARSR rating curve recovers known water levels.
"""
from __future__ import annotations

import numpy as np


def valley_dem(shape=(200, 200), along_slope=0.002, cross_curv=0.02,
               pixel=10.0) -> np.ndarray:
    """V-shaped valley DEM (metres). x = along-stream, y = cross-stream."""
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    centre = nx / 2.0
    along = along_slope * yy * pixel                      # gentle downstream drop
    cross = cross_curv * ((xx - centre) * pixel / 10.0) ** 2  # parabolic banks
    return (along + cross).astype(float)


def hand_from_valley(dem: np.ndarray) -> np.ndarray:
    """Analytic HAND for the synthetic valley: height above the thalweg of each row."""
    thalweg = dem.min(axis=1, keepdims=True)              # channel bottom per row
    return (dem - thalweg).astype(float)


def flood_to_stage(hand: np.ndarray, stage: float) -> np.ndarray:
    """Ground-truth inundation mask for a HAND stage."""
    return (hand >= 0.0) & (hand <= stage)


def synth_s1(water_mask: np.ndarray, water_db=-18.0, land_db=-7.0,
             speckle=1.2, seed=0) -> np.ndarray:
    """Synthetic S1 dB backscatter: low over water, high over land, + speckle."""
    rng = np.random.default_rng(seed)
    base = np.where(water_mask, water_db, land_db).astype(float)
    return base + rng.normal(0.0, speckle, size=water_mask.shape)


def synth_s2(water_mask: np.ndarray, seed=1) -> dict:
    """Synthetic S2 reflectance bands giving a clean MNDWI contrast."""
    rng = np.random.default_rng(seed)

    def band(water_val, land_val, noise=0.01):
        a = np.where(water_mask, water_val, land_val).astype(float)
        return np.clip(a + rng.normal(0, noise, water_mask.shape), 0, 1)

    # water: high green, low NIR/SWIR -> high NDWI & MNDWI
    return {
        "blue": band(0.10, 0.12),
        "green": band(0.12, 0.10),
        "nir": band(0.04, 0.30),
        "swir1": band(0.03, 0.25),
        "swir2": band(0.02, 0.20),
    }
