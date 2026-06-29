"""Height Above Nearest Drainage (HAND) and stage -> inundation extent.

HAND (Rennó et al. 2008; Nobre et al. 2011) converts a DEM into the vertical
distance from each cell to its nearest hydrologically-connected stream cell.
For a given in-channel stage `s`, all cells with HAND <= s are inundated -- a
fully terrain-driven, invertible inundation model (the basis of the US National
Water Model FIM service).

Computing HAND needs flow routing (D8). We delegate that to `pysheds` when
available; everything downstream (stage -> extent, and HAND -> IARSR via
`iarsr.build_rating_curve(..., is_stage=True)`) is pure NumPy.

Caveats documented in the literature and to keep in mind for T2.2(d):
- HAND is a geomorphic approximation; cell-level accuracy can be modest in
  low-relief terrain and is sensitive to the stream-network definition and to
  Manning's n if a synthetic rating curve is added (NWM-HAND, NHESS 2019).
- A high-quality (VHR) DTM materially improves results -- which is our case.
"""
from __future__ import annotations

import numpy as np


def stage_to_extent(hand: np.ndarray, stage: float,
                    valid: np.ndarray | None = None) -> np.ndarray:
    """Inundation extent for a given stage: cells with 0 <= HAND <= stage."""
    h = hand.astype(float)
    mask = np.isfinite(h) & (h >= 0.0) & (h <= stage)
    if valid is not None:
        mask &= valid
    return mask


def extent_to_stage(hand: np.ndarray, water_mask: np.ndarray,
                    q: float = 0.95) -> float:
    """Approximate stage implied by an observed extent.

    The stage is the high quantile of HAND over the wet cells (robust to a few
    misclassified high cells). q=0.95 ignores the top 5% as outliers.
    """
    vals = hand[np.asarray(water_mask, dtype=bool) & np.isfinite(hand)]
    if vals.size == 0:
        return float("nan")
    return float(np.quantile(vals, q))


def compute_hand(dem: np.ndarray, *, affine=None, crs=None,
                 acc_threshold: int = 1000) -> np.ndarray:
    """Compute a HAND raster from a DEM using pysheds (optional dependency).

    Parameters
    ----------
    dem           : 2-D elevation array.
    affine, crs   : georeferencing (required by pysheds Raster).
    acc_threshold : flow-accumulation cells above which a cell is 'stream'.

    Raises
    ------
    ImportError if pysheds is not installed (install the `geo` extra).
    """
    try:
        from pysheds.grid import Grid
        from pysheds.view import Raster, ViewFinder
    except ImportError as exc:  # pragma: no cover - exercised only without pysheds
        raise ImportError(
            "compute_hand requires pysheds: pip install 'smartflood[geo]'. "
            "Alternatively pass a precomputed HAND raster to the pipeline."
        ) from exc

    if affine is None:
        raise ValueError("An affine transform is required to compute HAND.")

    view = ViewFinder(affine=affine, shape=dem.shape, crs=crs, nodata=np.nan)
    grid = Grid(viewfinder=view)
    dem_r = Raster(dem.astype(float), viewfinder=view)

    pit_filled = grid.fill_pits(dem_r)
    flooded = grid.fill_depressions(pit_filled)
    inflated = grid.resolve_flats(flooded)
    fdir = grid.flowdir(inflated)
    acc = grid.accumulation(fdir)
    streams = acc > acc_threshold
    hand = grid.compute_hand(fdir, inflated, streams)
    return np.asarray(hand, dtype=float)
