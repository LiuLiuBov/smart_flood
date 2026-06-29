"""Floodwater surface elevation and depth from an inundation extent + DEM.

Faithful, dependency-light reimplementation of the FwDET concept
(Cohen et al., NHESS 2019): the local floodwater-surface elevation (WSE) of a
flooded cell is taken from the elevation of its *nearest inundation-boundary
cell*; depth is WSE - DEM.

FwDET v2.0 uses a non-iterative cost allocation; here we use an exact Euclidean
distance transform with `return_indices`, which yields the same nearest-boundary
assignment. An optional cost mask prevents elevation being drawn across
permanent water bodies (the v2.0 high-cost-on-water trick).

This provides an independent water-level estimate per pixel that cross-checks the
IARSR rating-curve estimate, and supplies the depth maps SW1 can export.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def boundary_cells(extent: np.ndarray) -> np.ndarray:
    """Inundation-boundary cells: flooded cells adjacent to non-flooded cells."""
    extent = extent.astype(bool)
    eroded = ndimage.binary_erosion(extent, border_value=0)
    return extent & ~eroded


def floodwater_elevation(extent: np.ndarray, dem: np.ndarray,
                         exclude: np.ndarray | None = None) -> np.ndarray:
    """Per-cell floodwater-surface elevation from nearest boundary cell.

    Parameters
    ----------
    extent  : boolean inundation mask.
    dem     : elevation raster aligned with `extent`.
    exclude : optional mask of cells (e.g. permanent open water, NoData) whose
              elevation must not be used as a boundary source.
    """
    extent = extent.astype(bool)
    bnd = boundary_cells(extent)
    if exclude is not None:
        bnd &= ~exclude.astype(bool)
    if not bnd.any():
        return np.full(dem.shape, np.nan, dtype=float)

    # distance transform of the *complement* of boundary cells, returning, for
    # every cell, the index of the nearest boundary cell.
    inds = ndimage.distance_transform_edt(~bnd, return_distances=False,
                                          return_indices=True)
    wse = dem[tuple(inds)].astype(float)
    wse[~extent] = np.nan
    return wse


def floodwater_depth(extent: np.ndarray, dem: np.ndarray,
                     exclude: np.ndarray | None = None,
                     clip_negative: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return (depth, wse). Depth = WSE - DEM over the inundation extent."""
    wse = floodwater_elevation(extent, dem, exclude=exclude)
    depth = wse - dem.astype(float)
    if clip_negative:
        depth = np.where(depth < 0, 0.0, depth)
    depth[~extent.astype(bool)] = np.nan
    return depth, wse


def reach_water_level(extent: np.ndarray, dem: np.ndarray,
                      exclude: np.ndarray | None = None,
                      reducer: str = "median") -> float:
    """Single representative WSE for an AOI (boundary-elevation statistic).

    A robust scalar water level for a gauge polygon, complementing the IARSR
    rating-curve estimate. `median` is the speckle/outlier-robust default.
    """
    bnd = boundary_cells(extent.astype(bool))
    if exclude is not None:
        bnd &= ~exclude.astype(bool)
    vals = dem[bnd]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return float("nan")
    return float(np.median(vals) if reducer == "median" else np.mean(vals))
