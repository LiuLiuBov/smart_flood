"""Inundation Area <-> River Stage Relationship (IARSR).

The core SW1 idea (Liu & Song, IALLR, Comput. Geosci. 2012; RIA-WSE rating
curves, MDPI RS 2024): within an area of interest (e.g. a polygon around a
gauging station) the inundated area is a monotonic function of the water level.

Build A(h) directly from terrain:

    A(h) = pixel_area * count( elevation <= h )            (absolute DTM levels)
    A(s) = pixel_area * count( HAND       <= s )            (stage above drainage)

The curve is monotonic non-decreasing, so it can be inverted to retrieve the
water level/stage that corresponds to a satellite-measured inundation area.

This needs only a single-date DTM and no training labels — the property that
makes it the right Agile baseline for T2.2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RatingCurve:
    """A monotonic inundation-area / water-level relationship for one AOI."""
    levels: np.ndarray   # water level (or HAND stage), metres, ascending
    areas: np.ndarray    # inundated area, m^2, non-decreasing
    is_stage: bool       # True if `levels` are HAND stages, else absolute DTM
    datum_offset: float = 0.0  # add to convert HAND stage -> absolute level

    def area_to_level(self, area: float) -> float:
        """Invert: area -> water level (clamped to range).

        A(h) is a step function (integer cell counts), so we invert on the
        strictly-increasing breakpoints, taking for each distinct area the
        *first* (lowest) level that reaches it -- the physically meaningful
        waterline level for a measured inundated area.
        """
        ua, idx = np.unique(self.areas, return_index=True)
        ul = self.levels[idx]
        if area <= ua[0]:
            return float(ul[0] + self.datum_offset)
        if area >= ua[-1]:
            return float(ul[-1] + self.datum_offset)
        return float(np.interp(area, ua, ul) + self.datum_offset)

    def level_to_area(self, level: float) -> float:
        """Forward: water level -> inundated area (right-continuous step)."""
        h = level - self.datum_offset
        idx = int(np.clip(np.searchsorted(self.levels, h, side="right") - 1,
                          0, self.areas.size - 1))
        return float(self.areas[idx])


def build_rating_curve(elevation: np.ndarray, pixel_area_m2: float,
                       level_step: float = 0.05, level_pad: float = 0.5,
                       min_cells: int = 25, is_stage: bool = False,
                       valid: np.ndarray | None = None,
                       datum_offset: float = 0.0) -> RatingCurve:
    """Construct A(h) by hypsometry over an AOI.

    Parameters
    ----------
    elevation : DTM (absolute) or HAND (stage) raster for the AOI.
    is_stage  : set True when `elevation` is a HAND raster.
    valid     : optional boolean AOI mask (e.g. the gauge polygon footprint).
    """
    el = elevation.astype(float)
    if valid is not None:
        el = np.where(valid, el, np.nan)
    finite = el[np.isfinite(el)]
    if finite.size < min_cells:
        raise ValueError("Not enough valid DTM cells to build a rating curve.")

    lo = float(np.nanmin(finite)) - (0.0 if is_stage else level_pad)
    lo = max(lo, 0.0) if is_stage else lo
    hi = float(np.nanmax(finite)) + level_pad
    levels = np.arange(lo, hi + level_step, level_step)

    # cumulative count of cells at or below each level == inundated cells
    counts = np.array([(finite <= h).sum() for h in levels], dtype=float)
    areas = counts * pixel_area_m2

    keep = counts >= min_cells
    if keep.sum() < 2:
        keep = counts > 0
    return RatingCurve(levels=levels[keep], areas=areas[keep],
                       is_stage=is_stage, datum_offset=datum_offset)


def estimate_level_from_extent(water_mask: np.ndarray, curve: RatingCurve,
                               pixel_area_m2: float,
                               valid: np.ndarray | None = None) -> dict:
    """Estimate water level for a classified inundation extent within an AOI."""
    m = water_mask.astype(bool)
    if valid is not None:
        m &= valid
    area = float(m.sum()) * pixel_area_m2
    level = curve.area_to_level(area)
    return {"inundated_area_m2": area, "water_level_m": level}
