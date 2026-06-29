"""Configuration objects for the SW1 prototype.

Keeping configuration explicit and adaptable is a WP2 requirement: the method
"must be adaptable to varying environmental conditions". Per-reach overrides of
these defaults are how local land-cover / bank characteristics are handled.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class S1Config:
    """Sentinel-1 water-extraction parameters."""
    band: str = "VV"               # VV is the GFM operational choice over land
    units: str = "dB"              # backscatter assumed already calibrated to dB
    water_is_low: bool = True      # open water = specular = low backscatter
    split_tiles: int = 8           # tiles per axis for split-based thresholding
    min_bimodality: float = 0.55   # Ashman's D-like selection of valid tiles
    smooth_sigma: float = 0.0      # optional Gaussian pre-smoothing (speckle)


@dataclass
class S2Config:
    """Sentinel-2 water-extraction parameters."""
    index: str = "MNDWI"           # one of NDWI, MNDWI, AWEInsh, AWEIsh
    threshold: float | None = None  # None -> automatic (Otsu)
    fraction: bool = True          # also produce a soft sub-pixel water fraction
    shadow_guard: bool = True      # damp obvious terrain/cloud shadow false water


@dataclass
class IARSRConfig:
    """Rating-curve construction parameters."""
    use_hand: bool = True          # build A(h) from HAND (stage) vs raw DEM (level)
    level_step: float = 0.05       # m, vertical sampling of the rating curve
    level_pad: float = 0.5         # m, pad above/below observed extent range
    min_cells: int = 25            # ignore curve samples below this support


@dataclass
class SW1Config:
    """Top-level SW1 configuration."""
    pixel_size_m: float = 10.0     # nominal S1/S2 pixel size
    s1: S1Config = field(default_factory=S1Config)
    s2: S2Config = field(default_factory=S2Config)
    iarsr: IARSRConfig = field(default_factory=IARSRConfig)

    @property
    def pixel_area_m2(self) -> float:
        return self.pixel_size_m * self.pixel_size_m
