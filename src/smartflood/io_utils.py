"""Thin raster/vector I/O helpers (optional rasterio/shapely backend).

Kept separate so the numeric core stays import-light. Functions here raise a
clear error if the `geo` extra is not installed.
"""
from __future__ import annotations

import numpy as np


def _require_rasterio():
    try:
        import rasterio  # noqa: F401
        return rasterio
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "Geospatial I/O requires rasterio: pip install 'smartflood[geo]'."
        ) from exc


def read_raster(path: str, band: int = 1):
    """Return (array, profile). NoData is converted to NaN (float array)."""
    rasterio = _require_rasterio()
    with rasterio.open(path) as src:
        arr = src.read(band).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        return arr, src.profile


def write_raster(path: str, array: np.ndarray, profile: dict,
                 dtype: str = "float32", nodata=np.nan) -> None:
    rasterio = _require_rasterio()
    prof = dict(profile)
    prof.update(count=1, dtype=dtype, nodata=nodata)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(array.astype(dtype), 1)


def rasterize_polygon(geom, like_profile, value: int = 1) -> np.ndarray:
    """Burn a polygon (e.g. a gauge AOI) into a mask aligned with `like_profile`."""
    _require_rasterio()
    from rasterio.features import rasterize
    out_shape = (like_profile["height"], like_profile["width"])
    return rasterize([(geom, value)], out_shape=out_shape,
                     transform=like_profile["transform"], fill=0).astype(bool)
