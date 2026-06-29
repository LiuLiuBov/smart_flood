"""SMART_FLOOD WP2 / SW1 prototype.

A label-free, transparent methodology for establishing Inundation Area to River
Stage Relationships (IARSR) from a single-date DTM and Sentinel-1/-2 time series.

Subpackages / modules
---------------------
- water_s1   : Sentinel-1 SAR water extraction (Otsu, split-based thresholding)
- water_s2   : Sentinel-2 spectral water indices and sub-pixel water fraction
- confidence : per-pixel confidence (ensemble agreement, class ambiguity)
- hand       : Height Above Nearest Drainage + stage -> extent
- iarsr      : inundation area <-> water level rating curves
- fwdet      : floodwater surface elevation / depth from extent + DEM
- pipeline   : orchestration of the first-iteration SW1 workflow
"""

from .config import SW1Config

__all__ = ["SW1Config", "__version__"]
__version__ = "0.1.0"
