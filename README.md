# SMART_FLOOD — WP2 / SW1 prototype (T2.2)

Prototype codebase for the **first development iteration of T2.2**: a data-driven
methodology for **SW1**, the *water-level detection* geoprocessing tool.

SW1 establishes, per river reach, an **Inundation Area ↔ River Stage Relationship
(IARSR)** by combining a single-date **DTM** with a time series of **Sentinel-1**
and **Sentinel-2** imagery, and reads a water level off that relationship for each
classified inundation extent — together with a per-pixel **confidence** layer that
separates easy-to-classify from complicated cases.

The accompanying literature study lives in `docs/` (`literature_survey_T2.2.md`
and the LaTeX research report `T2.2_research.tex`).

## Pipeline (first iteration)

```
                 ┌─────────────────────────┐
 Sentinel-1 ───► │ water_s1: Otsu /        │
 (VV/VH, dB)     │ split-based threshold   │──┐
                 └─────────────────────────┘  │   ┌────────────────────┐
                 ┌─────────────────────────┐  ├──►│ confidence:        │──► water mask
 Sentinel-2 ───► │ water_s2: NDWI/MNDWI/   │──┘   │ ensemble agreement │    + confidence
 (G,NIR,SWIR)    │ AWEI + water fraction   │      │ + class ambiguity  │
                 └─────────────────────────┘      └────────────────────┘
                                                            │
 DTM (VHR) ─────► hand: HAND + synthetic ───► iarsr: A(h) ──┤  area ──► level
                  stage→extent              rating curve    │  (per gauge polygon)
                                                            ▼
 DTM + extent ─► fwdet: nearest-boundary WSE & depth ──► validation vs gauges
```

The mapping to the T2.2 subtasks (a–e):

| Subtask | Module |
|---|---|
| (a) water-level change modelling from DTM | `hand.py`, `iarsr.py` |
| (b) compare DTM model vs. satellite extents | `pipeline.py`, `water_s1.py`, `water_s2.py` |
| (c) improve classification if necessary | `water_s2.py` (water fraction / sub-pixel), `confidence.py` |
| (d) analyse low-accuracy areas | `confidence.py` (class-ambiguity / ensemble likelihood) |
| (e) establish IARSR per area | `iarsr.py`, `fwdet.py` |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
# optional, for real HAND computation from a DEM:
pip install pysheds
```

The numeric core (`iarsr`, `water_s2`, `confidence`, `fwdet`) depends only on
`numpy`/`scipy`/`scikit-image` and runs without any GIS stack — see `tests/`.
`io_utils` and `hand` use `rasterio`/`pysheds` when geospatial data is involved.

## Quick start (synthetic, no data needed)

```bash
python -m smartflood.demo
pytest -q
```

## Status

This is a **methodology prototype**, not the production tool (that is T2.3).
Algorithms are intentionally transparent and label-free so they can be the
Agile baseline that later iterations improve where accuracy is insufficient.
</content>
