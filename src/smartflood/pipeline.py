"""SW1 first-iteration orchestration.

Ties the modules together for a single area of interest (one gauge polygon /
reach). Inputs are in-memory arrays so the pipeline is testable without a GIS
stack; the geospatial wiring (reading rasters, burning gauge polygons) lives in
`io_utils` and is the caller's responsibility.

Workflow (maps to T2.2 a-e):
  1. (a) build the IARSR rating curve from the DTM (HAND stage or absolute).
  2. (b) classify water from S1 and/or S2 for each acquisition.
  3. (c/d) fuse classifiers into a confidence layer; flag hard cases.
  4. (e) read a water level off the rating curve from the classified area, and
        independently from FwDET boundary elevations; report both + agreement.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import confidence as conf
from . import fwdet, water_s1, water_s2
from .config import SW1Config
from .iarsr import RatingCurve, build_rating_curve, estimate_level_from_extent


@dataclass
class ReachModel:
    """Per-reach SW1 model: the rating curve plus the terrain it came from."""
    curve: RatingCurve
    dem: np.ndarray
    hand: np.ndarray | None
    aoi: np.ndarray | None
    cfg: SW1Config


def build_reach_model(dem: np.ndarray, cfg: SW1Config,
                      hand: np.ndarray | None = None,
                      aoi: np.ndarray | None = None,
                      datum_offset: float = 0.0) -> ReachModel:
    """T2.2(a)+(e): construct the IARSR rating curve for one reach."""
    use_hand = cfg.iarsr.use_hand and hand is not None
    source = hand if use_hand else dem
    curve = build_rating_curve(
        source, pixel_area_m2=cfg.pixel_area_m2,
        level_step=cfg.iarsr.level_step, level_pad=cfg.iarsr.level_pad,
        min_cells=cfg.iarsr.min_cells, is_stage=use_hand, valid=aoi,
        datum_offset=datum_offset,
    )
    return ReachModel(curve=curve, dem=dem, hand=hand, aoi=aoi, cfg=cfg)


def classify_water(cfg: SW1Config,
                   s1_db: np.ndarray | None = None,
                   s2_bands: dict[str, np.ndarray] | None = None,
                   valid: np.ndarray | None = None) -> dict:
    """T2.2(b)+(c)+(d): classify water and produce a confidence layer."""
    masks: list[np.ndarray] = []
    fraction = None
    details: dict = {}

    if s1_db is not None:
        m_otsu, t_otsu = water_s1.otsu_water(
            s1_db, water_is_low=cfg.s1.water_is_low,
            smooth_sigma=cfg.s1.smooth_sigma, valid=valid)
        m_split, t_split = water_s1.split_threshold(
            s1_db, tiles=cfg.s1.split_tiles, min_bimodality=cfg.s1.min_bimodality,
            water_is_low=cfg.s1.water_is_low, valid=valid)
        masks += [m_otsu, m_split]
        details["s1_thresholds"] = {"otsu": t_otsu, "split": t_split}

    if s2_bands is not None:
        idx = water_s2.compute_index(cfg.s2.index, s2_bands)
        m_s2, t_s2 = water_s2.water_mask(idx, threshold=cfg.s2.threshold, valid=valid)
        masks.append(m_s2)
        details["s2_threshold"] = t_s2
        if cfg.s2.fraction:
            fraction = water_s2.water_fraction(idx, t_s2)

    if not masks:
        raise ValueError("Provide at least one of s1_db / s2_bands.")

    # majority-vote water mask + confidence
    vote = np.mean(np.stack([m.astype(float) for m in masks], 0), axis=0)
    water = vote >= 0.5
    if valid is not None:
        water &= valid
    confidence = conf.combine(masks, fraction=fraction)
    return {
        "water_mask": water,
        "confidence": confidence,
        "hard_cases": conf.hard_cases(confidence),
        "fraction": fraction,
        "n_classifiers": len(masks),
        **details,
    }


def estimate_water_level(model: ReachModel, water_mask: np.ndarray) -> dict:
    """T2.2(e): water level from (1) the IARSR curve and (2) FwDET boundaries."""
    cfg = model.cfg
    aoi = model.aoi
    mask = water_mask & aoi if aoi is not None else water_mask

    rc = estimate_level_from_extent(mask, model.curve, cfg.pixel_area_m2, valid=aoi)
    wse_fwdet = fwdet.reach_water_level(mask, model.dem)

    out = {
        "inundated_area_m2": rc["inundated_area_m2"],
        "level_iarsr_m": rc["water_level_m"],
        "level_fwdet_m": wse_fwdet,
    }
    if np.isfinite(wse_fwdet) and np.isfinite(rc["water_level_m"]):
        out["agreement_m"] = abs(wse_fwdet - rc["water_level_m"])
    return out


def run_timeseries(model: ReachModel, acquisitions: list[dict]) -> list[dict]:
    """Process a list of acquisitions.

    Each item: {'date': ..., 's1_db': arr|None, 's2_bands': dict|None}.
    Returns one record per acquisition with area, levels and mean confidence.
    """
    records = []
    for acq in acquisitions:
        cls = classify_water(model.cfg, s1_db=acq.get("s1_db"),
                             s2_bands=acq.get("s2_bands"), valid=model.aoi)
        est = estimate_water_level(model, cls["water_mask"])
        finite_conf = cls["confidence"][np.isfinite(cls["confidence"])]
        records.append({
            "date": acq.get("date"),
            **est,
            "mean_confidence": float(finite_conf.mean()) if finite_conf.size else float("nan"),
            "n_classifiers": cls["n_classifiers"],
        })
    return records
