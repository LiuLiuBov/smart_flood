"""Tests for the S1/S2 water classifiers and confidence layer."""
import numpy as np

from smartflood import synthetic as syn
from smartflood import confidence as conf
from smartflood import water_s1, water_s2


def _truth():
    dem = syn.valley_dem()
    hand = syn.hand_from_valley(dem)
    return syn.flood_to_stage(hand, 2.0)


def test_s1_otsu_separates_water():
    wmask = _truth()
    s1 = syn.synth_s1(wmask, seed=3)
    pred, thr = water_s1.otsu_water(s1)
    iou = (pred & wmask).sum() / (pred | wmask).sum()
    assert iou > 0.9


def test_s1_split_threshold_runs_and_agrees():
    wmask = _truth()
    s1 = syn.synth_s1(wmask, seed=4)
    pred, thr = water_s1.split_threshold(s1, tiles=6)
    iou = (pred & wmask).sum() / (pred | wmask).sum()
    assert iou > 0.85


def test_s2_mndwi_water_and_fraction():
    wmask = _truth()
    bands = syn.synth_s2(wmask, seed=2)
    idx = water_s2.compute_index("MNDWI", bands)
    pred, thr = water_s2.water_mask(idx)
    iou = (pred & wmask).sum() / (pred | wmask).sum()
    assert iou > 0.9
    frac = water_s2.water_fraction(idx, thr)
    assert np.nanmin(frac) >= 0.0 and np.nanmax(frac) <= 1.0


def test_confidence_high_where_classifiers_agree():
    wmask = _truth()
    m1, _ = water_s1.otsu_water(syn.synth_s1(wmask, seed=1))
    m2, t = water_s2.water_mask(water_s2.compute_index("MNDWI", syn.synth_s2(wmask, seed=2)))
    frac = water_s2.water_fraction(
        water_s2.compute_index("MNDWI", syn.synth_s2(wmask, seed=2)), t)
    c = conf.combine([m1, m2], fraction=frac)
    assert 0.0 <= np.nanmin(c) and np.nanmax(c) <= 1.0
    # confident core of the water body should exceed the ambiguous mean
    assert np.nanmean(c) > 0.5
