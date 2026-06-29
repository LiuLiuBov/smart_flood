"""Tests for the rating-curve core (pure NumPy, no GIS stack)."""
import numpy as np

from smartflood import synthetic as syn
from smartflood.config import SW1Config
from smartflood.iarsr import build_rating_curve, estimate_level_from_extent
from smartflood.pipeline import build_reach_model, run_timeseries


def test_rating_curve_monotonic_and_invertible():
    dem = syn.valley_dem()
    hand = syn.hand_from_valley(dem)
    curve = build_rating_curve(hand, pixel_area_m2=100.0, is_stage=True)

    # area must be non-decreasing in level
    assert np.all(np.diff(curve.areas) >= -1e-6)

    # forward then inverse recovers the level to within a plateau width of the
    # step-function A(h) (a few vertical samples)
    for level in (0.5, 1.5, 3.0):
        area = curve.level_to_area(level)
        assert abs(curve.area_to_level(area) - level) <= 0.25


def test_estimate_level_from_known_extent():
    dem = syn.valley_dem()
    hand = syn.hand_from_valley(dem)
    curve = build_rating_curve(hand, pixel_area_m2=100.0, is_stage=True)

    true_stage = 2.0
    wmask = syn.flood_to_stage(hand, true_stage)
    out = estimate_level_from_extent(wmask, curve, pixel_area_m2=100.0)
    assert abs(out["water_level_m"] - true_stage) < 0.1


def test_pipeline_recovers_levels_from_noisy_imagery():
    cfg = SW1Config(pixel_size_m=10.0)
    dem = syn.valley_dem(pixel=cfg.pixel_size_m)
    hand = syn.hand_from_valley(dem)
    model = build_reach_model(dem, cfg, hand=hand)

    stages = [1.0, 2.5]
    acqs = [{
        "date": f"T{i}",
        "s1_db": syn.synth_s1(syn.flood_to_stage(hand, s), seed=i),
        "s2_bands": syn.synth_s2(syn.flood_to_stage(hand, s), seed=i + 5),
    } for i, s in enumerate(stages)]

    records = run_timeseries(model, acqs)
    for s, r in zip(stages, records):
        assert abs(r["level_iarsr_m"] - s) < 0.45     # noisy imagery tolerance
        assert 0.0 <= r["mean_confidence"] <= 1.0


def test_fwdet_constant_wse_on_flat_pool():
    # a flat pool inside a bowl -> FwDET WSE should equal the rim elevation
    from smartflood.fwdet import floodwater_depth
    dem = np.zeros((50, 50))
    yy, xx = np.mgrid[0:50, 0:50]
    dem = ((yy - 25) ** 2 + (xx - 25) ** 2) ** 0.5 * 0.1   # cone
    extent = dem <= 1.0                                    # fill to elevation ~1
    depth, wse = floodwater_depth(extent, dem)
    rim = wse[extent]
    assert np.nanstd(rim) < 0.1                            # near-constant WSE
    assert np.nanmax(depth[extent]) <= 1.05
