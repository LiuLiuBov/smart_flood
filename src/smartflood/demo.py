"""End-to-end demo on synthetic data: `python -m smartflood.demo`.

Builds a synthetic valley, an IARSR curve from its HAND, then floods it to a set
of *known* stages, classifies the (noisy) synthetic S1+S2, and checks that SW1
recovers the water level from the classified inundation area.
"""
from __future__ import annotations

import numpy as np

from .config import SW1Config
from .pipeline import build_reach_model, run_timeseries
from . import synthetic as syn


def main() -> None:
    cfg = SW1Config(pixel_size_m=10.0)
    dem = syn.valley_dem(pixel=cfg.pixel_size_m)
    hand = syn.hand_from_valley(dem)

    model = build_reach_model(dem, cfg, hand=hand)
    print(f"IARSR curve: {model.curve.levels.size} samples, "
          f"stage {model.curve.levels[0]:.2f}-{model.curve.levels[-1]:.2f} m, "
          f"area up to {model.curve.areas[-1]/1e6:.2f} km^2\n")

    true_stages = [0.5, 1.0, 2.0, 3.5]
    acqs = []
    for i, s in enumerate(true_stages):
        wmask = syn.flood_to_stage(hand, s)
        acqs.append({
            "date": f"T{i}", "true_stage": s,
            "s1_db": syn.synth_s1(wmask, seed=i),
            "s2_bands": syn.synth_s2(wmask, seed=i + 10),
        })

    records = run_timeseries(model, acqs)
    print(f"{'date':>5} {'true':>6} {'IARSR':>7} {'FwDET':>7} {'err':>6} {'conf':>6}")
    for acq, r in zip(acqs, records):
        err = r["level_iarsr_m"] - acq["true_stage"]
        print(f"{r['date']:>5} {acq['true_stage']:6.2f} {r['level_iarsr_m']:7.2f} "
              f"{r['level_fwdet_m']:7.2f} {err:+6.2f} {r['mean_confidence']:6.2f}")

    errs = np.array([r["level_iarsr_m"] - a["true_stage"]
                     for a, r in zip(acqs, records)])
    print(f"\nIARSR stage RMSE on synthetic data: {np.sqrt((errs**2).mean()):.3f} m")


if __name__ == "__main__":
    main()
