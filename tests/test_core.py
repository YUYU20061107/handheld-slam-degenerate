import sys
sys.path.insert(0, ".")
import numpy as np
from slam_degenerate import (generate_scene, detect_degeneracy,
                             run_experiment, ate_rpe)

def test_scene_shapes():
    gt, clouds, deg = generate_scene()
    assert gt.shape == (60, 3) and len(clouds) == 60
    assert 10 <= deg.sum() <= 25

def test_detection_separates():
    gt, clouds, deg = generate_scene()
    det, ratios, dirs = detect_degeneracy(clouds)
    assert ratios[deg].mean() < ratios[~deg].mean()
    assert (det == deg).mean() > 0.85
    assert np.allclose(np.linalg.norm(dirs, axis=1), 1.0)

def test_aware_beats_baseline():
    r = run_experiment()
    assert r["aware"]["ate"] < r["baseline"]["ate"]

def test_oracle_switches():
    # real_data.run_once defaults are the oracle setup; the switches
    # used by oracle_gap.py must actually change the estimator, and
    # odometry init must land on the same optimum (linear residuals).
    import real_data as R
    gt, _ = R.load_trajectory()
    deg, _, dirs = R.detect_corridor_like(gt)
    ref = R.run_once(gt, deg, dirs, 1000, True, 0.08)
    odom = R.run_once(gt, deg, dirs, 1000, True, 0.08, init="odometry")
    assert abs(ref[0] - odom[0]) < 1e-6
    flipped = R.run_once(gt, deg, dirs, 1000, True, 0.08,
                         detector_deg=~deg)
    assert abs(flipped[0] - ref[0]) > 0.01
    noloop = R.run_once(gt, deg, dirs, 1000, True, 0.08, use_loop=False)
    assert abs(noloop[0] - ref[0]) > 0.001

def test_ate_zero_for_gt():
    gt, _, _ = generate_scene()
    ate, rpe, mx = ate_rpe(gt, gt)
    assert ate == 0.0 and rpe == 0.0 and mx == 0.0

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
