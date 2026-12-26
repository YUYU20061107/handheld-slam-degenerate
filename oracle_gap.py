"""Oracle-gap audit of the TUM real-trajectory replay (real_data.py).

The headline real-trajectory numbers still hand the estimator four
oracles a deployed handheld system would not have:

1. Detector = truth. The same centred-window labels/directions that
   define where degenerate noise is injected also gate the weighting
   and the motion prior, so detection is perfect by construction and
   uses future poses (centred 11-pose window over ground truth).
2. Assumed sigma = true sigma_deg.
3. A start-end loop edge measured from ground truth.
4. Initialisation at ground truth + 3 cm noise.

This script strips one oracle at a time (paired seeds: identical
measurement noise in every condition) at sigma_deg = 0.08 m, 20 seeds,
plus two combined "deployable" settings. It also reports how well a
causal (past-only) detector agrees with the centred labels, and the
true second-difference scale of the real trajectory against the
motion-prior sigma, so the prior's realism is a number, not a claim.

Writes results/oracle_gap.json. Local only; see manuscript 4.3.
"""
import json
import os

import numpy as np

import real_data as R

HERE = os.path.dirname(os.path.abspath(__file__))
SIG_DEG = 0.08
N_SEEDS = 20


def causal_detector(gt):
    """Past-only version of detect_corridor_like: window is the last
    WINDOW poses including current, as an online system would see."""
    p, n = gt[:, :2], len(gt)
    ratios, dirs = np.ones(n), np.tile([1.0, 0.0], (n, 1))
    for i in range(n):
        s = p[max(0, i - R.WINDOW + 1): i + 1]
        if len(s) < 3:
            continue
        vals, vecs = np.linalg.eigh(np.cov((s - s.mean(0)).T))
        ratios[i] = vals[0] / max(vals[1], 1e-12)
        dirs[i] = vecs[:, 1]
    return ratios < R.RATIO_THRESH, ratios, dirs


def detector_agreement(truth, det, truth_dirs, det_dirs):
    tp = int((truth & det).sum())
    fp = int((~truth & det).sum())
    fn = int((truth & ~det).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    both = truth & det
    cosang = np.abs(np.sum(truth_dirs[both] * det_dirs[both], axis=1))
    ang = np.rad2deg(np.arccos(np.clip(cosang, 0, 1)))
    return {
        "n_flagged": int(det.sum()),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-12),
        "direction_err_deg_median_on_tp": float(np.median(ang)),
        "direction_err_deg_p90_on_tp": float(np.percentile(ang, 90)),
    }


def main():
    gt, meta = R.load_trajectory()
    deg, _, dirs = R.detect_corridor_like(gt)
    cdeg, _, cdirs = causal_detector(gt)

    # True constant-velocity violation scale of the real trajectory.
    second = gt[2:, :2] - 2 * gt[1:-1, :2] + gt[:-2, :2]
    sd_all = float(np.sqrt(np.mean(np.sum(second**2, axis=1))))
    sd_deg = float(np.sqrt(np.mean(
        np.sum(second[deg[1:-1]]**2, axis=1))))

    causal = dict(detector_deg=cdeg, detector_dirs=cdirs)
    # Smoothing lag correction: a back-end that re-optimises after a
    # half-window delay can shift causal flags back by WINDOW//2 poses.
    # Note this nearly recovers the centred labels by construction --
    # the causal window ending at i is the centred window at i-5 -- so
    # it bounds the lag artefact of a trajectory-shape detector, it is
    # not evidence about a scene-based detector.
    lag = R.WINDOW // 2
    sdeg = np.zeros_like(cdeg)
    sdeg[:-lag] = cdeg[lag:]
    sdirs = np.roll(cdirs, -lag, axis=0)
    # False-positive stress: looser causal threshold flags 84/174 poses.
    _, cratios, _ = causal_detector(gt)
    loose = dict(detector_deg=cratios < 0.03, detector_dirs=cdirs)
    conditions = {
        # (aware, kwargs)
        "baseline_oracle_setup": (False, {}),
        "aware_oracle": (True, {}),
        "aware_causal_detector": (True, dict(causal)),
        "aware_causal_lag_corrected": (
            True, dict(detector_deg=sdeg, detector_dirs=sdirs)),
        "aware_causal_loose_thresh_0.03": (True, dict(loose)),
        "aware_label_flip_5pct": (True, dict(label_flip_rate=0.05)),
        "aware_label_flip_10pct": (True, dict(label_flip_rate=0.10)),
        "aware_label_flip_20pct": (True, dict(label_flip_rate=0.20)),
        "aware_label_flip_30pct": (True, dict(label_flip_rate=0.30)),
        "aware_direction_jitter_15deg": (
            True, dict(direction_jitter_deg=15.0)),
        "aware_assumed_sigma_half_0.04": (True, dict(assumed_sigma=0.04)),
        "aware_assumed_sigma_double_0.16": (True, dict(assumed_sigma=0.16)),
        "aware_motion_prior_tight_0.01": (True, dict(motion_sigma=0.01)),
        "aware_motion_prior_0.05": (True, dict(motion_sigma=0.05)),
        "aware_motion_prior_loose_0.10": (True, dict(motion_sigma=0.10)),
        "aware_no_loop": (True, dict(use_loop=False)),
        "baseline_no_loop": (False, dict(use_loop=False)),
        "aware_odometry_init": (True, dict(init="odometry")),
        "baseline_odometry_init": (False, dict(init="odometry")),
        # Deployable stack: causal detector, generous assumed sigma
        # (Section 4.1: over-estimating is nearly free), odometry init.
        "aware_combined_deployable": (
            True, dict(causal, assumed_sigma=0.16, init="odometry")),
        "aware_combined_no_loop": (
            True, dict(causal, assumed_sigma=0.16, init="odometry",
                       use_loop=False)),
        "baseline_combined_no_loop": (
            False, dict(init="odometry", use_loop=False)),
    }

    out = {
        "sigma_deg_m": SIG_DEG,
        "seeds": N_SEEDS,
        "paired_seeds": "1000..1019, identical measurement noise per "
                        "condition",
        "causal_detector_vs_centred_truth": detector_agreement(
            deg, cdeg, dirs, cdirs),
        "causal_lag_corrected_vs_centred_truth": detector_agreement(
            deg, sdeg, dirs, sdirs),
        "trajectory_second_difference_rms_m": {
            "all_poses": sd_all,
            "degenerate_poses": sd_deg,
            "per_axis_sigma_degenerate_m": sd_deg / np.sqrt(2),
            "motion_prior_sigma_m": R.MOTION_SIGMA,
        },
        "conditions": {},
    }
    for name, (aware, kw) in conditions.items():
        res = np.array([R.run_once(gt, deg, dirs, 1000 + s, aware,
                                   SIG_DEG, **kw)
                        for s in range(N_SEEDS)])
        out["conditions"][name] = {
            k: {"mean": float(res[:, j].mean()),
                "std": float(res[:, j].std())}
            for j, k in enumerate(("ate", "rpe", "max_err"))}
        c = out["conditions"][name]
        print(f"{name:38s} ATE {c['ate']['mean']:.3f} +- "
              f"{c['ate']['std']:.3f}  RPE {c['rpe']['mean']:.3f}  "
              f"max {c['max_err']['mean']:.3f}")

    print("causal detector:", out["causal_detector_vs_centred_truth"])
    print("second-diff RMS all/deg:", round(sd_all, 4), round(sd_deg, 4),
          "prior sigma", R.MOTION_SIGMA)
    path = os.path.join(HERE, "results", "oracle_gap.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
