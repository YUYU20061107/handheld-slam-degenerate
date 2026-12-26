"""Real-trajectory validation on TUM RGB-D fr3/long_office_household.

What is real: the ground-truth handheld trajectory (motion capture,
87.1 s, 21.9 m) from the TUM RGB-D benchmark [Sturm et al., IROS
2012], CC BY 4.0.  Only groundtruth.txt (592,911 bytes) was fetched,
from the Hugging Face mirror pablovela5620/glide-slam-example (a
verbatim copy; authoritative source is the TUM archive
rgbd_dataset_freiburg3_long_office_household.tgz).  SHA-256 of the
fetched file is recorded in results/real_data.json.

What is simulated: the odometry measurement noise.  We do not run a
front-end on the RGB-D stream.  Relative-pose measurements are
synthesised from the real trajectory with anisotropic noise:
along-track sigma is inflated in "corridor-like" segments, identified
by the eigenvalue ratio of a sliding window over the real trajectory
(locally near-1-D motion, ratio < 0.01, window 11 poses at 2 Hz).
This tests the estimation layer on real handheld motion geometry,
not the perception layer.  See manuscript section 4.2 for limits.
"""
import hashlib
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GT_PATH = os.path.join(HERE, "data", "tum_fr3_long_office_groundtruth.txt")
SIG_N = 0.01          # nominal odometry sigma (m), lateral + non-degenerate
SIG_YAW = 0.01        # heading sigma (rad)
RATIO_THRESH = 0.01   # trajectory-window eigenvalue ratio for "corridor-like"
WINDOW = 11           # poses at 2 Hz (~5 s)
MOTION_SIGMA = 0.03   # constant-velocity prior sigma (m)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def load_trajectory():
    d = np.loadtxt(GT_PATH)
    t, xyz, q = d[:, 0], d[:, 1:4], d[:, 4:8]
    idx = [0]
    for i in range(1, len(t)):
        if t[i] - t[idx[-1]] >= 0.5:      # downsample to ~2 Hz
            idx.append(i)
    idx = np.array(idx)
    qx, qy, qz, qw = q[idx].T
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy**2 + qz**2))
    gt = np.column_stack([xyz[idx, :2], yaw])
    meta = {
        "n_raw": int(len(d)),
        "duration_s": float(t[-1] - t[0]),
        "path_length_m": float(np.linalg.norm(np.diff(xyz[:, :2], axis=0),
                                               axis=1).sum()),
        "n_poses_2hz": int(len(gt)),
        "start_end_distance_m": float(np.linalg.norm(gt[-1, :2] - gt[0, :2])),
    }
    return gt, meta


def detect_corridor_like(gt):
    p, n = gt[:, :2], len(gt)
    ratios, dirs = np.zeros(n), np.zeros((n, 2))
    for i in range(n):
        s = p[max(0, i - WINDOW // 2): i + WINDOW // 2 + 1]
        vals, vecs = np.linalg.eigh(np.cov((s - s.mean(0)).T))
        ratios[i] = vals[0] / max(vals[1], 1e-12)
        dirs[i] = vecs[:, 1]
    return ratios < RATIO_THRESH, ratios, dirs


def run_once(gt, deg, dirs, seed, aware, sig_deg, *,
             detector_deg=None, detector_dirs=None, assumed_sigma=None,
             use_loop=True, init="gt_noise", motion_sigma=MOTION_SIGMA,
             direction_jitter_deg=0.0, label_flip_rate=0.0):
    """One replay. ``deg``/``dirs`` define the injected noise (truth);
    ``detector_deg``/``detector_dirs`` are what the estimator may use
    (default: the same arrays, i.e. the oracle setup of the headline
    numbers). The extra switches exist for oracle_gap.py, which strips
    one oracle at a time; defaults reproduce the original behaviour and
    RNG stream exactly. Measurement noise is drawn identically across
    switch settings (paired seeds); label flips / direction jitter use
    a separate RNG so they never perturb the measurements."""
    rng = np.random.default_rng(seed)
    n = len(gt)
    det_deg = deg if detector_deg is None else np.asarray(detector_deg)
    det_dirs = dirs if detector_dirs is None else np.asarray(detector_dirs,
                                                            dtype=float)
    if label_flip_rate > 0.0 or direction_jitter_deg > 0.0:
        aux = np.random.default_rng(seed + 999983)
        if label_flip_rate > 0.0:
            det_deg = det_deg ^ (aux.random(n) < label_flip_rate)
        if direction_jitter_deg > 0.0:
            ang = np.deg2rad(aux.normal(0, direction_jitter_deg, n))
            c, s = np.cos(ang), np.sin(ang)
            det_dirs = np.column_stack([
                c * det_dirs[:, 0] - s * det_dirs[:, 1],
                s * det_dirs[:, 0] + c * det_dirs[:, 1]])
    sd_assumed = sig_deg if assumed_sigma is None else assumed_sigma
    edges = []
    for i in range(n - 1):
        delta = gt[i + 1] - gt[i]
        delta[2] = wrap(delta[2])
        u = dirs[i]
        v = np.array([-u[1], u[0]])
        sd = sig_deg if (deg[i] and deg[i + 1]) else SIG_N
        meas = delta.copy()
        meas[:2] += u * rng.normal(0, sd) + v * rng.normal(0, SIG_N)
        meas[2] += rng.normal(0, SIG_YAW)
        edges.append((i, meas, sd, u))
    loop_meas = gt[-1] - gt[0]
    loop_meas[2] = wrap(loop_meas[2])
    loop_meas = loop_meas + rng.normal(0, [0.05, 0.05, 0.02])

    poses = gt + rng.normal(0, [0.03, 0.03, 0.01], gt.shape)
    poses[0] = gt[0]
    if init == "odometry":
        # Integrate the (noisy) measurements from the known start pose:
        # no ground-truth peeking, as a deployed system would initialise.
        poses = np.zeros_like(gt)
        poses[0] = gt[0]
        for i, meas, sd, u in edges:
            poses[i + 1] = poses[i] + meas
        poses[:, 2] = wrap(poses[:, 2])
    elif init != "gt_noise":
        raise ValueError(f"unknown init {init!r}")
    for _ in range(50):
        H = np.zeros((3 * n, 3 * n))
        g = np.zeros(3 * n)

        def add(idxs, Js, r, W):
            for a, Ja in zip(idxs, Js):
                g[3*a:3*a+3] += Ja.T @ W @ r
                for b, Jb in zip(idxs, Js):
                    H[3*a:3*a+3, 3*b:3*b+3] += Ja.T @ W @ Jb

        for i, meas, sd, u in edges:
            r = poses[i + 1] - poses[i] - meas
            r[2] = wrap(r[2])
            if aware and det_deg[i] and det_deg[i + 1]:
                du = det_dirs[i]
                R = np.column_stack([du, [-du[1], du[0]]])
                W2 = R @ np.diag([1 / sd_assumed**2, 1 / SIG_N**2]) @ R.T
            else:
                W2 = np.eye(2) / SIG_N**2
            W = np.zeros((3, 3))
            W[:2, :2] = W2
            W[2, 2] = 1 / SIG_YAW**2
            add([i, i + 1], [-np.eye(3), np.eye(3)], r, W)
        if use_loop:
            r = poses[-1] - poses[0] - loop_meas
            r[2] = wrap(r[2])
            add([0, n - 1], [-np.eye(3), np.eye(3)], r,
                np.diag([1 / 0.05**2, 1 / 0.05**2, 1 / 0.02**2]))
        if aware:
            Wm = np.diag([1 / motion_sigma**2, 1 / motion_sigma**2, 0.0])
            for i in range(1, n - 1):
                if det_deg[i]:
                    r = (poses[i + 1] - poses[i]) - (poses[i] - poses[i - 1])
                    add([i - 1, i, i + 1],
                        [np.eye(3), -2 * np.eye(3), np.eye(3)], r, Wm)
        H[:3, :3] += np.eye(3) * 1e6
        dx = np.linalg.solve(H + np.eye(3 * n) * 1e-9, -g)
        poses += dx.reshape(n, 3)
        poses[:, 2] = wrap(poses[:, 2])
        if np.max(np.abs(dx)) < 1e-10:
            break
    err = np.linalg.norm(poses[:, :2] - gt[:, :2], axis=1)
    rel = (poses[1:, :2] - poses[:-1, :2]) - (gt[1:, :2] - gt[:-1, :2])
    return (float(np.sqrt(np.mean(err**2))),
            float(np.sqrt(np.mean(np.sum(rel**2, axis=1)))),
            float(err.max()))


def main(n_seeds=20):
    gt, meta = load_trajectory()
    deg, ratios, dirs = detect_corridor_like(gt)
    sha = hashlib.sha256(open(GT_PATH, "rb").read()).hexdigest()
    out = {
        "dataset": "TUM RGB-D freiburg3_long_office_household (fr3/office)",
        "source": "groundtruth.txt via HF mirror pablovela5620/glide-slam-example; "
                  "authoritative: cvg.cit.tum.de rgbd_dataset_freiburg3_long_office_household.tgz",
        "license": "CC BY 4.0 (TUM Computer Vision Group)",
        "groundtruth_sha256": sha,
        "trajectory": meta,
        "detector": {"window_poses": WINDOW, "ratio_thresh": RATIO_THRESH,
                     "n_degenerate": int(deg.sum()),
                     "frac_degenerate": float(deg.mean()),
                     "ratio_median": float(np.median(ratios))},
        "noise_model": {"sigma_nominal_m": SIG_N, "sigma_yaw_rad": SIG_YAW,
                        "motion_prior_sigma_m": MOTION_SIGMA,
                        "note": "odometry noise simulated; trajectory real"},
        "seeds": n_seeds,
        "sweep": {},
    }
    for sig_deg in (0.05, 0.08, 0.12):
        row = {}
        for name, aware in (("baseline", False), ("aware", True)):
            res = np.array([run_once(gt, deg, dirs, 1000 + s, aware, sig_deg)
                            for s in range(n_seeds)])
            row[name] = {k: {"mean": float(res[:, j].mean()),
                             "std": float(res[:, j].std())}
                         for j, k in enumerate(("ate", "rpe", "max_err"))}
        out["sweep"][f"sigma_deg_{sig_deg}"] = row
        print(sig_deg, {k: round(v["ate"]["mean"], 4) for k, v in row.items()})
    path = os.path.join(HERE, "results", "real_data.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", path)


if __name__ == "__main__":
    main()
