"""Synthetic degenerate-scene handheld SLAM.

Scene: a long corridor (weak texture / repeated structure in the middle
segment) traversed by a handheld device.  In the degenerate segment the
local point distribution is nearly 1-D (two parallel walls), so scan
matching cannot constrain along-corridor translation: relative-pose
measurements there carry large along-track noise.

Method:
  1. Degeneracy detection from the eigen-structure of the local point
     covariance (small eigenvalue ratio -> degenerate direction = the
     eigenvector of the largest eigenvalue for a corridor-like spread,
     i.e. motion along it is weakly observable).
  2. Pose-graph optimisation (hand-written Gauss-Newton) where
     degenerate edges are down-weighted along the degenerate direction
     and a constant-velocity motion prior fills the unobservable DOF.
Baseline: same graph, uniform weights, no motion prior.
"""
import numpy as np

RNG_SEED = 20261226


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def generate_scene(n_poses=60, seed=RNG_SEED):
    """Ground-truth trajectory + per-pose local point clouds.

    Corridor along +x from 0 to 24 m.  Degenerate segment x in [9, 16]:
    points only on two parallel walls (y=+-2), uniformly spaced
    (repeated structure, no along-track features).  Elsewhere points are
    scattered in 2-D (rich texture).
    """
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, 24.0, n_poses)
    ys = 0.3 * np.sin(xs / 24.0 * 2 * np.pi)
    thetas = np.arctan2(np.gradient(ys, xs), 1.0)
    gt = np.column_stack([xs, ys, thetas])
    clouds, degenerate_gt = [], []
    for x, y, th in gt:
        deg = 9.0 <= x <= 16.0
        degenerate_gt.append(deg)
        if deg:
            t = rng.uniform(-3, 3, 60)
            pts = np.column_stack([t, np.where(rng.random(60) < 0.5, -0.8, 0.8)])
            pts += rng.normal(0, 0.02, pts.shape)
        else:
            pts = rng.uniform([-3, -2.5], [3, 2.5], (80, 2))
        clouds.append(pts)
    return gt, clouds, np.array(degenerate_gt)


def detect_degeneracy(clouds, ratio_thresh=0.35):
    """Eigenvalue-ratio test on local point covariance.

    Returns (is_degenerate, ratio, degenerate_direction) per pose.
    A corridor cloud has one dominant eigenvalue; ratio = lmin/lmax
    collapses and the dominant eigenvector is the unobservable
    along-corridor direction.
    """
    flags, ratios, dirs = [], [], []
    for pts in clouds:
        c = np.cov((pts - pts.mean(0)).T)
        vals, vecs = np.linalg.eigh(c)
        ratio = float(vals[0] / max(vals[1], 1e-12))
        flags.append(ratio < ratio_thresh)
        ratios.append(ratio)
        dirs.append(vecs[:, 1])  # dominant spread direction
    return np.array(flags), np.array(ratios), np.array(dirs)


def build_edges(gt, degenerate, seed=RNG_SEED + 1):
    """Odometry edges between consecutive poses with anisotropic noise.

    In degenerate segments the along-track (x) component of the
    relative measurement gets sigma=0.35 m (scan matching slides along
    the corridor); elsewhere sigma=0.02 m.  Lateral/heading noise small.
    """
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(len(gt) - 1):
        d = gt[i + 1] - gt[i]
        d[2] = wrap(d[2])
        sx = 0.35 if (degenerate[i] and degenerate[i + 1]) else 0.02
        meas = d + rng.normal(0, [sx, 0.02, 0.01])
        edges.append((i, i + 1, meas, sx))
    # one loop-closure edge (end revisits start area feature) with
    # moderate noise, present for both methods
    d = gt[-1] - gt[0]
    d[2] = wrap(d[2])
    edges.append((0, len(gt) - 1, d + rng.normal(0, [0.05, 0.05, 0.02]), 0.05))
    return edges


def _residual(xi, xj, meas):
    d = xj - xi
    d[2] = wrap(d[2])
    r = d - meas
    r[2] = wrap(r[2])
    return r


def optimize_pose_graph(init, edges, degenerate=None, aware=False,
                        iters=60, motion_sigma=0.05, use_weighting=True,
                        use_prior=True, assumed_sigma=None):
    """Gauss-Newton on poses (x, y, theta); pose 0 anchored.

    aware=True: degenerate odometry edges get information scaled by
    (0.02/sigma_along)^2 on the along-track component, and a
    constant-velocity prior (x_{i+1}-x_i ~= x_i-x_{i-1}) is added on
    degenerate triples to constrain the unobservable DOF.
    """
    poses = init.copy()
    n = len(poses)
    for _ in range(iters):
        H = np.zeros((3 * n, 3 * n))
        g = np.zeros(3 * n)
        def add(i, j, r, J_i, J_j, W):
            for a, Ja in ((i, J_i), (j, J_j)):
                g[3*a:3*a+3] += Ja.T @ W @ r
                for b, Jb in ((i, J_i), (j, J_j)):
                    H[3*a:3*a+3, 3*b:3*b+3] += Ja.T @ W @ Jb
        for (i, j, meas, sx) in edges:
            r = _residual(poses[i], poses[j], meas)
            deg_edge = (degenerate[i] and degenerate[i + 1]) if degenerate is not None else sx > 0.1
            if aware and use_weighting and deg_edge:
                s_use = sx if assumed_sigma is None else assumed_sigma
                W = np.diag([1.0 / s_use**2, 1.0 / 0.02**2, 1.0 / 0.01**2])
            else:
                W = np.diag([1.0 / 0.02**2, 1.0 / 0.02**2, 1.0 / 0.01**2])
            add(i, j, r, -np.eye(3), np.eye(3), W)
        if aware and use_prior and degenerate is not None:
            Wm = np.diag([1.0 / motion_sigma**2, 0.0, 0.0])
            for i in range(1, n - 1):
                if degenerate[i]:
                    r = (poses[i + 1] - poses[i]) - (poses[i] - poses[i - 1])
                    # second-difference Jacobians via two add() calls is
                    # awkward; assemble directly
                    idx = [i - 1, i, i + 1]
                    Js = [np.eye(3), -2 * np.eye(3), np.eye(3)]
                    for a, Ja in zip(idx, Js):
                        g[3*a:3*a+3] += Ja.T @ Wm @ r
                        for b, Jb in zip(idx, Js):
                            H[3*a:3*a+3, 3*b:3*b+3] += Ja.T @ Wm @ Jb
        # anchor pose 0
        H[:3, :3] += np.eye(3) * 1e6
        try:
            dx = np.linalg.solve(H + np.eye(3 * n) * 1e-9, -g)
        except np.linalg.LinAlgError:
            dx = np.linalg.lstsq(H, -g, rcond=None)[0]
        poses += dx.reshape(n, 3)
        poses[:, 2] = wrap(poses[:, 2])
        if np.max(np.abs(dx)) < 1e-10:
            break
    return poses


def ate_rpe(est, gt):
    """Absolute trajectory error (RMSE, m) and relative pose error."""
    err = np.linalg.norm(est[:, :2] - gt[:, :2], axis=1)
    ate = float(np.sqrt(np.mean(err**2)))
    rel_e = (est[1:, :2] - est[:-1, :2]) - (gt[1:, :2] - gt[:-1, :2])
    rpe = float(np.sqrt(np.mean(np.sum(rel_e**2, axis=1))))
    return ate, rpe, float(err.max())


def map_consistency(est, gt):
    """Mean wall-distance error proxy: lateral offset from GT path."""
    return float(np.mean(np.abs(est[:, 1] - gt[:, 1])))


def run_experiment(seed=RNG_SEED):
    gt, clouds, deg_gt = generate_scene(seed=seed)
    deg_det, ratios, _ = detect_degeneracy(clouds)
    edges = build_edges(gt, deg_gt, seed=seed + 1)
    init = gt + np.random.default_rng(seed + 2).normal(
        0, [0.05, 0.05, 0.02], gt.shape)
    init[0] = gt[0]
    base = optimize_pose_graph(init, edges, aware=False)
    ours = optimize_pose_graph(init, edges, degenerate=deg_det, aware=True)
    det_acc = float(np.mean(deg_det == deg_gt))
    return {
        "seed": seed,
        "detection_accuracy": det_acc,
        "n_degenerate_gt": int(deg_gt.sum()),
        "n_degenerate_det": int(deg_det.sum()),
        "ratio_degenerate_mean": float(ratios[deg_gt].mean()),
        "ratio_normal_mean": float(ratios[~deg_gt].mean()),
        "baseline": dict(zip(["ate", "rpe", "max_err"], ate_rpe(base, gt)),
                         map_consistency=map_consistency(base, gt)),
        "aware": dict(zip(["ate", "rpe", "max_err"], ate_rpe(ours, gt)),
                      map_consistency=map_consistency(ours, gt)),
    }
