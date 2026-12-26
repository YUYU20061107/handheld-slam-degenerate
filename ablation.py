#!/usr/bin/env python3
"""Component ablation + assumed-sigma mismatch sensitivity (20 seeds).

Variants: baseline / weighting-only / prior-only / full (oracle sigma) /
full with assumed sigma in {0.1,0.2,0.7,1.0} vs true 0.35.
Degenerate-edge gating uses detected flags, not true noise.
"""
import json, statistics, sys
sys.path.insert(0, ".")
import numpy as np
from slam_degenerate.core import (generate_scene, detect_degeneracy,
    build_edges, optimize_pose_graph, ate_rpe)

VARIANTS = {
    "baseline": dict(aware=False),
    "weighting_only": dict(aware=True, use_prior=False),
    "prior_only": dict(aware=True, use_weighting=False),
    "full_oracle_sigma": dict(aware=True),
    "full_assumed_0.10": dict(aware=True, assumed_sigma=0.10),
    "full_assumed_0.20": dict(aware=True, assumed_sigma=0.20),
    "full_assumed_0.70": dict(aware=True, assumed_sigma=0.70),
    "full_assumed_1.00": dict(aware=True, assumed_sigma=1.00),
}
rows = {k: [] for k in VARIANTS}
for k in range(20):
    seed = 20261226 + k
    gt, clouds, deg_gt = generate_scene(seed=seed)
    deg_det, _, _ = detect_degeneracy(clouds)
    edges = build_edges(gt, deg_gt, seed=seed + 1)
    init = gt + np.random.default_rng(seed + 2).normal(0, [0.05, 0.05, 0.02], gt.shape)
    init[0] = gt[0]
    for name, kw in VARIANTS.items():
        est = optimize_pose_graph(init, edges, degenerate=deg_det, **kw)
        rows[name].append(ate_rpe(est, gt))
summary = {}
for name, vals in rows.items():
    summary[name] = {m: [round(statistics.mean(v[i] for v in vals), 4),
                         round(statistics.pstdev(v[i] for v in vals), 4)]
                     for i, m in enumerate(["ate", "rpe", "max_err"])}
    print(name, summary[name])
json.dump({"seeds": 20, "true_sigma_deg": 0.35, "summary": summary},
          open("results/ablation.json", "w"), indent=2)
