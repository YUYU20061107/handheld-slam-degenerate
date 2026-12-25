#!/usr/bin/env python3
"""One-click demo: 20-seed batch, baseline vs degeneracy-aware."""
import json, statistics, sys
sys.path.insert(0, ".")
from slam_degenerate import run_experiment

rows = [run_experiment(seed=20261226 + k) for k in range(20)]
def agg(path):
    vals = [r[path[0]][path[1]] if len(path) == 2 else r[path[0]] for r in rows]
    return round(statistics.mean(vals), 4), round(statistics.pstdev(vals), 4)

summary = {
    "seeds": len(rows),
    "detection_accuracy": agg(["detection_accuracy"]),
    "ratio_degenerate_mean": agg(["ratio_degenerate_mean"]),
    "ratio_normal_mean": agg(["ratio_normal_mean"]),
    "baseline_ate": agg(["baseline", "ate"]),
    "aware_ate": agg(["aware", "ate"]),
    "baseline_rpe": agg(["baseline", "rpe"]),
    "aware_rpe": agg(["aware", "rpe"]),
    "baseline_max_err": agg(["baseline", "max_err"]),
    "aware_max_err": agg(["aware", "max_err"]),
    "baseline_map_consistency": agg(["baseline", "map_consistency"]),
    "aware_map_consistency": agg(["aware", "map_consistency"]),
}
print(json.dumps(summary, indent=2))
with open("results/batch20.json", "w") as f:
    json.dump({"summary": summary, "rows": rows}, f, indent=2)
