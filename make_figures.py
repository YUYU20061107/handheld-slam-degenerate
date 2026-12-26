#!/usr/bin/env python3
"""Figures from measured results only: results/{ablation,oracle_gap}.json -> figures/ablation_oracle.png"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
abl = json.loads((ROOT / "results/ablation.json").read_text())["summary"]
orc = json.loads((ROOT / "results/oracle_gap.json").read_text())["conditions"]

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
keys = ["baseline", "weighting_only", "prior_only", "full_oracle_sigma"]
names = ["baseline", "weighting\nonly", "prior\nonly", "both"]
ax.bar(names, [abl[k]["ate"][0] for k in keys],
       yerr=[abl[k]["ate"][1] for k in keys], capsize=4,
       color=["#9db8d2", "#7fa6c9", "#7fa6c9", "#1f4e79"])
ax.set_ylabel("ATE (m), mean ± sd, 20 seeds")
ax.set_title("Synthetic ablation: the gain\nbelongs to the pair", fontsize=10)
ax.grid(axis="y", alpha=.25)

sel = [("baseline_oracle_setup", "baseline"), ("aware_oracle", "aware\noracle"),
       ("aware_label_flip_10pct", "flip\n10%"), ("aware_label_flip_20pct", "flip\n20%"),
       ("aware_causal_detector", "causal"), ("aware_causal_loose_thresh_0.03", "loose\nthresh."),
       ("aware_combined_deployable", "deployable\nstack")]
ax2.bar([n for _, n in sel], [orc[k]["ate"]["mean"] for k, _ in sel],
        yerr=[orc[k]["ate"]["std"] for k, _ in sel], capsize=3,
        color=["#9db8d2", "#1f4e79"] + ["#c0504d"] * 5)
ax2.axhline(orc["baseline_oracle_setup"]["ate"]["mean"], color="#555555", ls="--", lw=1)
ax2.tick_params(axis="x", labelsize=7)
ax2.set_ylabel("ATE (m), mean ± sd, 20 paired seeds")
ax2.set_title("TUM replay: gain is conditional\non detector quality", fontsize=10)
ax2.grid(axis="y", alpha=.25)
fig.tight_layout()
out = ROOT / "figures/ablation_oracle.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=300)
print(out, abl["full_oracle_sigma"]["ate"], orc["aware_causal_detector"]["ate"]["mean"])
