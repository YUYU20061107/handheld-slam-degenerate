# Handheld SLAM in Degenerate Scenes

Degeneracy-aware pose-graph optimisation for handheld SLAM in
degenerate scenes (long corridors, weak texture, repeated structure),
with a fully synthetic, reproducible benchmark.

## Problem
In a corridor-like segment the local point distribution collapses to
nearly one dimension: scan matching constrains lateral offset and
heading but slides freely along the corridor. A pose graph that trusts
those relative measurements uniformly accumulates large along-track
error.

## Method
1. **Detection** — eigenvalue ratio λmin/λmax of the local point
   covariance; below threshold the dominant eigenvector is the weakly
   observable direction.
2. **Direction-aware weighting** — degenerate odometry edges are
   down-weighted along the degenerate direction by their true noise
   scale instead of the nominal one.
3. **Motion prior** — a constant-velocity prior on degenerate triples
   constrains the unobservable degree of freedom.
Optimisation is a hand-written Gauss–Newton solver (numpy only).

## Run
```bash
python3 tests/test_core.py   # unit tests
python3 demo.py              # 20-seed batch, writes results/batch20.json
python3 ablation.py          # component ablation + sigma sensitivity
python3 real_data.py         # TUM fr3/office real-trajectory replay,
                             # writes results/real_data.json
python3 oracle_gap.py        # strip one oracle at a time from the
python3 make_figures.py      # figures/ablation_oracle.png from results/ JSON
python3 build_manuscript.py      # manuscript.docx/pdf from manuscript.md (python-docx + LibreOffice)
                             # replay, writes results/oracle_gap.json
```

## Results (20 seeds, synthetic corridor,实跑)
| metric | baseline | degeneracy-aware |
|---|---|---|
| ATE RMSE (m) | 0.376 ± 0.131 | **0.105 ± 0.028** |
| RPE (m) | 0.182 ± 0.026 | **0.028 ± 0.002** |
| max error (m) | 1.057 ± 0.298 | **0.196 ± 0.057** |
| detection accuracy | — | 1.000 |
| λ ratio, degenerate / normal | — | 0.213 / 0.657 |

## Ablation (20 seeds, `ablation.py` -> `results/ablation.json`)
Weighting-only ATE 0.289 ± 0.071 m, prior-only 0.366 ± 0.134 m, both
0.105 ± 0.028 m: neither mechanism alone works. Assumed degenerate
sigma vs true 0.35 m: 0.10 -> 0.172, 0.20 -> 0.119, 0.70 -> 0.104,
1.00 -> 0.105 m. Over-estimating degradation is nearly free;
under-estimating is costly. Degenerate edges are gated by detected
flags, not ground-truth noise.

## Real-trajectory validation (TUM RGB-D fr3/office, 实跑)
Real motion-capture handheld trajectory (87.1 s, 21.9 m, 174 poses at
2 Hz; `data/tum_fr3_long_office_groundtruth.txt`, CC BY 4.0, Sturm et
al. IROS 2012) with modelled degenerate odometry noise on
corridor-like segments (26% of poses). 20 seeds:

| σ_deg (m) | baseline ATE | aware ATE | baseline RPE | aware RPE |
|---|---|---|---|---|
| 0.05 | 0.139 ± 0.039 | **0.113 ± 0.034** | 0.027 | **0.016** |
| 0.08 | 0.198 ± 0.058 | **0.121 ± 0.041** | 0.039 | **0.017** |
| 0.12 | 0.282 ± 0.085 | **0.123 ± 0.045** | 0.057 | **0.017** |

Trajectory and segment geometry are real; measurement noise is
simulated and no front-end runs on the RGB-D stream.

## Oracle-gap audit (`oracle_gap.py` -> `results/oracle_gap.json`)
The replay above still uses oracle detector labels/directions, true
assumed sigma, a ground-truth loop edge, and ground-truth init.
Stripping one at a time (sigma_deg 0.08, 20 paired seeds; aware oracle
ATE 0.121, baseline 0.198): causal past-only detector (F1 0.44) ->
0.218, worse than baseline; label flips cross baseline between 10%
(0.189) and 20% (0.220); loose-threshold false positives -> 0.371.
Assumed sigma double -> 0.113, no loop -> 0.187 (baseline no-loop
0.275), odometry init identical. Combined deployable stack (causal
detector + generous sigma + odometry init) 0.236, without loop 0.363
vs baseline 0.275. Detector quality is the binding constraint; the
replay numbers are an upper bound conditional on it.

## Scope and limits
2-D synthetic benchmark plus real-trajectory replay; measurement
noise model is assumed, not learned from a real sensor. Front-end on
real streams, 3-D degeneracy (planar scenes), and IMU fusion are
future work. See `manuscript.md`.

## License
AGPL-3.0 (see `LICENSE`). Network use triggers source disclosure.
