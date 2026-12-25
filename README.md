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
```

## Results (20 seeds, synthetic corridor,实跑)
| metric | baseline | degeneracy-aware |
|---|---|---|
| ATE RMSE (m) | 0.376 ± 0.131 | **0.105 ± 0.028** |
| RPE (m) | 0.182 ± 0.026 | **0.028 ± 0.002** |
| max error (m) | 1.057 ± 0.298 | **0.196 ± 0.057** |
| detection accuracy | — | 1.000 |
| λ ratio, degenerate / normal | — | 0.213 / 0.657 |

## Scope and limits
2-D synthetic benchmark; measurement noise model is assumed, not
learned from a real sensor. Real handheld data, 3-D degeneracy
(planar scenes), and IMU fusion are future work. See `manuscript.md`.

## License
AGPL-3.0 (see `LICENSE`). Network use triggers source disclosure.
