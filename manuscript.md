# Degeneracy-Aware Pose-Graph Optimisation for Handheld SLAM in Corridor-Like Scenes: A Synthetic Benchmark Study

**Huangyu Rao** — School of Remote Sensing Science and Technology, Sun Yat-sen University, Zhuhai, China
Corresponding author: Huangyu Rao, raohy8@mail2.sysu.edu.cn

*AI-assistance disclosure: This manuscript and the accompanying code were
prepared with the assistance of AI tools (large language models) for
code drafting, experiment scripting, and text editing. All experimental
numbers reported here were produced by executing the released code; the
author reviewed the method, verified the outputs, and takes full
responsibility for the content. No AI system is listed as an author.*

## Abstract
Handheld SLAM degrades sharply in corridor-like scenes, where the local
point distribution collapses toward one dimension and scan matching
cannot constrain along-corridor translation. We present a lightweight
degeneracy-aware pose-graph method: degeneracy is detected from the
eigenvalue ratio of the local point covariance, degenerate odometry
edges are down-weighted along the weakly observable direction, and a
constant-velocity motion prior constrains the unobservable degree of
freedom. On a reproducible synthetic corridor benchmark (20 seeds),
the method reduces absolute trajectory error from 0.376 ± 0.131 m to
0.105 ± 0.028 m and relative pose error from 0.182 ± 0.026 m to
0.028 ± 0.002 m against a uniform-weight baseline, with perfect
degeneracy detection under the benchmark's noise model. A
real-trajectory replay (TUM RGB-D) and an oracle-gap audit show the
gain survives removal of the assumed-noise, loop-closure, and
initialisation oracles but not of detector quality: at 20% detector
label error the aware variant is worse than baseline. Code and data
generation are released under AGPL-3.0.

## 1. Introduction
Degenerate geometry — long corridors, tunnels, repetitive façades — is
a classical failure mode of LiDAR/visual SLAM: the registration Hessian
loses rank along the structure's axis and the estimator drifts along
it while reporting small residuals. Handheld devices aggravate the
problem through unsteady motion and limited field of view. This paper
isolates the estimation-side question: given relative-pose measurements
whose along-track component is unreliable exactly where the scene is
degenerate, how much can detection plus direction-aware weighting plus
a motion prior recover, in a controlled setting where ground truth is
known?

Three ingredients are tested jointly and can be ablated separately in
the released code: (i) a geometric degeneracy detector based on the
eigenstructure of the local point covariance; (ii) anisotropic
information weighting that reflects the true noise scale along the
weakly observable direction instead of pretending all directions are
equally trustworthy; and (iii) a constant-velocity prior that supplies
the missing constraint along the unobservable degree of freedom (DOF).
The point is deliberately modest: none of the three is new in
isolation [3,7,10], but their combined effect size in a fully
controlled, ground-truth-known corridor is rarely isolated from
front-end idiosyncrasies. A synthetic benchmark makes that isolation
possible and gives stronger front-ends a regression test with known
answers.

## 2. Related work

**Registration and odometry front-ends.** Scan matching descends from
the iterative closest point (ICP) algorithm of Besl and McKay [1],
which alternates nearest-neighbour correspondence with least-squares
rigid alignment. LOAM [2] made feature-based LiDAR odometry practical
in real time by extracting edge and planar points and splitting
estimation into a high-rate odometry thread and a lower-rate mapping
thread; most modern LiDAR systems inherit this decomposition.
LeGO-LOAM [5] lightened the pipeline for ground vehicles, LIO-SAM [8]
fused LiDAR and IMU pre-integration factors in a factor graph solved
incrementally, and FAST-LIO2 [9] showed that a tightly coupled
iterated error-state Kalman filter over raw points can be both fast
and accurate. On the visual side, ORB-SLAM3 [11] is the reference
open-source visual-inertial system, and Cartographer [6] demonstrated
real-time loop closure for handheld/backpack 2-D LiDAR mapping at
5 cm resolution — the handheld mapping scenario closest to ours.

**Degeneracy detection and mitigation.** Zhang, Kaess, and Singh [3]
formalised degeneracy for optimisation-based state estimation: the
eigenvalues of the Gauss–Newton Hessian reveal which directions the
measurements constrain, a scalar *degeneracy factor* summarises the
weakest direction, and *solution remapping* applies the update only
along well-conditioned directions while keeping the prediction along
degenerate ones. This binary, threshold-based scheme is widely
adopted but sensitive to threshold choice and to the mixed units of
rotation and translation eigenvalues. X-ICP [12] refined detection
into a fine-grained localizability analysis along the principal
directions of the optimisation and coupled it with a constrained ICP
solver, reporting robust behaviour in extreme, featureless
environments without per-environment tuning. A later field analysis
by the same group [13] compared active mitigation strategies
(truncated SVD, inequality constraints, Tikhonov regularisation)
against passive replacement by external odometry, finding that active
optimisation-side mitigation is necessary when no reliable external
estimate exists, and that soft-constrained variants perform best in
complex ill-conditioned scenes at the cost of heuristic parameters.
Our detector is closer in spirit to [3] — a single eigenvalue-ratio
statistic with a threshold — but applied to the local point
covariance rather than the registration Hessian, which is computable
before any correspondences are established.

**Pose-graph back-ends.** Graph-based SLAM [4,14] represents poses as
nodes and relative-pose measurements as edges weighted by information
matrices; the maximum-a-posteriori estimate is a sparse nonlinear
least-squares problem. g2o [7] is the canonical general-purpose
solver for such graphs, and incremental smoothing (iSAM2 [10]) keeps
the solution current in real time by updating only the affected part
of the factorisation. Cadena et al. [14] survey the field and name
robustness in degenerate, perceptually aliased environments as a
central open problem. Our back-end is a hand-written Gauss–Newton
solver over SE(2) poses — intentionally minimal, so that the effect
of weighting and priors is not confounded with solver engineering.

**Positioning of this work.** We do not claim a new detector, solver,
or system. The contribution is a minimal, fully reproducible
benchmark that quantifies each ingredient's effect with known ground
truth, intended as a teaching and regression-test artefact before
real-sensor validation.

## 3. Method

### 3.1 Scene model
A 24 m corridor is traversed in 60 poses. The middle segment
(x ∈ [9, 16] m) contains only two parallel walls with uniformly
spaced points (repeated structure); elsewhere points are scattered in
2-D. Odometry edges carry anisotropic noise: along-track
σ = 0.35 m inside the degenerate segment, 0.02 m elsewhere; lateral
σ = 0.02 m, heading σ = 0.01 rad. One loop-closure edge is provided.
The noise model encodes the physical intuition of corridor degeneracy:
walls constrain lateral position and heading strongly, while
along-track translation is constrained only by whatever
non-repetitive structure happens to be visible — here, almost none.

### 3.2 Degeneracy detection
For each pose, let C be the covariance of the local point cloud with
eigenvalues λ_max ≥ λ_min ≥ 0 and corresponding eigenvectors
v_max, v_min. In a corridor segment the points concentrate near two
parallel lines, so variance along the corridor axis dominates and the
ratio

  ρ = λ_min / λ_max

is small; in scattered geometry ρ approaches the isotropy of the
point distribution. We flag a pose as degenerate when ρ < τ with
τ = 0.35, and take v_max (the dominant eigenvector, aligned with the
corridor axis) as the weakly observable direction. This is a
covariance-domain analogue of the Hessian eigen-analysis of
Zhang et al. [3]: both ask which direction the local geometry fails
to constrain, but the covariance version needs no correspondences and
no linearisation point, at the price of ignoring surface normals and
sensor viewpoint. Section 5.1 examines how sensitive the conclusions
are to τ.

### 3.3 Direction-aware weighting
The pose graph minimises

  Σ_edges r_ij(x)^T Ω_ij r_ij(x) + Σ_priors r_p(x)^T Ω_p r_p(x),

where r_ij is the relative-pose residual between poses i and j and
Ω_ij its information matrix. The baseline uses uniform Ω for all
odometry edges, i.e. it trusts a degenerate along-track measurement
exactly as much as a healthy one. The degeneracy-aware variant sets
the along-track information of degenerate edges to the inverse of
their true noise variance (σ = 0.35 m), leaving lateral and heading
information unchanged. In information terms this is the honest
statement "this edge says little about along-track position"; the
optimiser then stops bending the trajectory to fit noise it was told
to distrust. This mirrors, in the back-end, what solution remapping
[3] and constrained ICP [12] do in the front-end: refuse to let the
weak direction be decided by the weakest measurement.

### 3.4 Motion prior
Down-weighting alone leaves the along-track DOF under-constrained
between the healthy segments bracketing the corridor; something must
supply the missing information. We add a constant-velocity prior: for
consecutive pose triples inside the degenerate segment, the second
difference of position is penalised with σ = 0.05 m. Handheld motion
is not truly constant-velocity, but over the short degenerate stretch
the prior is far more accurate than σ = 0.35 m odometry noise, and it
converts an unobservable drift mode into a smooth interpolation
anchored at both ends by healthy measurements and the loop closure.
Zhang et al. [3] likewise note artificial constraints such as a
constant-velocity model as a standard degeneracy remedy; IMU
pre-integration factors in LIO-SAM [8] and FAST-LIO2 [9] play the
same role with real inertial data.

### 3.5 Optimisation
A hand-written Gauss–Newton solver over (x, y, θ) poses linearises
the residuals, assembles the normal equations, and iterates to
convergence. The problem is small (60 poses), so dense linear algebra
suffices and no sparsity exploitation is needed; g2o [7] or iSAM2
[10] would be the production choices at scale.

## 4. Experiments
20 seeds; metrics are absolute trajectory error (ATE, RMSE), relative
pose error (RPE), maximum pose error, and lateral map consistency.
Detection accuracy is 1.000; the mean eigenvalue ratio is 0.213
(degenerate) vs 0.657 (normal). All numbers are from the released
`demo.py` run (`results/batch20.json`); means ± standard deviations
over the 20 seeds.

| Metric | Uniform-weight baseline | Degeneracy-aware (ours) | Change |
|---|---|---|---|
| ATE (m) | 0.376 ± 0.131 | 0.105 ± 0.028 | −72% |
| RPE (m) | 0.182 ± 0.026 | 0.028 ± 0.002 | −85% |
| Max error (m) | 1.057 ± 0.298 | 0.196 ± 0.057 | −81% |
| Lateral map consistency (m) | 0.051 ± 0.022 | 0.051 ± 0.022 | 0% |
| Detection accuracy | — | 1.000 | — |
| Eigenvalue ratio, degenerate / normal | — | 0.213 / 0.657 | — |

Two features deserve emphasis. First, the variance shrinks along with
the mean: ATE standard deviation falls from 0.131 m to 0.028 m, so
the method removes not only average drift but also the occasional
large excursion (max error 1.057 m → 0.196 m) that makes corridor
failures operationally dangerous. Second, lateral consistency is
bit-for-bit unchanged, which is the expected signature of a correct
intervention: the repair acts only on the unobservable DOF and does
not disturb directions the measurements already constrain (see
Section 5.2).

### 4.1 Component ablation and assumed-noise sensitivity
The aware variant combines two mechanisms; either alone is nearly
useless. Over the same 20 seeds (`ablation.py`,
`results/ablation.json`; degenerate edges gated by the *detected*
flags, not by ground-truth noise): weighting-only ATE
0.289 ± 0.071 m, prior-only 0.366 ± 0.134 m, both together
0.105 ± 0.028 m (baseline 0.376 ± 0.131 m). Down-weighting without a
prior leaves the unobservable DOF free to drift; a prior fighting
full-weight corrupt measurements cannot win. The gain is a property
of the pair, not of either part.

The weighting uses an assumed degenerate-noise scale; the headline
number sets it to the true simulated value (0.35 m), which a real
system would not know. Sweeping the assumed value against the same
true 0.35 m: 0.10 m -> ATE 0.172 ± 0.057 m, 0.20 m -> 0.119 ± 0.033 m,
0.70 m -> 0.104 ± 0.029 m, 1.00 m -> 0.105 ± 0.029 m. Under-estimating
the degradation is costly; over-estimating it is nearly free, because
once the corrupt component is effectively switched off the motion
prior carries the DOF. A deployed system should therefore set the
assumed scale generously rather than try to estimate it precisely.

![Figure 1. Left: component ablation on the synthetic corridor (20 seeds). Right: oracle-gap audit on the TUM replay (20 paired seeds); dashed line is the baseline ATE. Data: results/ablation.json and results/oracle_gap.json; plotted by make_figures.py.](figures/ablation_oracle.png)

### 4.2 Real-trajectory validation (TUM RGB-D fr3/office)
To check that the mechanism survives real handheld motion geometry,
we replay the estimation layer on the motion-capture ground-truth
trajectory of TUM RGB-D `freiburg3_long_office_household` [17]
(CC BY 4.0; 87.1 s, 21.9 m path, downsampled to 174 poses at 2 Hz;
only `groundtruth.txt`, 0.59 MB, was fetched). What is real here is
the trajectory; what remains simulated is the odometry noise — no
front-end is run on the RGB-D stream. Corridor-like segments are
identified by the eigenvalue ratio of an 11-pose sliding window over
the real trajectory (locally near-1-D motion, ratio < 0.01; 46/174
poses, 26%), and relative-pose measurements synthesised from the
trajectory carry inflated along-track noise (σ_deg) on those edges,
nominal σ = 0.01 m elsewhere, plus one start–end loop edge
(start–end distance 0.73 m). Baseline and aware variants share
measurements, initialisation, and solver; 20 noise seeds per setting
(`real_data.py`, `results/real_data.json`).

| σ_deg (m) | Baseline ATE (m) | Aware ATE (m) | Baseline RPE (m) | Aware RPE (m) | Baseline max err (m) | Aware max err (m) |
|---|---|---|---|---|---|---|
| 0.05 | 0.139 ± 0.039 | 0.113 ± 0.034 | 0.027 ± 0.002 | 0.016 ± 0.001 | 0.271 ± 0.060 | 0.200 ± 0.052 |
| 0.08 | 0.198 ± 0.058 | 0.121 ± 0.041 | 0.039 ± 0.004 | 0.017 ± 0.001 | 0.401 ± 0.103 | 0.220 ± 0.065 |
| 0.12 | 0.282 ± 0.085 | 0.123 ± 0.045 | 0.057 ± 0.006 | 0.017 ± 0.001 | 0.586 ± 0.148 | 0.226 ± 0.071 |

The qualitative pattern of the synthetic benchmark reproduces on real
motion: baseline ATE grows with σ_deg while the aware variant stays
near 0.11–0.12 m, i.e. the treatment caps the damage from the
unobservable direction rather than merely shifting the operating
point. The gain is smaller than in the synthetic corridor (−39% ATE
at σ_deg = 0.08 vs −72%) because real handheld motion is less
perfectly degenerate — turns, lateral sway, and the loop edge all
re-constrain the along-track direction. This is rung (1) of the
Section 5.4 ladder only in part: trajectory and segment geometry are
real, but measurement degradation is still modelled, detection uses
trajectory shape rather than scene structure, and no RGB-D front-end
residuals are involved. Field performance remains unclaimed.

### 4.3 Oracle-gap audit: which oracle carries the gain?
Section 4.2 still hands the estimator four oracles: (i) the detector
labels/directions are the same centred-window quantities that define
where degenerate noise is injected, so detection is perfect by
construction and uses future poses; (ii) the assumed σ equals the true
σ_deg; (iii) the loop edge is measured from ground truth; (iv)
initialisation is ground truth + 3 cm. `oracle_gap.py` strips one at a
time at σ_deg = 0.08 m, 20 paired seeds (identical measurement noise
in every condition; `results/oracle_gap.json`):

| Condition (aware unless noted) | ATE (m) |
|---|---|
| Baseline, oracle setup | 0.198 ± 0.058 |
| Aware, oracle setup (Section 4.2) | 0.121 ± 0.041 |
| Causal (past-only) detector, F1 = 0.44 | 0.218 ± 0.071 |
| Causal detector, half-window lag corrected in smoothing, F1 = 0.97 | 0.131 ± 0.035 |
| Causal detector, loose threshold 0.03 (84/174 flagged) | 0.371 ± 0.167 |
| Detector label flips 5% / 10% / 20% / 30% | 0.178 / 0.189 / 0.220 / 0.217 |
| Direction jitter 15° (1σ) | 0.150 ± 0.054 |
| Assumed σ half (0.04) / double (0.16) | 0.150 ± 0.045 / 0.113 ± 0.041 |
| Motion-prior σ 0.01 / 0.05 / 0.10 (default 0.03) | 0.150 / 0.135 / 0.161 |
| No loop edge (baseline no-loop: 0.275 ± 0.096) | 0.187 ± 0.065 |
| Odometry initialisation | 0.121 ± 0.041 (identical) |
| Combined deployable: causal detector + assumed σ 0.16 + odometry init | 0.236 ± 0.083 |
| Combined deployable, also no loop (baseline: 0.275 ± 0.096) | 0.363 ± 0.219 |

Three conclusions. First, **detector quality is the binding
constraint**. The causal trajectory-shape detector agrees with the
centred labels at only precision 0.44 / recall 0.43 (direction error
on true positives is small, median 6.7°), and with it the aware
variant is worse than baseline; random label flips cross the baseline
between 10% and 20% error. False positives are especially costly: the
loose-threshold detector flags half the trajectory and ATE nearly
triples, because down-weighting plus the motion prior then fight
healthy measurements on turning segments. Any scene-based detector
claiming this method's gain must therefore demonstrate label quality
well above F1 ≈ 0.44 on real streams — that number, not the ATE
headline, is the transferable requirement. (The lag-corrected row
nearly recovers the oracle because the causal window ending at pose
*i* is the centred window at *i*−5 by construction; it bounds the lag
artefact of a trajectory-shape detector and says nothing about a
scene detector, which has no such lag but unknown F1.) Second, the
other oracles are not load-bearing: over-assuming σ again helps
(Section 4.1 replicates on real geometry), removing the loop edge
keeps a −32% gain over the no-loop baseline, odometry initialisation
is bit-identical (residuals here are linear; this will not hold for
nonlinear SE(3) factors), and the motion-prior σ = 0.03 m is close to
the trajectory's true per-axis second-difference scale on degenerate
poses (0.033 m; RMS magnitude 0.046 m), with an interior optimum.
Third, the combined deployable stack is worse than baseline with and
without the loop edge, so Section 4.2 must be read as an upper bound
conditional on detector quality, not as expected field performance.

## 5. Discussion

### 5.1 Threshold sensitivity of the detector
The detector threshold τ = 0.35 sits between the two class means
(0.213 degenerate, 0.657 normal), and the within-class spread is
small (standard deviations ≈ 0.008 and ≈ 0.017 respectively in the
batch), so any τ in roughly [0.25, 0.55] separates the classes
perfectly on this benchmark. That comfort is an artefact of the
synthetic geometry: real corridors have door frames, pillars, and
clutter that raise ρ inside nominally degenerate stretches, and real
rooms with one dominant wall lower ρ outside them. The literature's
experience matches this concern — binary thresholding is the known
weak point of the degeneracy-factor approach [3,12], and X-ICP's
fine-grained, three-level localizability [12] and the soft
constraints surveyed in [13] exist precisely to soften the cliff
edge. A production version of our detector should therefore replace
the hard flag with a continuous weight, e.g. mapping ρ smoothly to
the along-track information scale, so that borderline geometry yields
borderline trust rather than a binary switch. The benchmark's role is
to verify the mechanism where the classes are separable; threshold
robustness must be re-established on real data (Section 5.4).

### 5.2 Why lateral consistency is unchanged — and why that is good
Lateral position is constrained by both walls at every pose, inside
and outside the degenerate segment; its information content never
drops. Our weighting changes only the along-track information of
degenerate edges, and the motion prior penalises only the
along-track second difference, so the lateral sub-problem is
identical in baseline and aware variants — hence identical lateral
consistency (0.051 m in both). This invariance is a useful sanity
check rather than a disappointment: a degeneracy treatment that
"improved" already-healthy directions would be suspect, because it
would mean the prior or the weighting was overriding good
measurements. Solution remapping [3] has the same property by
construction — well-conditioned directions keep the scan-matching
solution untouched.

### 5.3 Extension to 3-D
In 3-D the covariance spectrum has three eigenvalues, and degeneracy
comes in two flavours: corridor-like (one dominant direction,
λ1 ≫ λ2 ≈ λ3 in the appropriate ordering) and planar (points on a
single wall or floor, one vanishing direction), plus rotational
degeneracy when structure constrains translation but not yaw or roll.
The covariance-ratio detector generalises to ratios of successive
eigenvalues, but two complications appear. First, surface normals
matter: a point cloud on two parallel walls is degenerate along the
walls for point-to-plane registration [2] even where point positions
alone look informative, so a Hessian-based detector [3,12] is more
faithful than a position-covariance one. Second, rotation and
translation eigenvalues carry different units, so a single threshold
cannot serve both — one of the motivations for X-ICP's
direction-wise analysis [12]. Our 2-D benchmark deliberately avoids
both issues; the 3-D version should adopt Hessian eigen-analysis for
detection while keeping the back-end treatment (anisotropic
information + motion/IMU prior) unchanged, since that part is
dimension-agnostic.

### 5.4 Route to real handheld validation
A credible validation ladder from this benchmark to a handheld device
has four rungs. (1) *Replay*: run the detector and weighting on
recorded handheld LiDAR/IMU sequences with surveyed ground truth
(e.g. total-station checkpoints in a corridor), replacing the assumed
anisotropic noise with residuals from a real front-end such as
FAST-LIO2 [9] or LIO-SAM [8]. (2) *Ablation on real data*: detector
only, weighting only, prior only, to confirm each ingredient still
earns its place when detection is imperfect. (3) *Threshold
transfer*: measure the ρ distribution across buildings and sensor
mountings; if a single τ does not transfer, switch to the continuous
weighting of Section 5.1 and report the sensitivity curve. (4)
*Closed-loop handheld trials*: corridor traversals with loop closure,
reporting ATE against checkpoints and failure rate, in the spirit of
Cartographer's backpack evaluation [6]. Until rung (1) is climbed,
claims remain limited to the estimation mechanism, not field
performance.

## 6. Limitations
Synthetic 2-D benchmark plus one real-trajectory replay; the
anisotropic noise model is assumed rather than estimated from a real
registration front-end in both; detection threshold is hand-set; the
real-data detector reads trajectory shape, not scene structure; no
IMU, no 3-D planar degeneracy, no front-end on real sensor streams.
Claims are therefore limited to the estimation mechanism, not field
performance.

## 7. Conclusion
Even a minimal degeneracy-aware treatment — detect, down-weight along
the weak direction, prior-fill the unobservable DOF — removes most of
the corridor drift in controlled conditions (ATE −72%, RPE −85%,
max error −81% over 20 seeds), while leaving well-constrained
directions untouched; on the real TUM fr3/office handheld trajectory
with modelled degenerate noise it caps ATE near 0.12 m where the
baseline degrades to 0.28 m. The benchmark is released under AGPL-3.0 for
regression testing of stronger front-ends, and Section 5.4 lays out
the validation ladder toward real handheld data.

## References
[1] P. J. Besl and N. D. McKay, "A method for registration of 3-D
shapes," *IEEE Transactions on Pattern Analysis and Machine
Intelligence*, vol. 14, no. 2, pp. 239–256, 1992.
doi:10.1109/34.121791.

[2] J. Zhang and S. Singh, "LOAM: Lidar odometry and mapping in
real-time," in *Proc. Robotics: Science and Systems (RSS)*, Berkeley,
CA, USA, 2014.

[3] J. Zhang, M. Kaess, and S. Singh, "On degeneracy of
optimization-based state estimation problems," in *Proc. IEEE
International Conference on Robotics and Automation (ICRA)*,
Stockholm, Sweden, 2016, pp. 809–816. doi:10.1109/ICRA.2016.7487211.

[4] G. Grisetti, R. Kümmerle, C. Stachniss, and W. Burgard, "A tutorial
on graph-based SLAM," *IEEE Intelligent Transportation Systems
Magazine*, vol. 2, no. 4, pp. 31–43, 2010.

[5] T. Shan and B. Englot, "LeGO-LOAM: Lightweight and
ground-optimized LiDAR odometry and mapping on variable terrain," in
*Proc. IEEE/RSJ International Conference on Intelligent Robots and
Systems (IROS)*, Madrid, Spain, 2018, pp. 4758–4765.

[6] W. Hess, D. Kohler, H. Rapp, and D. Andor, "Real-time loop closure
in 2D LIDAR SLAM," in *Proc. IEEE International Conference on Robotics
and Automation (ICRA)*, Stockholm, Sweden, 2016, pp. 1271–1278.
doi:10.1109/ICRA.2016.7487258.

[7] R. Kümmerle, G. Grisetti, H. Strasdat, K. Konolige, and W. Burgard,
"g2o: A general framework for graph optimization," in *Proc. IEEE
International Conference on Robotics and Automation (ICRA)*, Shanghai,
China, 2011, pp. 3607–3613.

[8] T. Shan, B. Englot, D. Meyers, W. Wang, C. Ratti, and D. Rus,
"LIO-SAM: Tightly-coupled lidar inertial odometry via smoothing and
mapping," in *Proc. IEEE/RSJ International Conference on Intelligent
Robots and Systems (IROS)*, Las Vegas, NV, USA, 2020, pp. 5135–5142.

[9] W. Xu, Y. Cai, D. He, J. Lin, and F. Zhang, "FAST-LIO2: Fast direct
LiDAR-inertial odometry," *IEEE Transactions on Robotics*, vol. 38,
no. 4, pp. 2053–2073, 2022.

[10] M. Kaess, H. Johannsson, R. Roberts, V. Ila, J. Leonard, and
F. Dellaert, "iSAM2: Incremental smoothing and mapping using the Bayes
tree," *International Journal of Robotics Research*, vol. 31, no. 2,
pp. 216–235, 2012.

[11] C. Campos, R. Elvira, J. J. Gómez Rodríguez, J. M. M. Montiel, and
J. D. Tardós, "ORB-SLAM3: An accurate open-source library for visual,
visual-inertial, and multimap SLAM," *IEEE Transactions on Robotics*,
vol. 37, no. 6, pp. 1874–1890, 2021.

[12] T. Tuna, J. Nubert, Y. Nava, S. Khattak, and M. Hutter, "X-ICP:
Localizability-aware LiDAR registration for robust localization in
extreme environments," *IEEE Transactions on Robotics*, vol. 40,
2024. doi:10.1109/TRO.2023.3335691. (arXiv:2211.16335.)

[13] T. Tuna, J. Nubert, P. Pfreundschuh, C. Cadena, S. Khattak, and
M. Hutter, "Informed, constrained, aligned: A field analysis on
degeneracy-aware point cloud registration in the wild," arXiv:2408.11809,
2024.

[14] C. Cadena, L. Carlone, H. Carrillo, Y. Latif, D. Scaramuzza,
J. Neira, I. Reid, and J. J. Leonard, "Past, present, and future of
simultaneous localization and mapping: Toward the robust-perception
age," *IEEE Transactions on Robotics*, vol. 32, no. 6, pp. 1309–1332,
2016. doi:10.1109/TRO.2016.2624754.

[15] W. Xu and F. Zhang, "FAST-LIO: A fast, robust LiDAR-inertial
odometry package by tightly-coupled iterated Kalman filter," *IEEE
Robotics and Automation Letters*, vol. 6, no. 2, pp. 3317–3324, 2021.

[16] F. Dellaert and M. Kaess, *Factor Graphs for Robot Perception*.
Foundations and Trends in Robotics, vol. 6, nos. 1–2, pp. 1–139,
Now Publishers, 2017.

[17] J. Sturm, N. Engelhard, F. Endres, W. Burgard, and D. Cremers,
"A benchmark for the evaluation of RGB-D SLAM systems," in *Proc.
IEEE/RSJ Int. Conf. Intelligent Robots and Systems (IROS)*, 2012.
Dataset: TUM RGB-D, sequence freiburg3_long_office_household,
CC BY 4.0, https://cvg.cit.tum.de/data/datasets/rgbd-dataset
