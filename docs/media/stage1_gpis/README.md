# Stage 1: implicit null-space manifold (GPIS) on the FR3

These results come from re-implementing Ishigaki, Vidal-Calleja, Ayusawa and Yoshida, *Implicit Null-space Manifold Generation for Redundant Robotic Systems* (arXiv:2605.25770v2, 2026), on the 7-DoF Franka FR3 with its real joint limits. The pipeline has three steps:

1. **Jacobian-guided Newton traversal** samples the self-motion manifold of a 6-D end-effector pose (Eqs. 6–8).
2. **A Gaussian process implicit surface** is fitted to those samples (Eqs. 13–16).
3. **The GP is queried** for the field φ, its gradient (Eq. 17), a distance (Eq. 18), its variance, and a one-step projection onto the manifold.

The code is in [`src/arm_redundancy`](../../../src/arm_redundancy). The experiments come from [`run_stage1.py`](run_stage1.py).

```zsh
python3 docs/media/stage1_gpis/run_stage1.py --targets 100            # everything, about 4.5 min
python3 docs/media/stage1_gpis/run_stage1.py --targets 100 --only E4  # one experiment; results.json is merged
```

Setup:
- **Targets:** 100 random reachable poses T = fk(q_ref), with q_ref uniform inside the joint limits. The run is seeded with seed 0.
- **Seeding:** each experiment starts its traversal from q_ref. That point is exactly on the manifold and inside the limits, and it is uniformly distributed, so the piece being studied isn't biased toward the joint-limit boundary. `find_seed` is measured separately in E2.
- **Statistics:** every number is a **median over targets**. The CSVs also hold the interquartile ranges.
- **Subset:** E1, E2 and E6 use all 100 targets; E3–E5 use the first 20.
- **Raw data:** [`results.json`](results.json) records the commit, date and parameters, and [`tables/`](tables) holds the CSVs.

## Changes from the paper

The first author (T. Ishigaki) confirmed points 1–3 below by email on 2026-11-30:
- The Eq. 17 sign is a typo. Their code returns −∇φ and subtracts it, so the two signs cancel.
- Eq. 12 should be a zero-mean GP with labels y = 1, following Log-GPIS (Wu et al., RA-L 2021). Labels of 1 make the log in Eq. 18 exactly 0 on the manifold.
- The Franka experiments used periodic joints in [−π, π] and no real joint limits.
- Fig. 7 used ℓ = 1.0 rad and σ = 1e-3.


| | Paper | Here | Why |
|---|---|---|---|
| 1. GP prior mean | Eq. 12 says the mean is 1 | Zero mean, fitted to y = 1 (Eq. 16 as written) | A mean of 1 fitted to labels y = 1 gives φ ≡ 1 everywhere. Eq. 16 is really a zero-mean GP |
| 2. Gradient (Eq. 17) | −Σ αᵢ k (q̂ᵢ − q)/ℓ² | +Σ αᵢ k (q̂ᵢ − q)/ℓ² | The printed sign points away from the manifold. Checked against finite differences in `test_gpis.py` |
| 3. Joint domain | Every joint wrapped to [−π, π] (Sec. III-A); no real joint limits on the Franka | The URDF joint-limit box, no wrapping | FR3 joint 6 spans [0.44, 4.62] rad, which crosses π. A walk stops at a limit, then goes the other way from the seed |
| IK (seed and baseline) | Gauss–Newton (Eq. 6); the baseline solver isn't specified | Damped Gauss–Newton, optionally **limit-aware**: q is clipped into the limits after every step. Both versions are reported | Plain Gauss–Newton converges outside the limits on most attempts, which makes it a weak baseline |
| Coverage volume | Grid with spacing 0.05 | Monte Carlo inside the box around the samples, widened by ε | A 7-D grid would have about 10¹⁴ cells. The Monte Carlo estimate is checked against the analytic 7-D ball volume in `test_baseline.py` |
| Extra metrics | — | Manifold coverage (fraction of a dense 0.01-rad trace within ε = 0.1 of a sample) and max gap | Coverage volume rewards spread, not coverage (see E1) |
| Hyperparameters | Not given in the paper (ℓ = 1.0, σ = 1e-3 per the author) | σ = 0.01; ℓ swept in E4, ℓ = 0.2 used elsewhere | Compared with the author's values in E6 |

## E1: sampling, traversal against random IK (paper Table I)

**What random IK is:** IK solved n times from random starting configurations, keeping each run that converges inside the joint limits. Its n is matched to the traversal's n for each target. Two IK versions are compared:
- **plain Gauss–Newton:** the paper-style baseline.
- **limit-aware Gauss–Newton:** clipped into the limits at every step, the same idea as MoveIt's KDL `NR_JL` solver, but without random restarts.

| β [rad] | n | Traversal time | Random IK time (plain / limit-aware) | IK success per attempt (plain / limit-aware) | Manifold coverage (traversal / plain / limit-aware) | Max gap [rad] (traversal / plain / limit-aware) | Random IK samples on another piece (plain / limit-aware) |
|---|---|---|---|---|---|---|---|
| 1.5 | 3 | 1.0 ms | 14.5 / 11.7 ms | 9% / 50% | 0.15 / 0.00 / 0.00 | 0.96 / 3.79 / 4.39 | 100% / 100% |
| 1.0 | 4 | 1.3 ms | 20.1 / 18.4 ms | 9% / 45% | 0.22 / 0.05 / 0.03 | 0.66 / 3.15 / 3.51 | 79% / 87% |
| 0.5 | 8 | 1.8 ms | 38.7 / 30.3 ms | 8% / 50% | 0.41 / 0.07 / 0.05 | 0.34 / 2.66 / 2.87 | 86% / 86% |
| 0.1 | 37 | 5.1 ms | 199 / 158 ms | 8% / 46% | **1.00** / 0.30 / 0.22 | **0.06** / 0.79 / 0.97 | 81% / 83% |

Mean residual is at most 5e-7 for every method. Plain Gauss–Newton fell short of the requested n on 23–29% of targets; the limit-aware version never did.

![E1](figures/fig_e1_sampling.png)

- **Traversal is 12–31× faster than the limit-aware baseline,** and 15–39× faster than the plain one. The paper reports 2–4× on its planar arm.
- **Limit-aware IK succeeds about 6× more often, but its coverage doesn't improve.** More than 80% of its solutions land on *other* pieces of the manifold, so random sampling stays poor at covering the piece you care about. The gap comes from the manifold's topology (E2), not from a weak baseline.
- **The paper's coverage-volume metric reverses the ranking.** At β = 0.1 it scores 0.82 for plain random IK and 0.73 for limit-aware, against 0.33 for the traversal, even though the traversal covers 100% of the manifold and the random samplers 22–30%. Samples spread across other pieces inflate the volume.

![samples](figures/fig_samples.png)

## E2: what the FR3 manifold looks like (not in the paper)

- **98 of 100 seeded pieces are arcs** cut off by joint limits. Only 2 are closed loops.
- **Median length is 3.7 rad** (IQR 2.4–6.2).
- **2–12 disconnected pieces per target**, median 7. This is a lower bound, found from the seed plus 20 limit-aware random IK solutions.
- **Seeding with `find_seed`:**
  - With plain Gauss–Newton it fails on 8% of reachable targets: the solver converges, but outside the limits.
  - With limit-aware Gauss–Newton it never fails, but **36% of its seeds sit exactly on a joint limit.** That's why the experiments seed from q_ref instead.

![E2](figures/fig_e2_topology.png)

The paper wraps every joint, so it always sees one closed loop. On a real 7-DoF arm, a single traversal covers only one of several arcs.

## E3: timing (paper Table II; Python + Pinocchio, single thread)

| β | n | Sampling | GP fit | φ | ∇φ | d | One-step projection |
|---|---|---|---|---|---|---|---|
| 0.5 | 7.5 | 1.3 ms | 0.08 ms | 12 µs | 15 µs | 16 µs | 37 µs |
| 0.1 | 36.5 | 4.7 ms | 0.10 ms | 13 µs | 16 µs | 17 µs | 40 µs |

Batch evaluation of φ costs 0.1–0.4 µs per query. The paper reports 8.4 ms sampling, a 0.14 ms fit and about 0.04 ms per projection for 34 samples, so these timings match it even in Python.

![E3](figures/fig_e3_fit_time.png)

Fit cost grows about as N³: 0.32 ms at N = 100, 84 ms at N = 800 and 4.7 s at N = 3200. That is fine for single poses, but task families with thousands of samples need a sparse GP.

## E4: distance-field accuracy against length-scale (paper Fig. 4c)

The table gives the RMSE of Eq. 18 against the distance to the dense trace, for queries within 1 rad of the manifold.

| | ℓ = 0.1 | 0.2 | 0.3 | 0.5 | 0.8 |
|---|---|---|---|---|---|
| RMSE, β = 0.1 | 0.0049 | **0.0046** | 0.0096 | 0.024 | 0.054 |
| RMSE, β = 0.5 | 0.051 | **0.032** | **0.032** | 0.044 | 0.057 |
| min φ between neighbouring samples, β = 0.5 | 0.09 | 0.85 | 0.98 | 0.99 | 1.00 |

![E4](figures/fig_e4_lengthscale.png)

- **With ℓ ≈ β to 2β and β = 0.1,** the RMSE is under 0.005 rad on the 7-DoF arm. The paper reports 7.7e-3 on its 3-DoF arm.
- **At coarse spacing there is a trade-off.** When ℓ < β, φ dips between samples: the manifold becomes a string of beads, with φ at 0.09. ℓ ≥ 0.3 keeps it one tube at no extra distance error here.
- **ℓ ≈ 0.2–0.3 rad was best at both spacings.** ℓ ≈ 2β holds at fine spacing, but at β = 0.5 it gives ℓ = 1.0, which doubles the error (see also E6). A small fixed ℓ suits accurate distances; larger ℓ only buys a smoother, wider field.

![fields](figures/fig_fields.png)

## E5: projecting onto the manifold (paper Sec. IV-C, measured here)

Each radius has 600 starts, each 0.25–1 rad from the manifold. Success means converging to a configuration on the *same* piece (within 0.02 rad of its dense trace).

| Start distance | Newton alone | GP step, then Newton | Newton iterations (alone / after GP) | GP step alone: distance left | GP step alone: task residual after / before |
|---|---|---|---|---|---|
| 0.25 rad | 94.2% | **99.5%** | 3 / 2 | 0.008 rad | 0.023 |
| 0.5 rad | 79.0% | **98.3%** | 4 / 2 | 0.008 rad | 0.011 |
| 1.0 rad | 61.3% | **94.3%** | 5 / 2 | 0.008 rad | 0.005 |

![E5](figures/fig_e5_projection.png)
![projection](figures/fig_projection.png)

One GP step (40 µs) lands within about 0.01 rad of the intended piece from as far as 1 rad away. Newton from the raw start drifts to another piece, or outside the limits, up to 39% of the time. Used as a warm start, the paper's field makes projection reliable and cuts the Newton iterations to 2.

## E6: the author's suggestions (periodic loop, and their hyperparameters)

### A. Trace the loop with periodic joints, then cut it at the joint limits
The author suggested this for a real robot. From each q_ref, walk the manifold with joints wrapped to [−π, π] and no limits until the loop closes, then keep the stretches inside the FR3 limits. FR3 joint 6 crosses π, so each wrapped value is mapped to its in-limit equivalent (q + 2πk) before the check. The reference set of pieces comes from dense traces of 300 limit-aware random IK attempts per target. A piece counts as found when its trace lies within 0.03 rad of the method's samples (median distance).

| | In-limit walk (ours) | Periodic loop, then cut (author) |
|---|---|---|
| Loops that close in periodic joint space | — | 100 of 100, median length 12.6 rad |
| In-limit arcs per seed | 1 | median 2 (1–6) |
| Reference pieces found from one seed | 1 (15% of the reference) | median 2 (32%) |
| Targets where one seed's loop contains every piece | — | **0 of 100** |
| Pieces on other loops | — | median 6 (IQR 3–8) |
| Time at β = 0.01 | 35 ms | 121 ms |

The reference set has a median of 8 pieces per target (2–15). The periodic loop also found 3 pieces, over all 100 targets, that the 300 IK attempts missed.

![E6](figures/fig_e6_periodic_loop.png)

- **The author's method finds about twice as many pieces per seed.** One seed gives every arc on its loop, at about 3× the time, because the walk also covers the stretches outside the limits. The arc structure it shows is the same one E2 found.
- **One loop never contains everything.** The rest of the pieces lie on other loops, which are separate IK branches (elbow and wrist flips). So the FR3 self-motion set has two levels: **several loops, each cut into several arcs by the joint limits.** Within a loop, the author's method handles discovery. Discovering every loop, and knowing when they've all been found, is still open.

### B. The author's hyperparameters (ℓ = 1.0, σ = 1e-3) against ours (ℓ = 0.2, σ = 1e-2)
Three sample sets, each from q_ref, over 96–100 targets:
- in-limit arcs at β = 0.5 and β = 0.1, as in E4
- **the author's Fig. 7 setup:** 34 samples spread evenly over the whole periodic loop (β ≈ 0.37 rad, the 34 samples of their Table II), with continuous (unwrapped) joint values so the Euclidean kernel sees one smooth curve

A third setting, ℓ = 2β, is included too. Success for "GP step, then Newton" means landing within 0.02 rad of the dense trace, with angles compared modulo 2π.

| Samples | Settings | ℓ | Distance RMSE [rad] | min φ between samples | φ at 2 rad | Condition number of K | GP step, then Newton, from 1 rad |
|---|---|---|---|---|---|---|---|
| arc, β = 0.5 (n = 8) | ours | 0.2 | **0.040** | 0.85 | 1e-152 | 1.2 | **98.7%** |
| | ℓ = 2β | 1.0 | 0.085 | 1.00 | 9e-7 | 2e4 | 95.7% |
| | author | 1.0 | 0.084 | 1.00 | 9e-7 | 3.5e4 | 96.0% |
| arc, β = 0.1 (n = 37) | ours | 0.2 | **0.0046** | 1.00 | 2e-152 | 5e4 | **95.5%** |
| | ℓ = 2β | 0.2 | **0.0045** | 1.00 | 2e-152 | 5e4 | **95.5%** |
| | author | 1.0 | 0.077 | 1.00 | 9e-7 | **2e7** | 89.1% |
| **full loop, n = 34 (author's setup)** | ours | 0.2 | **0.035** | 0.97 | 1e-152 | 2.8 | 97.0% |
| | ℓ = 2β | 0.74 | 0.057 | 1.00 | 2e-11 | 5e4 | **97.5%** |
| | author | 1.0 | 0.080 | 1.00 | 9e-7 | 7e6 | 97.1% |

![E6 hyperparameters](figures/fig_e6_hyperparameters.png)

- **In the author's own setup, their ℓ works as intended.** Projection reaches the manifold 97.1% of the time from 1 rad, the same as the other settings. A wide ℓ gives a smooth field that reaches further (φ is still about 1e-6 at 2 rad, against 1e-152 for ℓ = 0.2), which suits following gradients to the manifold as in their Fig. 7.
- **Their distances are 2.3× less accurate there** (0.080 against 0.035), and 17× less on densely sampled arcs, where K also becomes close to singular (condition number 2e7) and projection drops to 89%.
- **The right ℓ depends on what the field is for.** For accurate distances, ℓ ≈ 0.2 works across spacings from 0.1 to 0.5 rad. For a wide basin to project from, ℓ around 1 is fine with sparse samples, but it should shrink as samples get denser.

## Findings

1. Both paper errors are confirmed, by finite differences and by the first author: the mean of 1 contradicts Eq. 16, and Eq. 17's sign is wrong.
2. Wrapping joints to [−π, π] hides the real structure. Under FR3 limits the self-motion set has two levels: several loops (IK branches), each cut into arcs by the limits (E2, E6). Tracing the periodic loop and cutting it at the limits (the author's suggestion) finds every arc on one loop. Covering everything still needs a seed per loop, and a way to tell when every loop has been found.
3. Random IK covers poorly even when it respects the joint limits (E1), because most of its solutions land on other pieces. The traversal's advantage holds against a limit-aware baseline.
4. Coverage volume is a misleading metric when samples can land on other pieces (E1). Manifold coverage and max gap should replace it.
5. ℓ depends on the use and the sample spacing (E4, E6). ℓ ≈ 0.2 rad gives the most accurate distances from 0.1 to 0.5 rad spacing. The author's ℓ = 1.0 gives a wider, smoother field that projects just as well in their own sparse full-loop setup, at 2.3–17× the distance error, and it makes K close to singular with dense samples.
6. The field is most useful as a fast warm start for Newton projection (E5).
7. GP cost grows as N³ (E3), so task families and higher-dimensional manifolds need a sparse GP and better sampling.

Findings 2, 6 and 7 point toward the extensions in `~/thesis_concepts.md`: multi-piece / coverage-certified sampling (idea B), uncertainty-driven sampling (idea A) and planner integration (idea C).

## Limitations

- **Arc ends stop short of the joint limits** by up to β. The walk stops at the first step that falls outside them.
- **Singularities aren't handled.** The walk records the smallest singular value but doesn't act on it.
- **The ground truth comes from the method under test:** a traversal with 0.01-rad steps. Every point is verified on the manifold, but the trace isn't an independent check that a whole piece was covered.
- **Some distance-RMSE queries fall outside the joint limits.**
- **There is no comparison against the authors' code,** because the paper doesn't link a public implementation.

## Files

| Path | Content |
|---|---|
| `run_stage1.py` | All experiments and figures |
| `results.json` | Every aggregated number, with metadata |
| `tables/e1_sampling.csv`, `e1_rows.csv` | E1, aggregated and per target |
| `tables/e2_topology.csv` | E2, per target |
| `tables/e3_timing.csv` | E3, per target |
| `tables/e4_distance_field.csv` | E4, aggregated |
| `tables/e5_projection.csv` | E5, aggregated |
| `tables/e6_periodic_loop.csv` | E6 A, per target |
| `tables/e6_author_hyperparameters.csv` | E6 B, aggregated (including the author's full-loop setup) |
| `figures/*.png` | The figures above |
