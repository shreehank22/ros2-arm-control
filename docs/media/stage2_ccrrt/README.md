# Stage 2: chance-constrained RRT (CC-RRT) on the FR3

These results come from re-implementing Luders, Kothari and How, *Chance Constrained RRT for Probabilistic Robustness to Environmental Uncertainty* (AIAA GNC 2010), on the 7-DoF Franka FR3. In the paper, a 2-D point mass with known linear dynamics plans among boxes. Here the whole arm plans in joint space, under a tracking-error model identified from tracking logs of the **simulated** FR3 (Gazebo, with this project's PD + gravity-compensation controller; see [fr3_trajectories](../fr3_trajectories/README.md)). No real-robot data is used. The pipeline has four steps:

1. **Tracking-error model.** e = q_meas − q_des is fitted as e_{t+1} = A e_t + c + w, with w ~ N(0, P_w). The mean and covariance are then propagated along each tree edge (eqs. 13–14, 33–34).
2. **Sphere model of the arm.** Each link's collision mesh is covered by 4 spheres (32 in all; link 0 is fixed and left out). Each sphere's centre covariance is J_p P J_pᵀ.
3. **Risk bound.** Every sphere is checked against every axis-aligned box: Δ = Σ_pairs min_faces ½(1 − erf(v̂ / √(2 aᵀ(Σ_p + P_c) a))) (eqs. 38–40). The Offline variant uses tightened constraints instead (eqs. 24–25, 32).
4. **CC-RRT (Algorithm 1).** Each node stores (m, P) and its path risk Δ_max. The planner tries the M nearest nodes, each with probability 1 − Δ_max, and keeps an edge only if every time step satisfies Δ ≤ 1 − p_safe. After every new node it tries a direct connection to the goal.

The code is in [`src/arm_robust`](../../../src/arm_robust). The experiments come from [`run_stage2.py`](run_stage2.py).

```zsh
python3 docs/media/stage2_ccrrt/run_stage2.py                       # everything, about 40 min on 14 cores
python3 docs/media/stage2_ccrrt/run_stage2.py --only E3 --trials 3  # one experiment; results.json is merged
```

Setup:
- **Motion:** from the FR3 ready pose q = (0, −0.785, 0, −2.356, 0, 1.571, 0.785) to the same pose with the base turned by 1.8 rad.
- **Planner:** step 0.2 rad, 0.5 rad/s, 10% goal bias, 5 nearest nodes, at most 2000 iterations, Δt = 0.01 s (the log rate). The root starts at the steady-state error distribution (m∞, P∞).
- **Scenes:**
  - **Simple:** 4 boxes of 4–10 cm, placed on the middle third of the direct swing. The straight path overlaps them by 10 cm, so the planner has to go around.
  - **Cluttered:** those 4 plus 16 boxes scattered over the workspace (20, as in the paper).
  - **Both:** every box keeps 3 cm from the start arm and the goal arm.
- **Two uncertainty settings:**
  - **process:** the FR3's measured tracking noise only, as in the paper's Tables 1–2.
  - **perception:** the same, plus a 1 cm std on every box's position (eqs. 6–7).
- **Evaluation of every path found:**
  - **one simulated execution:** the paper's "safe to goal".
  - **a 200-run Monte Carlo collision rate:** each run samples the AR(1) error along the timed path through real FK, plus one fixed offset per box (in the perception setting).
- **Trials:** 10 planner seeds per row, as in the paper. Run with seed 0.
- **Raw data:** [`results.json`](results.json) holds every number and the scene geometry; [`tables/`](tables) holds the CSVs.
- **Code version:** the results were produced by the code at `bb94ea2`. `results.json` records `22e2281` because the run started before the vectorised risk and this script were committed.

## Changes from the paper

| | Paper | Here | Why |
|---|---|---|---|
| System model | Known LTI double integrator with a feedback law; A + BK in eq. 34 | A, c, P_w identified from 5 tracking logs of the simulated FR3 (Gazebo, PD + gravity compensation; A is diagonal, from per-joint least squares) | The FR3's tracking loop is the closed-loop system. Its error dynamics are what the planner has to predict |
| Model calibration | Not needed | a clipped to 0.999. Then c = (I − A) ē and P_w is rescaled, so that m∞ and diag P∞ equal the measured mean and variance | a ≈ 0.9995 is barely identifiable from 12 s logs, and c / (1 − a) amplifies noise in c 1000× |
| Robot | Point mass in 2-D | 32 spheres. Each box is grown by r on every axis, and the union bound runs over (sphere, box) pairs | A link is a volume. The union bound over pairs keeps the guarantee |
| Constraint map | Linear in the state | Nonlinear FK, linearised: mean p(q + m), covariance J P Jᵀ | The guarantee holds only to first order. E2 measures it against real FK |
| Offline budget | Δ/B with B = number of obstacles | Δ/B with B = spheres × boxes | B must count every pair in the union bound, or the guarantee is lost |
| Root distribution | (x̂₀, P_x₀) with P_x₀ ≠ 0 | (m∞, P∞) | A stationary FR3 still has its steady-state error (e.g. −3.5 mrad bias and 35 mrad std on joint 7) |
| Risk-biased selection (Alg. 1, line 7) | Coin weighted by 1 − Δ_max | The same, with "go on to the next nearest node until one edge is accepted" (after Kuwata et al.). Online mode only | The paper doesn't say whether Offline uses Δ_max, and Offline never computes Δ |
| Goal connection (Alg. 1, line 17) | Simulate to the goal | Uncapped straight steer to the goal from each new node | Lines 5–13 simulate until the sample is reached |
| Partial edges (Alg. 1, line 11) | Keep the feasible part of an edge as intermediate nodes | The whole edge is rejected | Simpler and stricter; it only costs efficiency |
| Execution loop (Alg. 2), cost and branch-and-bound | Re-propagate while executing; prune with cost bounds | Not implemented; we plan once | The tables report the *initial* path, as the paper's do. Execution on the robot is step 2.8 |
| Planning budget | 20 s of tree growth, then the best path | Stop at the first path | Matches the paper's "duration of initial path" column |

## E1: tracking-error model (leave one log out)

Fit on four logs, test on the fifth, rotating through all five. A Gaussian puts 95.4% inside ±2σ.

| joint | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| per-step noise std √P_w (mrad) | 0.043 | 0.043 | 0.044 | 0.041 | 0.154 | 0.146 | 1.58 |
| steady-state std √P∞ (mrad) | 0.96 | 0.96 | 0.99 | 0.92 | 3.44 | 3.26 | 35.3 |
| steady-state mean m∞ (mrad) | −0.32 | −0.26 | 0.01 | −0.30 | −1.22 | −1.47 | −3.45 |
| held-out one-step residuals within ±2√P_w | 98.9% | 97.3% | 98.7% | 97.7% | 99.9% | 99.9% | 99.9% |
| held-out errors within m∞ ± 2√P∞ | 98.9% | 97.4% | 99.4% | 100% | 100% | 100% | 100% |

![E1](figures/fig_e1_noise_growth.png)

- **The model is slightly conservative on every joint** of logs it didn't see, which is the safe side for a risk bound.
- **Uncertainty grows slowly:** from a known start, the std reaches about 40% of its steady value in 1 s, 80% in 5 s and 95% in 10 s (time constant 1/(1 − a²) ≈ 5 s).
- **Joint 7 dominates,** at 35 mrad, 10× the other joints. In simulation this comes from its low gain (Kp = 5) against the 0.2 Nm URDF joint friction, which gives a dead band.

## E2: is the bound an upper bound? (eqs. 38–40)

6 random configurations, each with one random sphere. A box is put at gaps of −1 to 3.5 σ along the sphere's most uncertain axis, either facing one side ("face") or diagonal so two faces matter ("corner"). That makes 72 cases. The bound is compared with 50,000-sample Monte Carlo, sampling the sphere position from N(p, JPJᵀ) ("linearised") and sampling the joint error through real FK.

![E2](figures/fig_e2_bound_vs_mc.png)

- **0 of 72 cases break the bound,** by more than 3 standard errors, in either Monte Carlo.
- **Face cases: the bound is exact** (median bound / measured = 1.0).
- **Corner cases: the bound is about 8× conservative.** Eq. 17 keeps only the best face, so the probability of being inside two half-spaces at once is overestimated.
- **The linearisation doesn't break the guarantee here.** The real-FK and linearised rates agree closely in every case.

## E3 / E4: the paper's Tables 1–2 on the FR3

Every row found a path in 10/10 trials, in both scenes and both settings. "Safe" is the number of single simulated executions that didn't collide (the paper's "safe to goal"). "MC" is the mean 200-run collision rate per path. Clearance is the median over trials of the path's closest approach to any box, under the planner's own grown-box model.

**Simple scene (4 boxes):**

| row | process: safe · MC · clearance | perception (+1 cm): safe · MC · clearance | path duration, perception (s) |
|---|---|---|---|
| Nominal RRT | 10/10 · 0.096 · 1.1 mm | **2/10** · **0.58** · 1.1 mm | 8.1 |
| Offline CC-RRT 0.5 | 10/10 · 0 · 8.1 mm | 10/10 · 0 · 28.4 mm | 10.6 |
| Online CC-RRT 0.5 | 10/10 · 0.048 · 3.9 mm | 7/10 · 0.35 · 5.1 mm | 8.6 |
| Online CC-RRT 0.9 | 10/10 · 0.0035 · 5.4 mm | 10/10 · 0.041 · 17.3 mm | 8.1 |
| Online CC-RRT 0.99 | 10/10 · 0.0005 · 4.3 mm | 10/10 · **0.0035** · 26.8 mm | 10.6 |

**Cluttered scene (20 boxes):**

| row | process: safe · MC · clearance | perception (+1 cm): safe · MC · clearance | path duration, perception (s) |
|---|---|---|---|
| Nominal RRT | 10/10 · 0.070 · 2.6 mm | **4/10** · **0.63** · 2.6 mm | 8.8 |
| Offline CC-RRT 0.5 | 10/10 · 0 · 5.1 mm | 10/10 · 0.001 · 32.4 mm | 10.7 |
| Online CC-RRT 0.5 | 10/10 · 0 · 6.1 mm | 8/10 · 0.35 · 7.0 mm | 10.8 |
| Online CC-RRT 0.9 | 10/10 · 0.0005 · 6.5 mm | 10/10 · 0.076 · 15.4 mm | 8.8 |
| Online CC-RRT 0.99 | 10/10 · 0.002 · 4.4 mm | 10/10 · **0.0015** · 27.3 mm | 10.7 |

![E3](figures/fig_e3_table.png)
![E4](figures/fig_e4_table.png)

Hand paths of trial 0 per row: [simple](figures/fig_e3_paths.png), [cluttered](figures/fig_e4_paths.png).

**Reproduced from the paper:**
- **Nominal RRT ignores the risk.** Under obstacle uncertainty only 2/10 and 4/10 executions are safe (the paper: 1/10), and its paths pass 1–3 mm from the boxes.
- **Higher p_safe gives safer paths.** Online CC-RRT's collision rate falls from 0.35 to 0.04–0.08 to 0.002–0.004 as p_safe goes from 0.5 to 0.9 to 0.99, and its clearance grows from 5–7 mm to 27 mm.
- **Offline at 0.5 behaves like Online at 0.99** (28–32 mm of clearance, collision rate ≤ 0.001), as in the paper's Table 1. The even split of the risk budget over 32 × N pairs is very conservative.
- **Online at 0.99 is safe 10/10 in both scenes.**

**Different from the paper:**
- **Safety costs little time.** Path duration stays at 8–11 s for every row (the paper: 27 → 40 s). A 7-DoF arm can bend around obstacles with little extra motion.
- **Time per node grows only 1.1–1.5× from the simple to the cluttered scene** (the paper: 3–4×). With the risk vectorised over spheres × boxes, forward kinematics dominates the cost. The absolute times (86–343 ms per node) come from 14 parallel workers on a loaded machine, so only the ratios are meaningful.
- **The arm's tracking noise hardly matters** (as simulated). It's 1–3 mm at the hand, so with process noise alone every row is safe 10/10 in single executions. Nominal RRT's true collision rate is still 7–10%, which only the Monte Carlo rate shows.

## E5: uncertain obstacles (paper Sec. VI-C)

Simple scene, P_w / 100, Online CC-RRT 0.99. One box has a 15 mm std (P_a), the others P_a / 200 (about 1 mm). The uncertain box is the one that keeps the risk at the start and goal lowest: as in the paper, it isn't next to the start, so the root stays feasible. Both settings are executed against the uncertain obstacles.

| planned with | found | clearance to the uncertain box | clearance to the other boxes | path duration | MC |
|---|---|---|---|---|---|
| obstacle uncertainty | 10/10 | **44 mm** | 8.5 mm | 7.7 s | **0.0015** |
| process noise only | 10/10 | 23 mm | 3.7 mm | 9.6 s | 0.095 |

![E5](figures/fig_e5_uncertain_obstacles.png)

This reproduces the paper: paths keep well away from the uncertain obstacle and can still pass close to the well-known ones. Planning without the obstacle model gives a 6% collision rate (0.095).

## E6: choosing the goal on the Stage 1 manifold (not in the paper)

The goal pose is the end-effector pose of the goal configuration. The scene is the simple one plus a box 5–15 mm from the goal arm's elbow (and more than 5 cm from the start arm), with 1 cm uncertainty on every box. The Stage 1 traversal (`arm_redundancy.traverse`, β = 0.1) gives 52 configurations on the goal pose's self-motion manifold, and the steady-state risk is computed at each. Three goals are compared, with 10 Online 0.99 plans each:

| goal configuration | risk at the goal | found | path duration | MC |
|---|---|---|---|---|
| random IK, limit-aware and collision-free | 0.097 | **0/10** | — | — |
| lowest risk on the manifold | 4.9e-7 | 10/10 | 10.7 s | 0.002 |
| lowest risk among the third nearest the start | 5.1e-7 | 10/10 | 9.6 s | 0.006 |

![E6](figures/fig_e6_goal_risk.png)

- **Along one pose's manifold the goal risk ranges from 5e-7 to 0.9.** Redundancy decides whether a pose is reachable safely.
- **A collision-free IK solution can still be too risky.** Its own risk, 0.097, is above 1 − p_safe, so CC-RRT can never accept it. Picking the goal on the manifold fixes this.
- **This is one goal pose and one hand-placed box.** The 0/10 also follows from the definition (a goal above the risk limit is unreachable). It's a demonstration of how Stages 1 and 2 combine, not a general result.
- **The random IK goal isn't marked on the figure,** because it lies on a different piece of the manifold from the one traced.

## Findings

1. **CC-RRT carries over to a 7-DoF arm.** With a sphere model, an identified tracking-error model and linearised FK, every qualitative result of the paper's Sec. VI is reproduced (E3–E5), and the bound never failed against real FK (E2).
2. **On the (simulated) FR3, obstacle uncertainty matters far more than tracking noise.** Tracking error is 1–3 mm at the hand, so a 1 cm perception error raises Nominal RRT's collision rate from 0.07–0.10 to about 0.6. On an accurate arm, chance constraints mainly protect against perception error. So P_c (eqs. 6–7), the crudest part of the model, matters most, and it should come from the perception system (Stage 3).
3. **Safety is nearly free here.** Under perception uncertainty, Online 0.99 paths are about 2–2.5 s longer than Nominal ones (8–9 s), against 46% longer paths in the paper.
4. **The per-face bound is exact for one face and about 8× conservative at corners** (E2). Offline's even split is much more conservative again (E3–E4). A tighter bound for corners and narrow gaps is the obvious improvement.
5. **Single-execution success hides risk.** Nominal RRT passed 10/10 executions under process noise while colliding in 7–10% of Monte Carlo runs. Success out of 10 trials is not a safety measure, and a Monte Carlo rate or a bound should be reported instead.
6. **Redundancy and risk interact** (E6): the same pose can be safe or unreachable depending on the arm's configuration. Showing this generally needs many poses, and needs every piece of the manifold to be found (thesis idea B).

## Limitations

- **Simulation only.** The noise model is identified from Gazebo tracking logs with this project's PD controller and its 0.2 Nm URDF joint friction, not from the real FR3. Franka's own controller tracks more tightly, so the real tracking noise is probably smaller still, but that is untested. No CC-RRT path has been executed yet, in Gazebo or on a robot (step 2.8).
- **The obstacle uncertainty (1 cm, 15 mm) is assumed,** not measured from a perception system.
- **Small samples:** 10 trials per row, and one random scene per experiment.
- **The tracking-error model is per joint (diagonal A)** and independent of speed and payload. The logs cover only five trajectories at one speed.
- **Joint 7's dead band is modelled as Gaussian.** It isn't, but E1 shows the Gaussian model is conservative on held-out data.
- **The sphere model overestimates** the links: radii are 4–12.5 cm against an 11 cm link diameter, so all clearances are conservative.
- **Timing was measured on a loaded, shared machine.**

## Files

| Path | Content |
|---|---|
| `run_stage2.py` | All experiments and figures |
| `results.json` | Every aggregated number and every trial, the scene geometry, and metadata |
| `tables/e1_noise_model.csv`, `e1_heldout.csv` | E1, per joint and per held-out log |
| `tables/e2_bound_vs_mc.csv` | E2, all 72 cases |
| `tables/e3_process.csv`, `e3_perception.csv` | E3, one row per planner |
| `tables/e4_process.csv`, `e4_perception.csv` | E4, one row per planner |
| `tables/e5_uncertain_obstacles.csv` | E5 |
| `tables/e6_goal_selection.csv` | E6 |
| `figures/fig_e1_noise_growth.png` | Std growth from a known start, against the measured std |
| `figures/fig_e2_bound_vs_mc.png` | Bound against Monte Carlo |
| `figures/fig_e3_table.png`, `fig_e4_table.png` | Path duration and collision rate per row |
| `figures/fig_e3_paths.png`, `fig_e4_paths.png` | Hand paths of trial 0 per row, top view |
| `figures/fig_e5_uncertain_obstacles.png` | Hand paths with and without the obstacle model |
| `figures/fig_e6_goal_risk.png` | Goal risk along the Stage 1 manifold |
