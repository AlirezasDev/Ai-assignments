# SpaceX Autonomous Booster Landing (MDP)

An exact, finite Markov Decision Process (MDP) controller for landing a Falcon 9 first-stage booster on the OCISLY drone ship under stochastic crosswinds. The dynamic programming solvers are implemented with vectorized NumPy Bellman backups and SciPy sparse linear solves (`scipy.sparse.linalg.spsolve`).

This is the finite educational MDP defined by the assignment, not a real launch-vehicle controller.

## Problem formulation

Each non-terminal state is a 5-tuple $s = \langle x, y, v_x, v_y, f \rangle$:

- $x \in \{0, \dots, 8\}$: horizontal position (landing deck spans $x \in \{3, 4, 5\}$)
- $y \in \{1, \dots, 9\}$: altitude above sea/deck ($y = 0$ triggers landing or crash)
- $v_x \in \{-2, -1, 0, +1, +2\}$: horizontal velocity
- $v_y \in \{-3, -2, -1, 0, +1\}$: vertical velocity (negative = descending)
- $f \in \{0, \dots, 8\}$: remaining fuel

With three absorbing terminal states (`LANDED`, `CRASHED`, `OUT_OF_BOUNDS`, all with $V(s_{\text{term}}) = 0$), the default state space has $|S| = 3 + 9 \times 9 \times 5 \times 5 \times 9 = 18,228$ states.

The five actions are `COAST`, `MAIN_LOW`, `MAIN_HIGH`, `THRUST_LEFT`, and `THRUST_RIGHT` (insufficient fuel falls back to `COAST`). Under gravity $g = -1$ and crosswind $w \in \{-1, 0, +1\}$ with probabilities $(p_{\text{eff}}/2, 1 - p_{\text{eff}}, p_{\text{eff}}/2)$, the Bellman optimality equations are:

$$Q^*(s, a) = \sum_{s'} T(s, a, s') \left[ R(s, a, s') + \gamma V^*(s') \right], \qquad V^*(s) = \max_{a \in \mathcal{A}} Q^*(s, a)$$

Rewards:

| Event | Reward |
|---|---|
| Safe landing (`LANDED`) | $+100 + \beta f'$ |
| Abort (`OUT_OF_BOUNDS`) | $-60$ |
| Crash (`CRASHED`) | $-120$ |
| Per-step flight cost | $r_{\text{living}} - \alpha \cdot c_{\text{fuel}}$ |

## Implemented solvers

Completed inside [SpaceX_MDP_Lander.ipynb](SpaceX_MDP_Lander.ipynb): `compute_q_values`, `value_iteration`, `extract_policy`, `policy_evaluation_iterative`, `policy_evaluation_linear`, and `policy_iteration`.

Value Iteration agrees with Policy Iteration (sparse linear) to `4.97e-14` and with iterative evaluation to `1.42e-14`. Over 2,000 Monte Carlo episodes, the mean discounted return is `48.70 +/- 73.37` compared to `V*(s0) = 48.22`.

## Benchmark results

### Six `EnvConfig` scenarios (Value Iteration, $\theta = 10^{-6}$, 1,500 episodes)

Source: [benchmark_results.csv](benchmark_results.csv).

| Configuration | $\gamma$ | $\alpha$ | $\beta$ | Alt. wind scaling | Strict $v_x = 0$ | $V^*(s_0)$ | VI iters | Landed | Crashed | OOB | Mean fuel left |
|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| Baseline (uniform wind, $\|v_x\| \le 1$) | 0.99 | 1.0 | 0.0 | No | No | 48.22 | 14 | 82.0% | 12.6% | 5.4% | 0.42 |
| High fuel cost ($\alpha = 4.0$) | 0.99 | 4.0 | 0.0 | No | No | 27.76 | 14 | 78.9% | 14.3% | 6.9% | 1.37 |
| Low discount ($\gamma = 0.85$) | 0.85 | 1.0 | 0.0 | No | No | 17.69 | 14 | 77.7% | 12.9% | 9.4% | 1.49 |
| Wind altitude scaling | 0.99 | 1.0 | 0.0 | Yes | No | 68.04 | 14 | 91.9% | 4.9% | 3.1% | 0.46 |
| Fuel bonus ($\beta = 3.0$) | 0.99 | 1.0 | 3.0 | No | No | 49.91 | 14 | 80.2% | 14.0% | 5.8% | 1.37 |
| Strict horizontal touchdown | 0.99 | 1.0 | 0.0 | No | Yes | 0.91 | 14 | 56.5% | 29.8% | 13.7% | 0.45 |

### Runtime scaling

Source: [scaling_results.csv](scaling_results.csv).

| `max_fuel` | States $\|S\|$ | VI (s) | PI sparse linear (s) | PI iterative (s) | VI sweeps | PI sparse iters | PI iterative iters |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10,128 | 0.0285 | 0.0753 | 0.0440 | 10 | 6 | 6 |
| 6 | 14,178 | 0.0314 | 0.1435 | 0.0880 | 12 | 7 | 7 |
| 8 | 18,228 | 0.0469 | 0.1987 | 0.1358 | 14 | 8 | 8 |
| 10 | 22,278 | 0.0675 | 0.2695 | 0.2192 | 16 | 8 | 8 |
| 12 | 26,328 | 0.0869 | 0.3262 | 0.2411 | 18 | 8 | 8 |
| 14 | 30,378 | 0.1151 | 0.4905 | 0.3674 | 20 | 9 | 9 |

## Figures

### Spatial policy and vertical braking heatmaps
![Default spatial policy and vertical braking heatmaps](assets/policy_value_heatmaps.png)

### Convergence, policy stabilization, and runtime scaling
![Value convergence, policy stabilization, and solver scaling](assets/convergence_and_runtime.png)

### Vertical braking across scenarios
![Comparative vertical-braking policies across baseline, low discount, and high fuel cost](assets/vertical_braking_scenarios.png)

## Files

- [SpaceX_MDP_Lander.ipynb](SpaceX_MDP_Lander.ipynb): executed notebook with the six DP solvers, sanity checks, experiments, plots, and animation.
- [lander_env.py](lander_env.py): `EnvConfig`, `RocketLanderMDP`, Monte Carlo evaluator, and `LanderVisualizer`.
- [IMPLEMENTATION_REPORT.pdf](IMPLEMENTATION_REPORT.pdf): code architecture and DP implementation notes.
- [OUTPUT_REPORT.pdf](OUTPUT_REPORT.pdf): benchmark discussion and answers to all 6 analytical questions.
- [benchmark_results.csv](benchmark_results.csv) and [scaling_results.csv](scaling_results.csv): experiment data.
- [requirements.txt](requirements.txt): pinned Python dependencies.
- [assets/](assets/): sprites and generated figures.

## Run

```bash
git clone https://github.com/AlirezasDev/Ai-assignments.git
cd Ai-assignments/hw5_mdp/spacex_mdp_lander

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook SpaceX_MDP_Lander.ipynb
```

Keep `lander_env.py` and `assets/` alongside the notebook, since it uses relative paths.
