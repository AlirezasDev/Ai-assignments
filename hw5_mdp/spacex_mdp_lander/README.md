# SpaceX Autonomous Booster Landing — Exact MDP Controller

An exact, finite **Markov Decision Process (MDP)** guidance and control solution for landing a SpaceX Falcon 9 first-stage booster on the autonomous drone ship *Of Course I Still Love You (OCISLY)* under stochastic crosswinds.

Implemented with fully vectorized **NumPy** Bellman backups and **SciPy** sparse linear algebra (`scipy.sparse.linalg.spsolve`), the repository compares **Value Iteration** against **Policy Iteration** (both sparse-linear and iterative policy evaluation), analyzes fuel-vs-risk trade-offs across six `EnvConfig` scenarios, and includes complete analytical and implementation reports.

> **Disclaimer:** This project models a discrete educational MDP specified for coursework. It should not be interpreted as a real launch-vehicle flight controller.

---

## Highlights

- **Exact MDP formulation** with `18,228` states (default config) and `5` thrust actions under stochastic wind gusts.
- **Six vectorized Dynamic Programming solvers** in [SpaceX_MDP_Lander.ipynb](SpaceX_MDP_Lander.ipynb):
  - `compute_q_values`
  - `value_iteration`
  - `extract_policy`
  - `policy_evaluation_iterative`
  - `policy_evaluation_linear`
  - `policy_iteration`
- **Automated sanity checks** verifying transition distributions, exact agreement between Value Iteration and both Policy Iteration variants (`max |V_VI - V_PI(linear)| = 4.97e-14`, `max |V_VI - V_PI(iterative)| = 1.42e-14`), and Monte Carlo consistency (`V*(s0) = 48.22` vs. empirical mean return `48.70 ± 73.37` over 2,000 episodes).
- **Rich diagnostics & visualizations**: spatial policy/value heatmaps, vertical braking curves, convergence vs. policy stabilization curves, solver runtime scaling, and an animated landing replay.

---

## MDP Formulation

### State Space

Each non-terminal state is a 5-tuple:

$$s = \langle x, y, v_x, v_y, f \rangle$$

- $x \in \{0, \dots, 8\}$: horizontal position (OCISLY landing deck spans $x \in \{3, 4, 5\}$)
- $y \in \{1, \dots, 9\}$: altitude above sea/deck ($y = 0$ triggers touchdown or crash)
- $v_x \in \{-2, -1, 0, +1, +2\}$: horizontal velocity
- $v_y \in \{-3, -2, -1, 0, +1\}$: vertical velocity (negative = descending)
- $f \in \{0, \dots, 8\}$: remaining fuel

Three absorbing terminal states — `LANDED`, `CRASHED`, and `OUT_OF_BOUNDS` — have value $V(s_{\text{term}}) = 0$, giving:

$$|S| = 3 + 9 \times 9 \times 5 \times 5 \times 9 = 18,228$$

### Actions & Dynamics

The controller chooses one of five actions: `COAST`, `MAIN_LOW`, `MAIN_HIGH`, `THRUST_LEFT`, or `THRUST_RIGHT`. When remaining fuel is insufficient for a commanded burn, the environment automatically executes `COAST`.

Under gravity $g = -1$ and stochastic horizontal wind gust $w \in \{-1, 0, +1\}$ with probabilities $(p_{\text{eff}}/2,\; 1 - p_{\text{eff}},\; p_{\text{eff}}/2)$, optimal values satisfy the Bellman optimality equations:

$$Q^*(s, a) = \sum_{s'} T(s, a, s') \left[ R(s, a, s') + \gamma V^*(s') \right], \qquad V^*(s) = \max_{a \in \mathcal{A}} Q^*(s, a)$$

### Reward Structure

| Event | Reward |
|---|---|
| Safe landing (`LANDED`) | $+100 + \beta f'$ |
| Range-safety abort (`OUT_OF_BOUNDS`) | $-60$ |
| Hard crash (`CRASHED`) | $-120$ |
| Per-step flight cost | $r_{\text{living}} - \alpha \cdot c_{\text{fuel}}$ |

---

## Experimental Results

### Six `EnvConfig` Scenarios (Value Iteration, $\theta = 10^{-6}$, 1,500 Monte Carlo Episodes)

Data from [benchmark_results.csv](benchmark_results.csv):

| Configuration | $\gamma$ | $\alpha$ | $\beta$ | Alt. Wind Scaling | Strict $v_x = 0$ | $V^*(s_0)$ | VI Iters | Landed | Crashed | OOB | Mean Fuel Left (Landed) |
|---|---:|---:|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| Baseline (uniform wind, $\|v_x\| \le 1$) | 0.99 | 1.0 | 0.0 | No | No | 48.22 | 14 | 82.0% | 12.6% | 5.4% | 0.42 |
| High fuel cost ($\alpha = 4.0$) | 0.99 | 4.0 | 0.0 | No | No | 27.76 | 14 | 78.9% | 14.3% | 6.9% | 1.37 |
| Low discount ($\gamma = 0.85$) | 0.85 | 1.0 | 0.0 | No | No | 17.69 | 14 | 77.7% | 12.9% | 9.4% | 1.49 |
| Wind altitude scaling | 0.99 | 1.0 | 0.0 | Yes | No | 68.04 | 14 | 91.9% | 4.9% | 3.1% | 0.46 |
| Fuel bonus ($\beta = 3.0$) | 0.99 | 1.0 | 3.0 | No | No | 49.91 | 14 | 80.2% | 14.0% | 5.8% | 1.37 |
| Strict horizontal touchdown | 0.99 | 1.0 | 0.0 | No | Yes | 0.91 | 14 | 56.5% | 29.8% | 13.7% | 0.45 |

### Solver Runtime & Scaling

Data from [scaling_results.csv](scaling_results.csv):

| `max_fuel` | States $\|S\|$ | VI (s) | PI Sparse Linear (s) | PI Iterative (s) | VI Sweeps | PI Sparse Iters | PI Iterative Iters |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10,128 | 0.0285 | 0.0753 | 0.0440 | 10 | 6 | 6 |
| 6 | 14,178 | 0.0314 | 0.1435 | 0.0880 | 12 | 7 | 7 |
| 8 | 18,228 | 0.0469 | 0.1987 | 0.1358 | 14 | 8 | 8 |
| 10 | 22,278 | 0.0675 | 0.2695 | 0.2192 | 16 | 8 | 8 |
| 12 | 26,328 | 0.0869 | 0.3262 | 0.2411 | 18 | 8 | 8 |
| 14 | 30,378 | 0.1151 | 0.4905 | 0.3674 | 20 | 9 | 9 |

---

## Visual Diagnostics

### Default Spatial Policy & Vertical Braking Heatmaps
![Default spatial policy and vertical braking heatmaps](assets/policy_value_heatmaps.png)

### Value Convergence, Policy Stabilization & Solver Scaling
![Value convergence, policy stabilization, and solver scaling](assets/convergence_and_runtime.png)

### Comparative Vertical-Braking Policies
![Comparative vertical-braking policies across baseline, low discount, and high fuel cost](assets/vertical_braking_scenarios.png)

---

## Repository Structure

```text
.
├── SpaceX_MDP_Lander.ipynb      # Executed notebook with all 6 DP solvers, experiments, and animations
├── lander_env.py                # EnvConfig, RocketLanderMDP, MC evaluator, and LanderVisualizer
├── IMPLEMENTATION_REPORT.pdf    # Code architecture and DP implementation walkthrough
├── OUTPUT_REPORT.pdf            # Experimental analysis and answers to all 6 analytical questions
├── benchmark_results.csv        # Machine-readable benchmark table (6 configurations)
├── scaling_results.csv          # Machine-readable solver scaling table
├── requirements.txt             # Pinned Python dependencies
├── assets/                      # Sprites and generated diagnostic figures
│   ├── policy_value_heatmaps.png
│   ├── convergence_and_runtime.png
│   ├── vertical_braking_scenarios.png
│   ├── rocket_sprite.png
│   └── droneship_sprite.png
├── LICENSE                      # MIT License
└── README.md
```

---

## Getting Started

1. Clone the repository and enter this assignment directory:
   ```bash
   git clone https://github.com/AlirezasDev/Ai-assignments.git
   cd Ai-assignments/hw5_mdp/spacex_mdp_lander
   ```

2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   # source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. Launch Jupyter and open `SpaceX_MDP_Lander.ipynb`:
   ```bash
   jupyter notebook SpaceX_MDP_Lander.ipynb
   ```

Keep `lander_env.py` and the `assets/` directory alongside the notebook, as it uses relative paths.

---

## Reports

- **[IMPLEMENTATION_REPORT.pdf](IMPLEMENTATION_REPORT.pdf)** — Vectorized NumPy Bellman backups, absorbing terminal-state handling, iterative vs. sparse linear policy evaluation, and verification summary.
- **[OUTPUT_REPORT.pdf](OUTPUT_REPORT.pdf)** — Full benchmark analysis, plots, and mathematical answers to all six analytical questions (suicide-burn trade-off, intentional range-safety abort, `EnvConfig` comparisons, policy stabilization vs. value convergence, computational scaling & sparsity, and Markov property violations).

---

## License

This project is released under the [MIT License](LICENSE).
