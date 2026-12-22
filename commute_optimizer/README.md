# Commute Optimizer — Urban Route & Departure Scheduling via Local Search

A **Complete-State Local Search** system for optimizing time-dependent urban commutes: simultaneously choosing a loop-free directed route $P$ from `Home` to `Uni` and a discrete departure time $t_{\text{start}}$ under dynamic Gaussian rush-hour congestion waves.

> *Note: This folder mirrors the solution from the standalone repository [AlirezasDev/commute-optimizer](https://github.com/AlirezasDev/commute-optimizer).*

---

## Problem Formulation

Each state is a complete commute configuration:

$$x = \langle P, t_{\text{start}} \rangle$$

- $P = \langle v_0, v_1, \dots, v_m \rangle$: continuous, loop-free directed path from `Home` ($v_0$) to `Uni` ($v_m$)
- $t_{\text{start}} \in \mathcal{T} = \{t_{\min} + k \cdot \Delta t \mid k \in \mathbb{N}_0,\; t_{\min} + k \cdot \Delta t \le t_{\max}\}$: discrete departure time

Each directed edge $e = (u, v)$ has a time-dependent traversal time evaluated in a FIFO simulator:

$$\tau(e, t) = t_e^{\text{base}} \times \big(1 + C_e(t)\big)$$

Invalid states (cycles, disconnected paths, or out-of-window departures) receive $f(x) = \infty$.

---

## Implemented Modules (`algorithms/`)

All five required modules preserve their original interfaces:

- **[operators.py](algorithms/operators.py):**
  - `get_neighbors` — departure-time shifts ($\pm\Delta t$) and bounded DFS local route detours, validated for continuity, acyclicity, and time bounds.
  - `crossover` — splices parent routes at shared intermediate junctions and blends departure times, with a safe valid-parent fallback when parents are disjoint.
- **[hill_climbing.py](algorithms/hill_climbing.py):** Steepest-descent Hill Climbing with sideways moves (`max_sideways`), per-restart cycle prevention, and random restarts (`max_restarts`).
- **[simulated_annealing.py](algorithms/simulated_annealing.py):** Exponential cooling ($T_{k+1} = \alpha T_k$) with probabilistic Metropolis acceptance $\exp(-\Delta E / T)$.
- **[beam_search.py](algorithms/beam_search.py):** Local Beam Search tracking $K$ parallel candidates, pooling all successors, and prioritizing distinct route structures to reduce beam collapse.
- **[genetic_algorithm.py](algorithms/genetic_algorithm.py):** Population-based GA using fitness $1/(1+f(x))$, tournament selection, junction crossover, neighbor mutation, and elitism.

---

## Benchmark Results (`toy_graph.json` / `rush_hour.json`)

Default window: `07:45–08:45` (5-minute step), **156** total configurations (12 simple routes × 13 departure times). Exact exhaustive optimum: **`41.7726 min`**.

Data from [benchmark_results.csv](benchmark_results.csv) (5-seed averages, seeds `0–4`):

| Algorithm | Best Cost (min) | Departure | Optimal Path | Avg. Runtime (s) | Avg. Iterations |
|---|---:|---|---|---:|---:|
| **Hill Climbing** | 41.7726 | `08:45` | `Home → B1 → B2 → H2 → Uni` | 0.0186 | 48.8 |
| **Simulated Annealing** | 41.7726 | `08:45` | `Home → B1 → B2 → H2 → Uni` | 0.1629 | 1457.0 |
| **Local Beam Search** | 41.7726 | `08:45` | `Home → B1 → B2 → H2 → Uni` | 0.0042 | 2.2 |
| **Genetic Algorithm** | 41.7726 | `08:45` | `Home → B1 → B2 → H2 → Uni` | 0.2965 | 120.0 |

### Convergence Comparison (`seed = 42`)
![Convergence comparison](convergence_comparison.png)

---

## Directory Structure

```text
commute_optimizer/
├── algorithms/                  # Operators + 4 local search solvers
│   ├── base.py
│   ├── operators.py
│   ├── hill_climbing.py
│   ├── simulated_annealing.py
│   ├── beam_search.py
│   └── genetic_algorithm.py
├── core/                        # Graph, State, congestion waves, FIFO evaluator
├── data/
│   ├── maps/                    # toy_graph, downtown_grid, metropolis_graph
│   └── scenarios/               # rush_hour, dual_peak, cascading_gridlock, flat_plateau, crossover_showcase
├── visualization/               # Route heatmaps, convergence curves, interactive slider
├── config.json                  # Centralized hyperparameters
├── main.py                      # CLI runner for single or all algorithms
├── benchmark.py                 # Multi-seed benchmarking script
├── benchmark_results.csv        # Machine-readable benchmark summary
├── convergence_comparison.png   # Saved convergence plot (seed 42)
├── IMPLEMENTATION_REPORT.md/.pdf
├── OUTPUT_ANALYSIS_REPORT.md/.pdf
├── REPORT.md / report.pdf       # Earlier combined report (retained)
├── requirements.txt
└── README.md
```

---

## How to Run

From inside the `commute_optimizer/` directory:

```bash
pip install -r requirements.txt

# Run all four algorithms and save convergence/route figures
python main.py --algo all --seed 42 --plot-metrics --save-figs

# Reproduce the 5-seed benchmark table
python benchmark.py
```

---

## Reports

- **[IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md)** / **[PDF](IMPLEMENTATION_REPORT.pdf)** — Operator design, validity checks, and solver architecture.
- **[OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md)** / **[PDF](OUTPUT_ANALYSIS_REPORT.pdf)** — Benchmark comparison, convergence plot, hyperparameter sensitivity probes, and answers to all 7 analytical questions.
- **[REPORT.md](REPORT.md)** / **[report.pdf](report.pdf)** — Earlier combined report (retained for completeness).
