# AI Assignments

A structured collection of **5 practical Artificial Intelligence homework sets (8 problems)** implemented from scratch in Python, complete with experiments, visualizations, and technical reports.

---

## Homework Overview

### HW1 — Search & Constraint Satisfaction Problems (CSP)

| # | Problem | Core Techniques | Key Result | Files |
|---|---|---|---|---|
| 1 | [Escape Room](hw1_search_csp/01_escape_room/) | Key-dependent state-space search, Uniform Cost Search (UCS), A\* with relaxed-graph admissible heuristic | Optimal cost **9**; A\* cuts expanded nodes from **17 → 7 (−58.8%)** | [Code](hw1_search_csp/01_escape_room/escape_room.py) · [README](hw1_search_csp/01_escape_room/README.md) · [Report](hw1_search_csp/01_escape_room/ESCAPE_ROOM_REPORT.pdf) |
| 2 | [Film Festival Scheduling](hw1_search_csp/02_festival_csp/) | Unary / Binary / Higher-order CSP constraints, Backtracking vs. MRV + LCV + Forward Checking | Attempted assignments **23 → 7 (−69.6%)**, backtracks **2 → 0** | [Code](hw1_search_csp/02_festival_csp/festival_csp.py) · [README](hw1_search_csp/02_festival_csp/README.md) · [Report](hw1_search_csp/02_festival_csp/CSP_REPORT.pdf) |

### HW2 — Local Search & Game Theory

| # | Problem | Core Techniques | Key Result | Files |
|---|---|---|---|---|
| 1 | [Commute Optimizer](hw2_local_search_game_theory/01_commute_optimizer/) | Complete-state routing, loop-free detours & crossover, Hill Climbing, Simulated Annealing, Local Beam Search, Genetic Algorithm | All 4 reach optimum **41.77 min**; Beam Search fastest (**0.0042 s**) | [main.py](hw2_local_search_game_theory/01_commute_optimizer/main.py) · [README](hw2_local_search_game_theory/01_commute_optimizer/README.md) · [Report](hw2_local_search_game_theory/01_commute_optimizer/REPORT.md) |
| 2 | [Violent Pacman AI](hw2_local_search_game_theory/02_violent_pacman/) | Bounded Minimax, iterative-deepening Alpha-Beta pruning, UCT/UCB1 MCTS, BFS-mobility & threat-aware heuristic | MCTS tied top kills (**3**) with lowest runtime (**0.459 s**), 0 timeouts | [Code](hw2_local_search_game_theory/02_violent_pacman/student_assignment.py) · [README](hw2_local_search_game_theory/02_violent_pacman/README.md) · [Report](hw2_local_search_game_theory/02_violent_pacman/REPORT.md) |

### HW3 — Logical Agents & Probability

| # | Problem | Core Techniques | Key Result | Files |
|---|---|---|---|---|
| 1 | [Wumpus World](hw3_logic_probability/01_wumpus_world/) | Propositional CNF KB, All-Models entailment checking, Resolution refutation, safe-frontier BFS agent | Identical routes **8/8** worlds; Resolution **7.93× faster** (median) | [Notebook](hw3_logic_probability/01_wumpus_world/wampus_world.ipynb) · [README](hw3_logic_probability/01_wumpus_world/README.md) · [Analysis](hw3_logic_probability/01_wumpus_world/OUTPUT_ANALYSIS_REPORT.md) |
| 2 | [Spam Detection](hw3_logic_probability/02_spam_detection/) | From-scratch Bag-of-Words, Laplace smoothing, log-sum-exp Multinomial Naive Bayes, validation tuning & log-odds explanations | Test Accuracy **98.86%**, Precision **98.15%**, Recall **97.08%**, F1 **97.61%** | [Notebook](hw3_logic_probability/02_spam_detection/SpamDetection.ipynb) · [README](hw3_logic_probability/02_spam_detection/README.md) · [Analysis](hw3_logic_probability/02_spam_detection/OUTPUT_ANALYSIS_REPORT.md) |

### HW4 — Bayesian Network

| # | Problem | Core Techniques | Key Result | Files |
|---|---|---|---|---|
| 1 | [Commute Arrival Prediction](hw4_bayesian_network/bayesian_network/) | Causal DAG & Kahn's topological sort, Laplace-smoothed CPT learning, exact chain-rule & empirical inference, Prior / Rejection / Likelihood Weighting / Gibbs sampling | Exact posterior matched with max error **0.0001** (Gibbs) & **0.0002** (Rejection) | [bayes_net.py](hw4_bayesian_network/bayesian_network/bayes_net.py) · [inference.py](hw4_bayesian_network/bayesian_network/inference.py) · [sampling.py](hw4_bayesian_network/bayesian_network/sampling.py) · [README](hw4_bayesian_network/bayesian_network/README.md) · [Analysis](hw4_bayesian_network/bayesian_network/OUTPUT_ANALYSIS_REPORT.pdf) |

### HW5 — Markov Decision Processes (MDP)

| # | Problem | Core Techniques | Key Result | Files |
|---|---|---|---|---|
| 1 | [SpaceX Booster Landing](hw5_mdp/spacex_mdp_lander/) | Exact finite MDP (`18,228` states), vectorized Value Iteration, Policy Iteration (sparse linear `spsolve` & iterative eval), Monte Carlo benchmarking | VI & PI agree to **4.97e-14**; **91.9%** landing rate with altitude-scaled wind | [Notebook](hw5_mdp/spacex_mdp_lander/SpaceX_MDP_Lander.ipynb) · [README](hw5_mdp/spacex_mdp_lander/README.md) · [Output Report](hw5_mdp/spacex_mdp_lander/OUTPUT_REPORT.pdf) |

---

## Repository Structure

```text
Ai-assignments/
├── hw1_search_csp/
│   ├── 01_escape_room/              # UCS & A* with relaxed-graph heuristic
│   └── 02_festival_csp/             # Backtracking, MRV, LCV & Forward Checking
├── hw2_local_search_game_theory/
│   ├── 01_commute_optimizer/        # HC, SA, Local Beam Search & Genetic Algorithm
│   └── 02_violent_pacman/           # Minimax, Alpha-Beta & MCTS (UCB1)
├── hw3_logic_probability/
│   ├── 01_wumpus_world/             # All-Models checking & Resolution refutation
│   └── 02_spam_detection/           # Bag-of-Words & Multinomial Naive Bayes
├── hw4_bayesian_network/
│   └── bayesian_network/            # DAG, CPT learning, exact inference & sampling
├── hw5_mdp/
│   └── spacex_mdp_lander/           # Vectorized Value & Policy Iteration for OCISLY
├── .gitignore
├── LICENSE                          # MIT License
└── README.md
```

Each problem directory is self-contained with its own source code/notebook, data or assets, dependencies (`requirements.txt` where applicable), documentation (`README.md`), and technical reports.

---

## License

This repository is licensed under the [MIT License](LICENSE).
