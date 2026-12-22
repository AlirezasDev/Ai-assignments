# AI Assignments

A collection of practical Artificial Intelligence assignments implemented from scratch in Python, complete with experiments, visualizations, and technical reports.

---

## Assignments

| Directory | Topic | Core Techniques | Key Artifacts |
|---|---|---|---|
| [spacex_mdp_lander/](spacex_mdp_lander/) | **SpaceX Autonomous Booster Landing (MDP)** | Exact finite MDP, vectorized Value Iteration, Policy Iteration (sparse linear `spsolve` & iterative evaluation), Monte Carlo benchmarking | [Notebook](spacex_mdp_lander/SpaceX_MDP_Lander.ipynb) · [Implementation Report](spacex_mdp_lander/IMPLEMENTATION_REPORT.pdf) · [Output Report](spacex_mdp_lander/OUTPUT_REPORT.pdf) |
| [bayesian_network/](bayesian_network/) | **Commute Arrival Prediction (Bayesian Network)** | Causal DAG & Kahn's topological sort, Laplace-smoothed CPT learning, exact chain-rule & empirical inference, Prior / Rejection / Likelihood Weighting / Gibbs sampling | [bayes_net.py](bayesian_network/bayes_net.py) · [inference.py](bayesian_network/inference.py) · [sampling.py](bayesian_network/sampling.py) · [Implementation Report](bayesian_network/IMPLEMENTATION_REPORT.pdf) · [Output Analysis](bayesian_network/OUTPUT_ANALYSIS_REPORT.pdf) |
| [wumpus_world/](wumpus_world/) | **Wumpus World Logical Agent** | Propositional CNF KB, All-Models entailment checking, Propositional Resolution refutation, deterministic safe-frontier BFS agent | [Notebook](wumpus_world/wampus_world.ipynb) · [Implementation Report](wumpus_world/IMPLEMENTATION_REPORT.md) · [Output Analysis](wumpus_world/OUTPUT_ANALYSIS_REPORT.md) |
| [spam_detection/](spam_detection/) | **Spam Detection (Probability & Naive Bayes)** | From-scratch Bag-of-Words, Laplace smoothing, log-sum-exp Multinomial Naive Bayes, validation tuning, error & log-odds analysis | [Notebook](spam_detection/SpamDetection.ipynb) · [Implementation Report](spam_detection/IMPLEMENTATION_REPORT.md) · [Output Analysis](spam_detection/OUTPUT_ANALYSIS_REPORT.md) |
| [commute_optimizer/](commute_optimizer/) | **Commute Optimizer (Local Search)** | Complete-state formulation, loop-free detour & crossover operators, Hill Climbing, Simulated Annealing, Local Beam Search, Genetic Algorithm | [main.py](commute_optimizer/main.py) · [benchmark.py](commute_optimizer/benchmark.py) · [Report](commute_optimizer/REPORT.md) |
| [violent_pacman/](violent_pacman/) | **Violent Pacman AI (Adversarial Search & MCTS)** | Bounded Minimax, iterative-deepening Alpha-Beta pruning, UCT/UCB1 Monte Carlo Tree Search, BFS-mobility & threat-aware heuristic | [student_assignment.py](violent_pacman/student_assignment.py) · [game.py](violent_pacman/game.py) · [Report](violent_pacman/REPORT.md) |
| [festival_csp/](festival_csp/) | **Film Festival Scheduling (CSP)** | Unary / Binary / Higher-order constraints, Backtracking vs. MRV + LCV + Forward Checking | [festival_csp.py](festival_csp/festival_csp.py) · [Report](festival_csp/CSP_REPORT.pdf) |
| [escape_room/](escape_room/) | **Escape Room (UCS & A\* Search)** | Key-dependent state-space modeling, Uniform Cost Search, A\* with relaxed-graph admissible heuristic | [escape_room.py](escape_room/escape_room.py) · [Report](escape_room/ESCAPE_ROOM_REPORT.pdf) |

---

## Repository Structure

```text
Ai-assignments/
├── spacex_mdp_lander/       # Falcon 9 booster landing MDP controller & reports
├── bayesian_network/        # Commute Bayesian network, inference & sampling
├── wumpus_world/            # Wumpus World propositional logic agents & benchmark
├── spam_detection/          # BoW + Multinomial Naive Bayes spam classifier
├── commute_optimizer/       # Time-dependent urban routing via Local Search
├── violent_pacman/          # Minimax, Alpha-Beta & MCTS agents for Pacman
├── festival_csp/            # Film festival CSP scheduler (Backtracking, MRV/LCV/FC)
├── escape_room/             # Locked-room escape with UCS & A* search
├── .gitignore
├── LICENSE                  # MIT License
└── README.md
```

Each assignment directory is self-contained with its own code, data/assets, dependencies (`requirements.txt`), documentation (`README.md`), and PDF reports.

---

## License

This repository is licensed under the [MIT License](LICENSE).
