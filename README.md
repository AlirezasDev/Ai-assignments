# AI Assignments

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/) [![Jupyter](https://img.shields.io/badge/Notebooks-Jupyter-orange.svg)]() [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

This repository contains my solutions for six practical Artificial Intelligence homework sets (10 problems total), written in Python. Each problem lives in its own folder with the code or notebook, data/assets, a short README, and the accompanying report.

## Contents

### HW1: Search and CSP

| # | Problem | Topics | Main result | Links |
|---|---|---|---|---|
| 1 | [Escape Room](hw1_search_csp/01_escape_room/) | State-space search with keys, UCS, A* with relaxed-graph heuristic | Optimal cost 9; A* expands 7 nodes vs. 17 for UCS (-58.8%) | [code](hw1_search_csp/01_escape_room/escape_room.py) · [README](hw1_search_csp/01_escape_room/README.md) · [report](hw1_search_csp/01_escape_room/ESCAPE_ROOM_REPORT.pdf) |
| 2 | [Film Festival Scheduling](hw1_search_csp/02_festival_csp/) | Unary, binary, and n-ary constraints; Backtracking, MRV, LCV, Forward Checking | 7 attempted assignments vs. 23 (-69.6%), 0 backtracks vs. 2 | [code](hw1_search_csp/02_festival_csp/festival_csp.py) · [README](hw1_search_csp/02_festival_csp/README.md) · [report](hw1_search_csp/02_festival_csp/CSP_REPORT.pdf) |

### HW2: Local Search and Game Theory

| # | Problem | Topics | Main result | Links |
|---|---|---|---|---|
| 1 | [Commute Optimizer](hw2_local_search_game_theory/01_commute_optimizer/) | Complete-state routing, Hill Climbing, Simulated Annealing, Local Beam Search, Genetic Algorithm | All 4 find the optimum (41.77 min); Beam Search is fastest (0.0042 s) | [main.py](hw2_local_search_game_theory/01_commute_optimizer/main.py) · [README](hw2_local_search_game_theory/01_commute_optimizer/README.md) · [report](hw2_local_search_game_theory/01_commute_optimizer/REPORT.md) |
| 2 | [Violent Pacman](hw2_local_search_game_theory/02_violent_pacman/) | Minimax, iterative-deepening Alpha-Beta, MCTS (UCB1), heuristic evaluation | MCTS tied for top kills (3) with the lowest runtime (0.459 s) and 0 timeouts | [code](hw2_local_search_game_theory/02_violent_pacman/student_assignment.py) · [README](hw2_local_search_game_theory/02_violent_pacman/README.md) · [report](hw2_local_search_game_theory/02_violent_pacman/REPORT.md) |

### HW3: Logical Agents and Probability

| # | Problem | Topics | Main result | Links |
|---|---|---|---|---|
| 1 | [Wumpus World](hw3_logic_probability/01_wumpus_world/) | CNF knowledge base, model checking, propositional resolution, BFS agent | Identical routes in 8/8 worlds; Resolution is 7.93x faster (median) | [notebook](hw3_logic_probability/01_wumpus_world/wampus_world.ipynb) · [README](hw3_logic_probability/01_wumpus_world/README.md) · [analysis](hw3_logic_probability/01_wumpus_world/OUTPUT_ANALYSIS_REPORT.md) |
| 2 | [Spam Detection](hw3_logic_probability/02_spam_detection/) | Bag of Words, Laplace smoothing, Multinomial Naive Bayes, validation tuning | Test accuracy 98.86%, precision 98.15%, recall 97.08%, F1 97.61% | [notebook](hw3_logic_probability/02_spam_detection/SpamDetection.ipynb) · [README](hw3_logic_probability/02_spam_detection/README.md) · [analysis](hw3_logic_probability/02_spam_detection/OUTPUT_ANALYSIS_REPORT.md) |

### HW4: Bayesian Network

| # | Problem | Topics | Main result | Links |
|---|---|---|---|---|
| 1 | [Commute Arrival Prediction](hw4_bayesian_network/bayesian_network/) | DAG & Kahn's topological sort, Laplace-smoothed CPTs, exact and empirical inference, sampling | Max posterior error 0.0001 (Gibbs) and 0.0002 (Rejection) at 20,000 samples | [bayes_net.py](hw4_bayesian_network/bayesian_network/bayes_net.py) · [inference.py](hw4_bayesian_network/bayesian_network/inference.py) · [sampling.py](hw4_bayesian_network/bayesian_network/sampling.py) · [README](hw4_bayesian_network/bayesian_network/README.md) · [analysis](hw4_bayesian_network/bayesian_network/OUTPUT_ANALYSIS_REPORT.pdf) |

### HW5: Markov Decision Processes

| # | Problem | Topics | Main result | Links |
|---|---|---|---|---|
| 1 | [SpaceX Booster Landing](hw5_mdp/spacex_mdp_lander/) | Finite MDP (18,228 states), vectorized Value Iteration, Policy Iteration (sparse linear and iterative) | VI and PI agree to 4.97e-14; 91.9% landing rate with altitude-scaled wind | [notebook](hw5_mdp/spacex_mdp_lander/SpaceX_MDP_Lander.ipynb) · [README](hw5_mdp/spacex_mdp_lander/README.md) · [report](hw5_mdp/spacex_mdp_lander/OUTPUT_REPORT.pdf) |

### HW6: Reinforcement Learning

| # | Problem | Topics | Main result | Links |
|---|---|---|---|---|
| 1 | [Smart Traffic Lights](hw6_rl/01_traffic_lab/) | Tabular Q-Learning, Linear Approximate Q-Learning (basic/improved), DQN vs. DQN-Linear, FIFO fairness bonus | DQN (-1.384) and Linear Improved (-1.427) solve Large; Fair agent cuts overdue car-ticks by 99.5% | [agents.py](hw6_rl/01_traffic_lab/agents.py) · [bonus_fairness.py](hw6_rl/01_traffic_lab/bonus_fairness.py) · [README](hw6_rl/01_traffic_lab/README.md) · [analysis](hw6_rl/01_traffic_lab/OUTPUT_ANALYSIS_REPORT.md) |
| 2 | [Four Rooms Q-Learning](hw6_rl/02_four_rooms/) | Tabular Q-Learning, off-policy Exploration-Skill, semi-Markov Action-Skill (multi-step backups) | Exploration-Skill speeds up width-4 discovery 4.2x (100% greedy); Action-Skill discovers width-8 goal in 5/6 seeds | [notebook](hw6_rl/02_four_rooms/four_rooms_q_learning.ipynb) · [README](hw6_rl/02_four_rooms/README.md) · [analysis](hw6_rl/02_four_rooms/OUTPUT_ANALYSIS_REPORT.md) |

## Layout

```text
Ai-assignments/
├── hw1_search_csp/
│   ├── 01_escape_room/
│   └── 02_festival_csp/
├── hw2_local_search_game_theory/
│   ├── 01_commute_optimizer/
│   └── 02_violent_pacman/
├── hw3_logic_probability/
│   ├── 01_wumpus_world/
│   └── 02_spam_detection/
├── hw4_bayesian_network/
│   └── bayesian_network/
├── hw5_mdp/
│   └── spacex_mdp_lander/
├── hw6_rl/
│   ├── 01_traffic_lab/
│   └── 02_four_rooms/
├── .gitignore
├── LICENSE
└── README.md
```

Each folder can be run on its own. Folders that need third-party packages include a `requirements.txt`.

## License

Released under the [MIT License](LICENSE).

## License & Contact

- **License:** [MIT](LICENSE)
- **Author:** [Alireza Sepehri](https://github.com/AlirezasDev) · [LinkedIn](https://www.linkedin.com/in/alsep/) · [alsep.ir](https://alsep.ir)
