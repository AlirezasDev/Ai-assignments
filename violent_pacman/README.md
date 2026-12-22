# Violent Pacman AI — Minimax, Alpha-Beta & MCTS

An adversarial game-playing AI assignment where Pacman earns points solely by eliminating ghosts on randomly generated walled mazes (starting with 1 bullet and gaining +1 every 10 tiles traversed), subject to a **5-second per-move timeout** and a **100-step episode cap**.

Implemented in [student_assignment.py](student_assignment.py) on top of the unchanged [game.py](game.py) engine:

- **Minimax** (depth 2) with bounded adversarial ghost responses (two closest living ghosts modeled explicitly).
- **Alpha-Beta Pruning** with iterative deepening up to depth 3, move ordering, and internal deadline safety margin.
- **Monte Carlo Tree Search (UCT / UCB1)** with 180 iterations, rollout depth 10, and a threat-aware shooting/movement rollout policy.
- **Shared Heuristic Evaluation** combining survival penalty, ghost kills, ammo count & progress toward the next bullet, shooting opportunities, Manhattan distance to ghosts, ghost-behavior danger weights, and local BFS mobility.

---

## Sample Performance Comparison

Single fixed-maze sample (3 ghosts, 20-step cap; see [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) for limitations and timing notes):

| Agent | Kills | Score | Steps Survived | Tiles Travelled | Episode Runtime | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| **Minimax** (depth 2) | 3 | 30 | 20 | 20 | 1.318 s | 0 |
| **Alpha-Beta** (max depth 3) | 2 | 20 | 20 | 18 | 2.401 s | 0 |
| **MCTS** (180 iters, rollout 10) | 3 | 30 | 20 | 20 | **0.459 s** | 0 |

---

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the Agents

Run the interactive menu:

```powershell
python student_assignment.py
```

Run the multi-episode assessment for all three agents (defaults to 5 episodes per agent):

```powershell
python student_assignment.py --assess
```

Run the human-playable game directly:

```powershell
python game.py
```

The per-move timeout in the assignment wrapper is 5 seconds. Minimax and Alpha-Beta use bounded depth and internal deadlines (Alpha-Beta retains the last completed iterative-deepening result); MCTS also stops its iteration loop before the deadline.

---

## Reports

- **[REPORT.md](REPORT.md)** — Combined implementation summary, evaluation design, sample comparison, and validation.
- **[IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md)** / **[PDF](IMPLEMENTATION_REPORT.pdf)** — Detailed architecture of Minimax, Alpha-Beta, MCTS, and the heuristic evaluation function.
- **[OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md)** / **[PDF](OUTPUT_ANALYSIS_REPORT.pdf)** — Sample performance comparison and discussion.
