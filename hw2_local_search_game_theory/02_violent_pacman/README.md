# Violent Pacman AI

Adversarial game-playing agents for a Pacman variant where the only way to score is to shoot ghosts on randomly generated walled mazes. Pacman starts with 1 bullet and gains another every 10 tiles walked. Each move has a 5-second timeout and episodes stop after 100 steps.

All agents are implemented in [student_assignment.py](student_assignment.py) on top of the unchanged [game.py](game.py) engine:

- Minimax (depth 2): models the two closest living ghosts explicitly as a bounded MIN layer.
- Alpha-Beta pruning: iterative deepening up to depth 3 with move ordering and an internal time margin below the 5-second wrapper limit.
- MCTS (UCT / UCB1): 180 iterations, rollout depth 10, with a rollout policy that takes immediate shots and biases movement based on ammo.
- Heuristic evaluation: combines death penalty, kills, remaining ammo, progress toward the next bullet, adjacent shot chances, Manhattan distance to ghosts weighted by ghost type, and nearby free space via a small BFS.

## Sample comparison

One-episode run on a fixed maze (3 ghosts, 20-step cap). More episodes and seeds are needed for a statistically reliable ranking; see [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) for details.

| Agent | Kills | Score | Steps survived | Tiles travelled | Runtime | Timeouts |
|---|---:|---:|---:|---:|---:|---:|
| Minimax (depth 2) | 3 | 30 | 20 | 20 | 1.318 s | 0 |
| Alpha-Beta (max depth 3) | 2 | 20 | 20 | 18 | 2.401 s | 0 |
| MCTS (180 iters, rollout 10) | 3 | 30 | 20 | 20 | 0.459 s | 0 |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

Interactive menu:

```powershell
python student_assignment.py
```

Run the multi-episode comparison (default is 5 episodes per agent):

```powershell
python student_assignment.py --assess
```

Play manually:

```powershell
python game.py
```

## Reports

- [REPORT.md](REPORT.md): combined summary, evaluation design, comparison, and validation notes.
- [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf): details on Minimax, Alpha-Beta, MCTS, and the evaluation function.
- [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf): sample results and discussion.
