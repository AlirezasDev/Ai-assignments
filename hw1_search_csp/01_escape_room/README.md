# Escape Room Search — Uniform Cost Search (UCS) & A*

A pure-Python state-space search assignment modeling a locked-room escape puzzle with key-dependent transitions, comparing **Uniform Cost Search (UCS)** against **A\* Search** guided by a relaxed-problem shortest-distance heuristic.

No external dependencies are required — only the Python standard library.

---

## Problem Formulation

- **State:** `(room, has_red_key, has_blue_key)` — tracking keys is required because reaching the same room with different keys unlocks different legal moves (e.g., `S -> B -> D` costs 3 without the red key, while `S -> A -> C -> D` costs 6 with both keys).
- **Initial State:** `(S, False, False)`
- **Keys (auto-collected on entry):** Red key in `C`, Blue key in `D`.
- **Move restrictions:**
  - Edge `D–E` requires the **red key**.
  - Entering `G` from any room requires the **blue key**.
- **Goal Test:** `room == G` (necessarily with the blue key).
- **Action Cost:** Undirected edge weights from [escape_room.json](escape_room.json).

---

## Results Comparison

| Metric | Uniform Cost Search (UCS) | A\* Search | Improvement |
|---|---:|---:|---:|
| **Final Path** | `S -> A -> C -> D -> E -> G` | `S -> A -> C -> D -> E -> G` | Identical |
| **Keys Collected** | `['red', 'blue']` | `['red', 'blue']` | — |
| **Total Cost** | 9 | **9** | Optimal |
| **Expanded Nodes** | 17 | **7** | **−10 (−58.8%)** |

---

## Admissible Heuristic Analysis

The heuristic $h(n)$ is the shortest distance from the current room to `G` in the **relaxed problem** (all key locks removed, original edge costs preserved):

| Room | `S` | `A` | `B` | `C` | `D` | `E` | `G` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **$h(n)$** | 6 | 7 | 5 | 5 | 3 | 2 | 0 |

- **$h(n)$ is admissible** because relaxing key constraints only adds allowed paths without increasing any edge cost, so $h(n) \le h^*(n)$ for every state.
- **$h'(n) = h(n) + 3 \times \text{UncollectedKeys}(n)$ is NOT admissible:** at the initial state `(S, False, False)`, $h'(S) = 6 + 3 \times 2 = 12 > 9 = h^*(S)$.

---

## Files

| File | Description |
|---|---|
| [escape_room.py](escape_room.py) | Complete implementation of `can_move`, `get_successors`, `ucs`, `relaxed_distance`, and `astar` (TODOs 1–5). |
| [escape_room.json](escape_room.json) | Room graph, edge costs, start/goal, and key locations. |
| [ESCAPE_ROOM_REPORT.pdf](ESCAPE_ROOM_REPORT.pdf) | Full Persian report covering search modeling, UCS vs. A\* results, state-space analysis, and heuristic admissibility proofs. |

---

## How to Run

From inside the `hw1_search_csp/01_escape_room/` directory:

```bash
python escape_room.py
```
