# Escape Room (UCS and A*)

This problem models escaping a set of locked rooms with two keys and compares Uniform Cost Search (UCS) against A* using a relaxed-graph heuristic. It only uses the Python standard library.

## Problem setup

- State: `(room, has_red_key, has_blue_key)`. Storing only the room name is not enough because arriving at the same room with different keys changes which moves are legal. For instance, `S -> B -> D` costs 3 without the red key, while `S -> A -> C -> D` costs 6 with both keys.
- Initial state: `(S, False, False)`
- Key pickup (automatic on entry): red key in `C`, blue key in `D`.
- Lock rules: moving between `D` and `E` requires the red key; entering `G` from any room requires the blue key.
- Goal test: `room == G` (which automatically means the blue key has been collected).
- Action cost: undirected edge weights defined in [escape_room.json](escape_room.json).

## Results

| Metric | UCS | A* | Change |
|---|---:|---:|---:|
| Final path | `S -> A -> C -> D -> E -> G` | `S -> A -> C -> D -> E -> G` | Same |
| Keys collected | `['red', 'blue']` | `['red', 'blue']` | Same |
| Total cost | 9 | 9 | Optimal |
| Expanded nodes | 17 | 7 | -10 (-58.8%) |

## Heuristic notes

$h(n)$ is the shortest distance from the current room to `G` in the relaxed graph where all key locks are ignored and edge costs stay the same:

| Room | `S` | `A` | `B` | `C` | `D` | `E` | `G` |
|---|---:|---:|---:|---:|---:|---:|---:|
| $h(n)$ | 6 | 7 | 5 | 5 | 3 | 2 | 0 |

$h(n)$ is admissible because dropping the lock requirements can only add legal paths without raising any edge cost, so $h(n) \le h^*(n)$.

The alternative $h'(n) = h(n) + 3 \times \text{UncollectedKeys}(n)$ is not admissible. At the initial state `(S, False, False)`, $h'(S) = 6 + 3 \times 2 = 12$, which overestimates the true optimal cost of 9.

## Files

- [escape_room.py](escape_room.py): implementations of `can_move`, `get_successors`, `ucs`, `relaxed_distance`, and `astar`.
- [escape_room.json](escape_room.json): graph edges, costs, start/goal rooms, and key locations.
- [ESCAPE_ROOM_REPORT.pdf](ESCAPE_ROOM_REPORT.pdf): Persian write-up covering problem modeling, results, state-space reasoning, and the admissibility proofs.

## Run

From `hw1_search_csp/01_escape_room/`:

```bash
python escape_room.py
```
