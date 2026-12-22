# Wumpus World Logical Agent

Compares two propositional-logic inference procedures on the same CNF knowledge base across eight fixed 4x4 Wumpus World maps:

- All-Models Checking (Method A): enumerates complete truth assignments to look for a counterexample to `KB |= query`.
- Propositional Resolution (Method B): adds `{¬query}` and resolves clauses until the empty clause is derived or the closure stabilizes.

The inference code only uses the Python standard library; `matplotlib` is used for the static plots.

## Results

All four supplied correctness tests pass for both methods, and the two agents choose identical routes in 8/8 worlds.

| Method | Gold returned | Median time (ms) | Mean time (ms) | Std. dev. (ms) | Median work |
|---|---:|---:|---:|---:|---:|
| All-Models | 1/8 | 35.720 | 181.018 | 274.932 | 22,813.5 assignments |
| Resolution | 1/8 | 4.506 | 4.867 | 4.713 | 3,768 clause pairs |

Based on median reasoning time (`TIMING_REPEATS = 3` per world-method pair), Resolution was about 7.93x faster than All-Models checking.

### Fixed world 1 route

![Fixed world 1 and the two agents' identical route](fixed_world_demo.png)

### Timing and logical work

![Timing distribution and median logical work](benchmark_comparison.png)

### Per-world counts

| World | All-Models assignments | Resolution clause pairs | Moves | Gold returned |
|---:|---:|---:|---:|:---:|
| 1 | 471,981 | 7,448 | 22 | Yes |
| 2 | 188,491 | 8,326 | 14 | No |
| 3 | 169,524 | 10,392 | 16 | No |
| 4 | 5 | 6 | 0 | No |
| 5 | 5 | 6 | 0 | No |
| 6 | 80 | 239 | 4 | No |
| 7 | 37,940 | 4,830 | 12 | No |
| 8 | 7,687 | 2,706 | 8 | No |

## Implemented functions

Completed inside [wampus_world.ipynb](wampus_world.ipynb):

- Method A: `literal_value`, `clause_value`, `all_models_entails`
- Method B: `resolve_pair`, `resolution_entails`

Both track work counters (`entailment_calls`, `assignments_examined` / `clause_pairs`, `resolvents_generated`, `clauses_derived`) and feed the same deterministic BFS safe-frontier agent.

## Files

- [wampus_world.ipynb](wampus_world.ipynb): executed notebook with the environment, CNF KB, both solvers, tests, demo, and benchmark. (Retains the original assignment filename.)
- [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf): design notes for the environment, CNF encoding, both methods, and the shared agent.
- [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf): benchmark discussion and answers to all 14 analysis questions.
- [fixed_world_demo.png](fixed_world_demo.png) and [benchmark_comparison.png](benchmark_comparison.png): figures extracted from the notebook outputs.
- [requirements.txt](requirements.txt): `notebook` and `matplotlib`.

## Run

From `hw3_logic_probability/01_wumpus_world/`:

```bash
pip install -r requirements.txt
jupyter notebook wampus_world.ipynb
```
