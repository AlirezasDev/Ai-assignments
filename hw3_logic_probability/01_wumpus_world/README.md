# Wumpus World Logical Agent — Propositional Inference Comparison

A propositional-logic **Wumpus World** agent comparing two exact, independent inference engines over a shared CNF knowledge base on eight fixed 4×4 worlds:

- **Method A — All-Models Checking:** exhaustive truth-table / model enumeration searching for a counterexample to `KB ⊨ query`.
- **Method B — Propositional Resolution:** refutation by adding `{¬query}` and deriving the empty clause via clause resolution.

Core inference logic uses only the Python standard library (no SAT solver or external logic library). `matplotlib` is used only for static visualization.

---

## Key Results

All four supplied correctness tests pass for both methods, and both agents select **identical routes in 8/8 worlds**.

| Method | Gold Returned | Median Time (ms) | Mean Time (ms) | Std. Dev. (ms) | Median Work |
|---|---:|---:|---:|---:|---:|
| **All-Models** | 1/8 | 35.720 | 181.018 | 274.932 | 22,813.5 assignments |
| **Resolution** | 1/8 | 4.506 | 4.867 | 4.713 | 3,768 clause pairs |

By median reasoning time across the eight worlds (`TIMING_REPEATS = 3` per world-method pair), **Resolution was ~7.93× faster** than All-Models checking.

### Fixed World 1 — Identical Agent Route
![Fixed world 1 and the two agents' identical route](fixed_world_demo.png)

### Timing Distribution & Logical Work Comparison
![Timing distribution and median logical work](benchmark_comparison.png)

### Per-World Summary

| World | All-Models Assignments | Resolution Clause Pairs | Moves | Gold Returned |
|---:|---:|---:|---:|:---:|
| 1 | 471,981 | 7,448 | 22 | Yes |
| 2 | 188,491 | 8,326 | 14 | No |
| 3 | 169,524 | 10,392 | 16 | No |
| 4 | 5 | 6 | 0 | No |
| 5 | 5 | 6 | 0 | No |
| 6 | 80 | 239 | 4 | No |
| 7 | 37,940 | 4,830 | 12 | No |
| 8 | 7,687 | 2,706 | 8 | No |

---

## Implemented Functions

Completed inside [wampus_world.ipynb](wampus_world.ipynb):

- **Method A (All-Models Checking):** `literal_value`, `clause_value`, `all_models_entails`
- **Method B (Propositional Resolution):** `resolve_pair`, `resolution_entails`

Both methods track detailed work metrics (`entailment_calls`, `assignments_examined` / `clause_pairs`, `resolvents_generated`, `clauses_derived`) and share the exact same deterministic BFS-based safe-frontier agent policy.

---

## Files

| File | Description |
|---|---|
| [wampus_world.ipynb](wampus_world.ipynb) | Completed and executed notebook with environment, CNF KB, both inference engines, correctness tests, fixed-world demo, and 8-world benchmark. |
| [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf) | Architecture and logic walkthrough of the environment, CNF encoding, Method A, Method B, and shared agent. |
| [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf) | Full benchmark analysis, per-world tables, and answers to all 14 analytical questions. |
| [fixed_world_demo.png](fixed_world_demo.png) | Visualization of fixed world 1 and the identical agent route. |
| [benchmark_comparison.png](benchmark_comparison.png) | Reasoning-time and logical-work comparison chart. |
| [requirements.txt](requirements.txt) | Notebook and plotting dependencies (`notebook`, `matplotlib`). |

---

## How to Run

From inside the `hw3_logic_probability/01_wumpus_world/` directory:

```bash
pip install -r requirements.txt
jupyter notebook wampus_world.ipynb
```

---

## Note on Filenames

The directory uses the standard spelling `wumpus_world/`, while the notebook retains the original assignment filename `wampus_world.ipynb`.
