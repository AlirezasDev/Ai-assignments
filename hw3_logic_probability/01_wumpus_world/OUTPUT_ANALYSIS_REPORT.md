# Wumpus World Inference — Output Analysis Report

## 1. Experimental setup

The benchmark used the eight supplied 4×4 worlds without changing their layouts, ordering, start or goal. Both methods used the same CNF encoding and the same deterministic logical-agent policy. Each world-method configuration was run three times (`TIMING_REPEATS = 3`); the notebook records the median timing for that world. The summary below aggregates those eight per-world measurements.

## 2. Correctness and route agreement

All four supplied correctness test cases passed for both inference methods. The fixed-world benchmark then reported:

- **Identical routes:** 8/8 worlds.
- **Gold returned to start:** 1/8 worlds for each method (world 1).
- **Inference disagreements:** none.

In the demonstration on fixed world 1, both methods returned with the gold in 22 moves. The route visualization is included below.

![Fixed world 1 and the two agents' identical route](fixed_world_demo.png)

## 3. Timing and logical work

| Method | Successes | Median reasoning time (ms) | Mean reasoning time (ms) | Std. dev. (ms) | Median work units |
|---|---:|---:|---:|---:|---:|
| All-Models | 1/8 | 35.720 | 181.018 | 274.932 | 22,813.5 assignments |
| Resolution | 1/8 | 4.506 | 4.867 | 4.713 | 3,768 clause pairs |

Using median reasoning times, Resolution was approximately **7.93× faster** than All-Models in this run. The All-Models mean is much larger than its median because some worlds generate substantially more exhaustive model evaluations; this skew also explains its high standard deviation.

The two work metrics are not interchangeable. All-Models counts complete assignments tested, and each assignment requires evaluating the KB. Resolution counts clause pairs; a pair can produce zero, one, or multiple resolvents, and the work also depends on clause size and set operations.

![Timing distribution and median logical work](benchmark_comparison.png)

### Per-world work counts

| World | All-Models assignments | Resolution clause pairs | Moves | Gold returned? |
|---:|---:|---:|---:|---|
| 1 | 471,981 | 7,448 | 22 | Yes |
| 2 | 188,491 | 8,326 | 14 | No |
| 3 | 169,524 | 10,392 | 16 | No |
| 4 | 5 | 6 | 0 | No |
| 5 | 5 | 6 | 0 | No |
| 6 | 80 | 239 | 4 | No |
| 7 | 37,940 | 4,830 | 12 | No |
| 8 | 7,687 | 2,706 | 8 | No |

World 1 required the largest all-models enumeration, while world 3 required the largest number of clause-pair resolutions. Worlds 4 and 5 stopped at the start after only two entailment calls because no adjacent frontier square could be proven safe.

## 4. Answers to the 14 analysis questions

### 1. Entailment

`KB ⊨ query` means every model satisfying all KB clauses makes the query true. `all_models_entails` returns false when it finds a countermodel in which the KB is true and the query is false. If the KB has no model, entailment holds vacuously under classical logic.

### 2. CNF representation

One `frozenset` is one disjunctive clause; the outer `set` is the conjunction of those clauses. In fixed world 1, after observing `(1,2)`, a breeze is present. Its adjacent cells are `(1,1)`, `(1,3)`, and `(2,2)`, so the breeze clause is `P_1_1 ∨ P_1_3 ∨ P_2_2`. The KB separately records the visited square `(1,2)` as safe.

### 3. Method A correctness

Entailment is a universal condition, so one counterexample is enough to disprove it. The method returns true only after checking all assignments and finding no counterexample. This is exhaustive semantic checking, not sampling.

### 4. Method A complexity

With `n` distinct atoms there are `2^n` assignments. The operation count depends on the atoms in the successive queries, how quickly a counterexample is found, and how many frontier safety queries the agent makes. In these results, All-Models examined 471,981 assignments in world 1, 188,491 in world 2, and 169,524 in world 3, but only 5 in each of worlds 4 and 5.

### 5. Method B correctness

The resolution refutation theorem states that `KB ⊨ query` exactly when `KB ∧ ¬query` is unsatisfiable. The method adds the unit clause `{¬query}`. Deriving the empty clause means the augmented KB is contradictory, so the original KB entails the query.

### 6. Resolution termination

If a complete round over all unprocessed clause pairs adds no new clause, the current set is closed under the resolution rule. Repeating the same pair resolutions cannot produce anything new, so the algorithm returns false.

### 7. Behavioral agreement

Yes: both agents selected identical routes in all 8 worlds. All-Models checking and propositional resolution are sound and complete for propositional entailment, so they produce the same entailment decisions. Since target selection and path finding are shared and deterministic, the resulting routes agree even when reasoning times differ.

### 8. Measured performance

All-Models: median **35.720 ms**, mean **181.018 ms**. Resolution: median **4.506 ms**, mean **4.867 ms**. Based on medians, Resolution was approximately **7.93× faster**. The much higher All-Models mean reflects a few expensive worlds, particularly world 1.

### 9. Work metrics

The median work values were 22,813.5 complete assignments for All-Models and 3,768 clause pairs for Resolution. These are useful indicators of search volume but are not equivalent units: one assignment evaluates the KB, while one clause-pair operation can yield zero, one, or several resolvents and incurs work dependent on clause size.

### 10. Agent performance

Each method returned with the gold in 1 of 8 worlds. In the other seven, the agent did not have a provably safe route to an unexplored square and therefore stopped without the gold. This is not necessarily an inference failure. The policy enters a square only after proving both `¬pit` and `¬Wumpus`; it deliberately prefers safety to speculative exploration. No route disagreement or hazardous-square entry was reported.

### 11. Knowledge design

Pit and Wumpus clauses are stored separately because breeze rules mention pits and stench rules mention Wumpuses, with no cross-predicate rule in the supplied KB. Separation would no longer preserve all consequences if a coupling rule were added, such as `Pit(2,3) → Wumpus(2,3)` or an exactly-one-hazard constraint.

### 12. Inconsistent knowledge

A KB containing `{A}` and `{¬A}` has no model. Under classical logic it entails every proposition, including unrelated `B` (principle of explosion). All-Models returns true vacuously because no satisfying KB model can be a counterexample. Resolution derives the empty clause from `{A}` and `{¬A}`.

### 13. Experimental validity

The same eight fixed maps, start and gold locations, percept model, CNF representation, agent policy, and deterministic target selection were used for both methods. Each world-method run was repeated three times. Timing noise may still result from OS scheduling, concurrent processes, CPU load, interpreter warm-up, caching, and garbage collection. The observed standard deviations across per-world median times were 274.932 ms for All-Models and 4.713 ms for Resolution.

### 14. Extension

A useful extension is DPLL-based SAT entailment: check whether `KB ∧ ¬query` is satisfiable using unit propagation and a branching heuristic. The testable hypothesis is that, on larger knowledge bases, DPLL will preserve the same entailment decisions while exploring fewer branches than plain all-models enumeration. It can be evaluated by comparing correctness against the existing methods and recording runtime and branch counts on larger fixed grids.

## 5. Interpretation and limitations

The experiment illustrates the difference between exhaustive model enumeration and refutation by resolution on this particular fixed suite. Resolution had lower median reasoning time and fewer median counted operations, while both methods produced exactly the same routes. The large timing spread for All-Models means the mean alone would overstate its typical per-world latency; the median and per-world table provide useful context.

The agent's 1/8 gold-return rate should not be interpreted as a low inference accuracy score. The agent is intentionally conservative and cannot enter a square until both hazards are ruled out. Several layouts leave it without a provably safe frontier, so it stops rather than risk an unproven move. A separate, more exploratory policy would need its own safety-risk analysis and controlled evaluation.
