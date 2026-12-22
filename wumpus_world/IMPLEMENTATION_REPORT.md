# Wumpus World Inference — Implementation Report

## 1. Objective and scope

The notebook compares two propositional-logic inference procedures used by the same Wumpus World agent:

- **Method A — All-Models Checking:** enumerate complete truth assignments and search for a counterexample to an entailment query.
- **Method B — Propositional Resolution:** add the negated query and derive a contradiction by clause resolution.

The supplied environment, eight fixed maps, CNF knowledge representation, agent policy, tests, and benchmark were retained. The implementation work was limited to the five TODO functions in the two inference sections. Neither method calls the other.

## 2. Environment and percept model

The environment is a 4×4 grid with 1-based `(row, column)` coordinates, start `(1, 1)`, and gold at `(4, 4)`. The notebook defines eight fixed worlds, each with two pits and one Wumpus. These layouts and their order were not changed.

A square's percepts are determined by its orthogonally adjacent squares:

- `breeze` is true when at least one adjacent square contains a pit.
- `stench` is true when at least one adjacent square contains a Wumpus.
- `glitter` is true at the gold location.

The agent observes a square only when it reaches it. Reaching a square alive establishes that the square contains neither a pit nor a Wumpus.

## 3. CNF knowledge representation

Pit and Wumpus propositions are represented independently. For example, `P_2_3` means that square `(2, 3)` contains a pit and `¬P_2_3` means it does not. One `frozenset` stores a disjunctive clause; the outer set stores a conjunction of clauses.

For an observed square `s` with adjacent squares `N(s)`:

- If there is a breeze, the KB adds the clause `OR(P_n for n in N(s))`.
- If there is no breeze, it adds one negative unit clause for each adjacent square.
- Stench observations produce the corresponding Wumpus clauses.
- The visited square itself is recorded as pit-free and Wumpus-free.

The two hazard knowledge bases are kept separate because the supplied rules contain no relation connecting pit propositions to Wumpus propositions. This reduces the size of each inference problem without changing the entailments required by this assignment.

## 4. Method A — all-models checking

### 4.1 Literal and clause evaluation

`literal_value` obtains the underlying atom with `atom_of`, reads its Boolean value from the model, and negates it for a negative literal. `clause_value` evaluates a disjunction by returning true when at least one literal is true.

### 4.2 Entailment procedure

`all_models_entails`:

1. Reuses the supplied metrics dictionary or creates one, then increments `entailment_calls`.
2. Collects and sorts every distinct atom appearing in the KB clauses or query.
3. Enumerates all Boolean assignments using `product((False, True), repeat=n)`.
4. Counts every assignment in `assignments_examined` and checks whether all KB clauses are true.
5. For each KB model, increments `kb_models_found`; if the query is false in that model, it increments `counterexamples_found` and immediately returns false.
6. Returns true only after all assignments have been examined without finding a counterexample.

The worst-case number of assignments is `2^n` for `n` distinct atoms. The method is exhaustive and does not use the resolution method or an external SAT solver.

## 5. Method B — propositional resolution

### 5.1 Pair resolution

`resolve_pair` searches for complementary literals in two clauses. For every pair `L` and `¬L`, it removes that pair, unions the remaining literals, and passes the result through `make_clause`. Tautological resolvents are discarded; the remaining resolvents are returned as a set.

### 5.2 Refutation procedure

`resolution_entails` copies the KB, adds the unit clause `{¬query}`, and repeatedly resolves unprocessed unordered clause pairs. It tracks processed pairs so the same pair is not recomputed. The required metrics are maintained:

- `entailment_calls`: number of entailment queries.
- `clause_pairs`: number of distinct pairs actually resolved.
- `resolvents_generated`: number of resolvents returned by pair resolution.
- `clauses_derived`: number of genuinely new clauses added to the closure.

If the empty clause is present or is derived, the augmented KB is contradictory and the method returns true. If a complete round adds no new clause, the closure is stable and the method returns false. The method does not call all-models checking.

## 6. Shared logical agent

Only the inference procedure differs between the two agents. They share the same observations, CNF representation, movement policy, and deterministic target selection. An unexplored square is considered safe only when the KB entails both `¬P_cell` and `¬W_cell`. The agent forms the frontier of squares adjacent to visited squares, filters it to proven-safe squares, and uses breadth-first search to select a shortest path to the next target. On observing glitter, it returns to the start with the gold. If no provably safe frontier remains, it returns to the start instead of guessing.

This policy intentionally favors safety over guaranteed exploration. Therefore an agent can be logically correct and still fail to obtain the gold when the available percepts do not prove a safe route.

## 7. Validation and execution

The four supplied inference test cases pass for both methods. The fixed-world demonstration executes, the repeated benchmark completes for all eight layouts, and route assertions confirm that both methods select identical routes in every world. The implementation also handles an already-present empty clause as an immediate contradiction in resolution.

Run the notebook from a Python Jupyter environment. The core logic uses only the Python standard library. Matplotlib is optional and is used only for the static figures.

![Fixed world 1 and the two agents' identical route](fixed_world_demo.png)
