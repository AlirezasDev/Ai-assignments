"""
sampling.py  --  Student exercise (part 3: approximate inference by sampling)
=============================================================================
Load the Bayesian network saved by bayes_net.py (bayes_net.json) and estimate
probabilities by SAMPLING instead of exact enumeration.

Variables and ALL their possible values (exact spelling, case matters in the CSV)
------------------------------------------------------------------------------
day_type      Weekday | Weekend                 day of the week
weather       Clear | Rainy | Snowy             weather this morning
bedtime       Early | Normal | Late             when Sam went to sleep last night
                                                  Early  = before ~10 PM
                                                  Normal = ~10 PM to midnight
                                                  Late   = after midnight
wake_time     Early | Normal | Late             when Sam got up, compared with usual
                                                  Early  = earlier than usual
                                                  Normal = at the usual time
                                                  Late   = overslept / later than usual
car_trouble   Yes | No                          car won't start, flat tyre, ...
traffic       Low | Mid | High                  traffic on the route (maps app)
commute_time  Short | Medium | Long            how long the drive took, compared with usual
                                                  (the drive only, not when Sam left)
arrival_hour  6AM | 7AM | 8AM                   the result: hour Sam arrives at work

Run bayes_net.py first to create bayes_net.json. Then just run:

    python sampling.py

There is NO input to type. The program uses the PRELOADED QUERY defined just
below the imports (you may change it, but do not need to). It runs all four
methods on that query with the same number of samples and the same seed, and
prints each estimate next to the exact answer, with how long each took.

You implement four sampling methods (TODO 8 to 11). Everything else (loading
the network, turning samples into probabilities, the exact answer for
comparison, the printing) is provided.

Methods: prior, rejection, likelihood, gibbs

Return formats expected from your functions (so the provided code can use them):
    prior_sampling      -> list of full assignments  [{var: state, ...}, ...]
    rejection_sampling  -> list of accepted full assignments
    likelihood_weighting-> list of (full assignment, weight) pairs
    gibbs_sampling      -> list of full assignments (after burn-in)
"""

import json
import random
import time
from itertools import product

NETWORK_FILE = "bayes_net.json"

# ---------------------------------------------------------------------------
# PRELOADED QUERY: P(target | evidence), estimated with every method.
# ---------------------------------------------------------------------------
# "Sam's drive was long and it is snowy: was it car trouble?"
# Snow already explains a long drive, so this is an explaining-away query.
PRELOADED_QUERY = {
    "target": "car_trouble",
    "evidence": {"commute_time": "Long", "weather": "Snowy"},
}
N_SAMPLES = 20000   # samples drawn by each method
SEED = 1            # same seed for every method, so runs can be repeated


# ===========================================================================
# Provided helpers
# ===========================================================================
def load_network(path=NETWORK_FILE):
    """
    Return (structure, states, cpts).
      structure[node]                  -> list of parent names
      states[node]                     -> list of the node's states
      cpts[node][parent_states][state] -> probability  (parent_states: tuple, () for roots)
    """
    try:
        with open(path) as f:
            data = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"{path} not found. Run `python bayes_net.py` first.")
    structure = data["structure"]
    states = data["states"]
    cpts = {
        node: {tuple(row["parents"]): {s: p for s, p in row["probs"]} for row in rows}
        for node, rows in data["cpts"].items()
    }
    return structure, states, cpts


def topological_order(structure):
    """Nodes ordered so that every parent comes before its children."""
    order, done = [], set()
    while len(order) < len(structure):
        for node, parents in structure.items():
            if node not in done and all(p in done for p in parents):
                order.append(node)
                done.add(node)
    return order


def children_of(structure):
    """{node: [its children]}"""
    kids = {n: [] for n in structure}
    for child, parents in structure.items():
        for p in parents:
            kids[p].append(child)
    return kids


def local_prob(node, state, assignment, cpts, structure):
    """P(node = state | parents(node)), with the parents' values read from `assignment`."""
    pa = tuple(assignment[p] for p in structure[node])
    return cpts[node][pa][state]


def sample_from(dist, rng):
    """Draw one state from {state: probability}."""
    states, probs = zip(*dist.items())
    return rng.choices(states, weights=probs, k=1)[0]


# ===========================================================================
# TODO 8 - Prior sampling
# ===========================================================================
def prior_sampling(n, cpts, structure, states, rng):
    """
    TODO 8: Generate n full samples from the network, ignoring any evidence.

    For each sample:
      - go through the nodes in topological order (use topological_order),
      - for each node, look up its distribution given the values already
        sampled for its parents (cpts[node][parent_tuple]),
      - draw a state with sample_from(dist, rng).

    Return a list of n dicts {variable: state}.
    """
    order = topological_order(structure)
    samples = []
    for _ in range(n):
        assignment = {}
        for node in order:
            parent_values = tuple(assignment[parent] for parent in structure[node])
            distribution = cpts[node][parent_values]
            assignment[node] = sample_from(distribution, rng)
        samples.append(assignment)
    return samples


# ===========================================================================
# TODO 9 - Rejection sampling
# ===========================================================================
def rejection_sampling(n, evidence, cpts, structure, states, rng):
    """
    TODO 9: Generate samples with prior sampling and keep only those that
    agree with the evidence.

    Keep drawing prior samples until you have drawn n of them in total, and
    return only the ones whose values match every {var: state} in `evidence`.
    (The returned list is usually shorter than n. Why? What happens when the
    evidence is very rare?)

    Return a list of accepted full assignments.
    """
    candidates = prior_sampling(n, cpts, structure, states, rng)
    return [
        sample for sample in candidates
        if all(sample.get(variable) == value for variable, value in evidence.items())
    ]


# ===========================================================================
# TODO 10 - Likelihood weighting
# ===========================================================================
def likelihood_weighting(n, evidence, cpts, structure, states, rng):
    """
    TODO 10: Generate n weighted samples. No sample is thrown away.

    For each sample:
      - weight = 1.0
      - go through the nodes in topological order:
          * if the node is in `evidence`: set it to the observed state and
            multiply the weight by P(node = state | its parents)
            (use local_prob),
          * otherwise: sample it from its distribution given its parents.

    Return a list of (assignment, weight) pairs.
    """
    order = topological_order(structure)
    weighted_samples = []
    for _ in range(n):
        assignment = {}
        weight = 1.0
        for node in order:
            parent_values = tuple(assignment[parent] for parent in structure[node])
            distribution = cpts[node][parent_values]
            if node in evidence:
                observed = evidence[node]
                assignment[node] = observed
                weight *= distribution[observed]
            else:
                assignment[node] = sample_from(distribution, rng)
        weighted_samples.append((assignment, weight))
    return weighted_samples


# ===========================================================================
# TODO 11 - Gibbs sampling
# ===========================================================================
def gibbs_sampling(n, evidence, cpts, structure, states, rng, burn_in=200):
    """
    TODO 11: Generate n samples with a Markov chain that keeps the evidence fixed.

      1. Start from a full assignment: evidence variables fixed to their
         observed states, every other variable set to a random state.
      2. Repeat (burn_in + n) times:
           for each NON-evidence variable X (in any order):
               for every state x of X, compute the score
                   P(X = x | parents(X)) * product over children C of X of
                                           P(C = its current state | parents(C))
                   (with the other variables at their current values;
                    use local_prob and children_of)
               normalise the scores into a distribution and resample X from it.
           After burn-in, store a copy of the current assignment.

    Return a list of n full assignments (the samples after burn-in).
    """
    if n < 0 or burn_in < 0:
        raise ValueError("n and burn_in must be non-negative")
    for variable, value in evidence.items():
        if variable not in states or value not in states[variable]:
            raise ValueError(f"Invalid evidence: {variable}={value}")

    order = topological_order(structure)
    children = children_of(structure)
    non_evidence = [node for node in order if node not in evidence]
    assignment = {
        node: (evidence[node] if node in evidence else rng.choice(states[node]))
        for node in order
    }

    samples = []
    for iteration in range(burn_in + n):
        for node in non_evidence:
            scores = {}
            for candidate in states[node]:
                assignment[node] = candidate
                score = local_prob(node, candidate, assignment, cpts, structure)
                for child in children[node]:
                    score *= local_prob(
                        child, assignment[child], assignment, cpts, structure
                    )
                scores[candidate] = score

            total = sum(scores.values())
            if total <= 0.0:
                distribution = {state: 1.0 / len(states[node]) for state in states[node]}
            else:
                distribution = {state: score / total for state, score in scores.items()}
            assignment[node] = sample_from(distribution, rng)

        if iteration >= burn_in:
            samples.append(assignment.copy())
    return samples


# ===========================================================================
# Provided: turn samples into probabilities, exact answer, printing
# ===========================================================================
def estimate(samples, target, states):
    """P(target) estimated from samples, or from (sample, weight) pairs."""
    totals = {s: 0.0 for s in states[target]}
    for item in samples:
        sample, w = item if isinstance(item, tuple) else (item, 1.0)
        totals[sample[target]] += w
    z = sum(totals.values())
    return {s: (t / z if z else float("nan")) for s, t in totals.items()}


def exact_posterior(target, evidence, cpts, structure, states):
    """Exact P(target | evidence) by enumeration, for comparison."""
    hidden = [v for v in states if v != target and v not in evidence]
    scores = {}
    for t in states[target]:
        total = 0.0
        for combo in product(*[states[h] for h in hidden]):
            a = {**evidence, target: t, **dict(zip(hidden, combo))}
            p = 1.0
            for node in structure:
                p *= local_prob(node, a[node], a, cpts, structure)
            total += p
        scores[t] = total
    z = sum(scores.values())
    return {t: s / z for t, s in scores.items()}


def timed(fn, *args):
    """Run fn(*args). Returns (result, error_message, milliseconds)."""
    t0 = time.perf_counter()
    try:
        result = fn(*args)
    except NotImplementedError as e:
        return None, str(e), (time.perf_counter() - t0) * 1000
    return result, None, (time.perf_counter() - t0) * 1000


def main():
    structure, states, cpts = load_network()
    target = PRELOADED_QUERY["target"]
    evidence = PRELOADED_QUERY["evidence"]
    if target not in states or target in evidence:
        raise SystemExit("PRELOADED_QUERY: the target must be a variable and not be evidence.")
    for var, val in evidence.items():
        if var not in states or val not in states[var]:
            raise SystemExit(f"PRELOADED_QUERY: '{var}={val}' is not a valid variable/state.")

    given = ", ".join(f"{k}={v}" for k, v in evidence.items())
    exact = exact_posterior(target, evidence, cpts, structure, states)
    exact_prior = exact_posterior(target, {}, cpts, structure, states)
    print(f"Query: P({target} | {given})")
    print(f"Samples per method: {N_SAMPLES}   seed: {SEED}")
    print(f"Exact answer by enumeration: " +
          "  ".join(f"{s}: {exact[s]:.4f}" for s in states[target]))

    methods = [
        ("prior",      lambda rng: prior_sampling(N_SAMPLES, cpts, structure, states, rng)),
        ("rejection",  lambda rng: rejection_sampling(N_SAMPLES, evidence, cpts, structure, states, rng)),
        ("likelihood", lambda rng: likelihood_weighting(N_SAMPLES, evidence, cpts, structure, states, rng)),
        ("gibbs",      lambda rng: gibbs_sampling(N_SAMPLES, evidence, cpts, structure, states, rng)),
    ]

    summary = []
    for name, run in methods:
        samples, err, ms = timed(run, random.Random(SEED))
        print(f"\n{name} sampling")
        if err:
            print(f"  not available yet ({err})")
            summary.append((name, None, None, ms))
            continue
        if not samples:
            print("  no samples to estimate from (the evidence was never matched)")
            summary.append((name, 0, None, ms))
            continue
        est = estimate(samples, target, states)
        # prior sampling ignores the evidence, so it can only estimate P(target)
        ref = exact_prior if name == "prior" else exact
        label = "exact P(target), no evidence" if name == "prior" else "exact"
        print(f"  {'':10s} {'estimate':>9s} {label:>30s}")
        for s in states[target]:
            print(f"  {str(s):10s} {est[s]:9.4f} {ref[s]:30.4f}")
        err_max = max(abs(est[s] - ref[s]) for s in states[target])
        used = f"{len(samples)} of {N_SAMPLES} kept" if name == "rejection" else f"{len(samples)}"
        print(f"  samples used: {used}   largest error: {err_max:.4f}   time: {ms:.1f} ms")
        summary.append((name, len(samples), err_max, ms))

    print("\nSummary (the prior row estimates P(target) and ignores the evidence)")
    print(f"  {'method':12s} {'samples used':>13s} {'largest error':>14s} {'time (ms)':>10s}")
    for name, used, err_max, ms in summary:
        used_s = "--" if used is None else str(used)
        err_s = "--" if err_max is None else f"{err_max:.4f}"
        print(f"  {name:12s} {used_s:>13s} {err_s:>14s} {ms:>10.1f}")


if __name__ == "__main__":
    main()
