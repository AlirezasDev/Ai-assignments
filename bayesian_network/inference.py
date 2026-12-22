"""
inference.py  --  Student exercise (part 2: use the network)
============================================================
Load the Bayesian network saved by bayes_net.py (bayes_net.json) and compute
probabilities with it.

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

Run bayes_net.py first (TODOs 1-4 done) to create bayes_net.json. Then just run:

    python inference.py

There is NO input to type. The program takes the queries YOU wrote in
MY_QUERIES (TODO 6) and answers each one in two ways:

    1. with the Bayesian network   -> posterior(), which calls your
                                      joint_probability (TODO 5)
    2. by counting the data rows   -> empirical (TODO 7)

For every query it prints both answers side by side and how long each way took.

You write: TODO 5 (joint_probability), TODO 6 (MY_QUERIES) and
TODO 7 (empirical). Everything else is given.
"""

import csv
import json
import time
from itertools import product

NETWORK_FILE = "bayes_net.json"
DATA_FILE = "commute_data.csv"


# ===========================================================================
# Loading (provided)
# ===========================================================================
def load_network(path=NETWORK_FILE):
    """
    Return (structure, states, cpts).

      structure[node]                     -> list of parent names
      states[node]                        -> list of the node's states
      cpts[node][parent_states][state]    -> probability
                                             (parent_states is a tuple in the
                                             same order as structure[node];
                                             () for a root node)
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


# ===========================================================================
# Data access (provided): you never open the CSV yourself
# ===========================================================================
def load_rows(path=DATA_FILE):
    """
    Return the data as a plain list of dicts, one dict per morning:

        rows[0] == {"arrival_hour": "7AM", "traffic": "High", "bedtime": "Late",
                    "car_trouble": "No", "day_type": "Weekend", "commute_time": "Long",
                    "wake_time": "Normal", "weather": "Rainy"}

    Every value is a string. Use it like any list:
        len(rows)               number of mornings
        for row in rows: ...    go over every morning
        row["weather"]          the state of one variable in that morning
    """
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ===========================================================================
# TODO 5 - exact inference with the network
# ===========================================================================
def joint_probability(assignment, cpts, structure):
    """
    TODO 5: `assignment` gives a state for EVERY variable, e.g.
        {"bedtime": "Late", "weather": "Snowy", ..., "arrival_hour": "8AM"}

    Return P(assignment) using the chain rule over the graph:

        P(x1, ..., xn) = product over all nodes of  P(node | parents(node))

    Write a loop:
      p = 1.0
      for each node in structure:
          - the node's parents are structure[node]
          - build the tuple of the parents' states from `assignment`
          - look up the probability in cpts[node][parent_tuple][assignment[node]]
          - multiply p by it
      return p
    """
    probability_value = 1.0
    for node, parents in structure.items():
        if node not in assignment:
            raise KeyError(f"Assignment is missing variable: {node}")
        parent_values = tuple(assignment[parent] for parent in parents)
        probability_value *= cpts[node][parent_values][assignment[node]]
    return probability_value


# ===========================================================================
# Provided: uses your joint_probability to answer any query
# ===========================================================================
def probability(partial, cpts, structure, states):
    """P(partial assignment): sum the joint over every unspecified variable."""
    hidden = [v for v in states if v not in partial]
    total = 0.0
    for combo in product(*[states[h] for h in hidden]):
        full = {**partial, **dict(zip(hidden, combo))}
        total += joint_probability(full, cpts, structure)
    return total


def posterior(target, evidence, cpts, structure, states):
    """P(target | evidence) = P(target, evidence) / P(evidence)."""
    scores = {t: probability({**evidence, target: t}, cpts, structure, states)
              for t in states[target]}
    z = sum(scores.values())
    return {t: s / z for t, s in scores.items()}


# ===========================================================================
# TODO 6 - write your own queries
# ===========================================================================
# Each query is a dict with
#     "target"   : the variable you want to know, e.g. "arrival_hour"
#     "evidence" : what you observed, {variable: state}, e.g. {"weather": "Snowy"}
#                  (use exact spelling, see the list of variables at the top)
# The program computes P(target | evidence) for every query below.
#
# Write at least THREE queries:
#   1. a PREDICTION (causes -> effect), e.g. observe the causes, ask about arrival_hour
#   2. a DIAGNOSIS  (effect -> causes), e.g. observe commute_time, ask about car_trouble
#   3. a query with VERY SPECIFIC evidence (5 or more variables), to see what
#      happens to the CSV counts (TODO 7)
#
# Example of the format (replace it with your own):
#   {"target": "arrival_hour", "evidence": {"weather": "Snowy", "day_type": "Weekend"}},
MY_QUERIES = [
    {
        "target": "arrival_hour",
        "evidence": {
            "day_type": "Weekday",
            "weather": "Rainy",
            "bedtime": "Late",
            "wake_time": "Late",
            "traffic": "High",
            "commute_time": "Long",
        },
    },
    {
        "target": "car_trouble",
        "evidence": {
            "commute_time": "Long",
            "weather": "Snowy",
            "traffic": "High",
        },
    },
    {
        "target": "arrival_hour",
        "evidence": {
            "day_type": "Weekend",
            "weather": "Snowy",
            "bedtime": "Late",
            "wake_time": "Late",
            "car_trouble": "No",
            "traffic": "High",
            "commute_time": "Long",
        },
    },
]


# ===========================================================================
# TODO 7 - simple inference: go over every row of the CSV
# ===========================================================================
def empirical(target, evidence, rows):
    """
    TODO 7: Estimate P(target | evidence) WITHOUT the network, by counting.

    `rows` is the data, already loaded for you: a list with one dict per
    morning (see load_rows above). Go over every row and:
      - keep a row only if it matches ALL the evidence,
        i.e. row[var] == state for every var, state in evidence.items();
      - among the kept rows, count how many times each state of `target` occurs.

    Return a tuple (probabilities, n):
      probabilities : {state: count / n}   (state is the string from the CSV)
      n             : number of rows that matched the evidence

    If no row matches (n == 0), return ({}, 0).

    Example: empirical("arrival_hour", {"weather": "Snowy"}) returns something like
        ({"6AM": 0.115, "7AM": 0.453, "8AM": 0.432}, 1162)

    When this works, inference.py prints these data numbers next to the network's,
    together with the time each way took.
    Then answer, in the comments below:
      - Do the two agree on common evidence (e.g. weather=Snowy)?
      - What happens with very specific evidence (many variables)? Look at n.
      - Which one would you trust, and why?
    """
    if not rows:
        return {}, 0

    target_states = sorted({row[target] for row in rows}, key=str)
    counts = {state: 0 for state in target_states}
    matched = 0

    for row in rows:
        if all(row.get(variable) == value for variable, value in evidence.items()):
            matched += 1
            counts[row[target]] += 1

    if matched == 0:
        return {}, 0
    return {state: count / matched for state, count in counts.items()}, matched


# Your answers to TODO 7:
#   - The network and empirical estimates are close for evidence supported by
#     many observations; small differences arise from the learned factorization
#     and Laplace smoothing.
#   - With highly specific evidence, the matching row count becomes small
#     (8 rows in Query 3), so the empirical estimate is more variable.
#   - The network is generally more useful for sparse evidence because it
#     shares statistical strength through its CPTs; empirical counts are a
#     valuable direct baseline when enough matching rows are available.



# ===========================================================================
# Provided: run every query both ways and time them
# ===========================================================================
def check_query(query, states):
    """Make sure the query only uses real variables and states."""
    target = query.get("target")
    evidence = query.get("evidence", {})
    if target not in states:
        raise SystemExit(f"MY_QUERIES: unknown target '{target}'. Choose from {list(states)}")
    for var, val in evidence.items():
        if var not in states:
            raise SystemExit(f"MY_QUERIES: unknown variable '{var}'. Choose from {list(states)}")
        if val not in states[var]:
            raise SystemExit(f"MY_QUERIES: '{val}' is not a state of {var}. Choose from {states[var]}")
    if target in evidence:
        raise SystemExit("MY_QUERIES: the target cannot also be in the evidence.")
    return target, evidence


def timed(fn, *args):
    """Run fn(*args). Returns (result, error_message, milliseconds)."""
    t0 = time.perf_counter()
    try:
        result = fn(*args)
    except NotImplementedError as e:
        return None, str(e), (time.perf_counter() - t0) * 1000
    return result, None, (time.perf_counter() - t0) * 1000


def run_query(number, query, structure, states, cpts, rows):
    target, evidence = check_query(query, states)
    given = ", ".join(f"{k}={v}" for k, v in evidence.items()) or "no evidence"
    print(f"\nQuery {number}: P({target} | {given})")

    net, net_err, t_net = timed(posterior, target, evidence, cpts, structure, states)
    emp, emp_err, t_emp = timed(empirical, target, evidence, rows)
    data, n = emp if emp is not None else ({}, 0)

    print(f"  {'':10s}{'network':>10s}{'data':>10s}")
    for s in states[target]:
        a = f"{net[s]:10.4f}" if net else f"{'--':>10s}"
        b = f"{data.get(str(s), 0.0):10.4f}" if data else f"{'--':>10s}"
        print(f"  {str(s):10s}{a}{b}")

    if net_err:
        print(f"  network: not available yet ({net_err})")
    if emp_err:
        print(f"  data:    not available yet ({emp_err})")
    elif n == 0:
        print("  data:    no row of the CSV matches this evidence, so there is no answer")
    else:
        print(f"  rows of the CSV that match the evidence: n = {n}")
    if net and data:
        diff = max(abs(net[s] - data.get(str(s), 0.0)) for s in states[target])
        print(f"  largest difference between network and data: {diff:.4f}")
    print(f"  time:  network {t_net:8.2f} ms   |   data (scan the rows) {t_emp:8.2f} ms")
    return t_net, t_emp, n


def main():
    structure, states, cpts = load_network()
    if not MY_QUERIES:
        print("MY_QUERIES is empty -> write your queries first (TODO 6).")
        return

    rows = load_rows()   # loaded once, so the timings below only measure the inference
    results = [run_query(i, q, structure, states, cpts, rows)
               for i, q in enumerate(MY_QUERIES, start=1)]

    print("\nSummary")
    print(f"  {'query':>6s} {'network (ms)':>14s} {'data (ms)':>12s} {'rows matched':>14s}")
    for i, (t_net, t_emp, n) in enumerate(results, start=1):
        print(f"  {i:>6d} {t_net:>14.2f} {t_emp:>12.2f} {n:>14d}")


if __name__ == "__main__":
    main()
