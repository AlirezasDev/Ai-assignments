"""
bayes_net.py  --  Student exercise (part 1: build the network)
==============================================================
Build a Bayesian network for Sam's morning commute from data, using only
numpy and pandas (no Bayes-net library).

Scenario: Sam works shifts 7 days a week and drives to work. At what hour
does Sam arrive: 6AM, 7AM or 8AM?

Data: commute_data.csv  (create it with: python generate_data.py)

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

Work through the TODOs in order. Run the file after each step:
    python bayes_net.py
Each step prints its output; unfinished steps are skipped with a message.
When TODO 4 works, the learned network is saved to bayes_net.json, which
inference.py (part 2) and sampling.py (part 3) load.
"""

import json
from itertools import product

import numpy as np
import pandas as pd

DATA_FILE = "commute_data.csv"
NETWORK_FILE = "bayes_net.json"   # written by this script, read by inference.py


# ===========================================================================
# STEP 0 - Load the data
# ===========================================================================
def load_data(path=DATA_FILE):
    df = pd.read_csv(path)
    return df


def get_states(df):
    """Return {variable: sorted list of its states} found in the data."""
    return {col: sorted(df[col].unique().tolist(), key=str) for col in df.columns}


# ---------------------------------------------------------------------------
# PANDAS CHEAT SHEET  (df = the data: one row per morning, one column per variable)
# ---------------------------------------------------------------------------
#   len(df)                           number of rows (mornings)
#   df["weather"]                     one column
#   df["weather"].unique()            the states that appear in it
#   df["weather"].value_counts()      how many times each state appears
#
#   df["weather"] == "Snowy"          True/False for every row
#   df[df["weather"] == "Snowy"]      keep only the rows where it is True
#
#   Several conditions: use & (and) and put each one in brackets
#       mask = (df["weather"] == "Snowy") & (df["day_type"] == "Weekend")
#       rows = df[mask]               only the Snowy weekend mornings
#       len(rows)                     how many there are
#
#   Count inside the selected rows
#       (rows["arrival_hour"] == "8AM").sum()     how many of them are 8AM
#
#   Build a filter step by step (useful for any number of parents)
#       mask = pd.Series(True, index=df.index)    start with "every row"
#       for parent, state in zip(parents, combo):
#           mask &= df[parent] == state           narrow it down one parent at a time
#       rows = df[mask]
#
#   Table of P(child | parent), each ROW sums to 1
#       pd.crosstab(df[parent], df[child], normalize="index")
#
#   Mistakes to avoid: "and" instead of &, missing brackets, wrong spelling or
#   case ("snowy" is not "Snowy"), normalize="columns" instead of "index".
# ---------------------------------------------------------------------------


# ===========================================================================
# STEP 1 - Choose the graph
# ===========================================================================
# TODO 1: CHOOSE YOUR GRAPH. For every variable, list its PARENTS (the
#         variables that DIRECTLY influence it). Root nodes have an empty
#         list. Decide this from the scenario, not by searching the CSV.
#
#         STRUCTURE is the single source of truth: every later step (CPTs
#         learned from the CSV, joint, inference) is built
#         from it. Change it and the whole network changes with it.
#
STRUCTURE = {
    "day_type":     [],
    "weather":      [],
    "bedtime":      [],
    "car_trouble":  [],
    "wake_time":    ["day_type", "bedtime"],
    "traffic":      ["day_type", "weather"],
    "commute_time": ["weather", "car_trouble", "traffic"],
    "arrival_hour": ["wake_time", "commute_time"],
}


# ===========================================================================
# STEP 2 - Check it is a DAG and get a topological order
# ===========================================================================
def topological_order(structure):
    """
    TODO 2: Return a list of all nodes such that every parent appears
            before its children. Raise ValueError if there is a cycle.

    Suggested algorithm (Kahn's algorithm):
      1. Count how many parents each node has ("in-degree").
      2. Put all nodes with 0 parents in a queue.
      3. Pop a node, append it to the order, and for each of its children
         decrease their count; when a child's count reaches 0, queue it.
         (STRUCTURE stores PARENTS, so to find the children of a node you
          loop over the other nodes and check who lists it as a parent.)
      4. If the order is shorter than the number of nodes -> cycle.
    """
    nodes = list(structure)
    node_set = set(nodes)
    for node, parents in structure.items():
        unknown = set(parents) - node_set
        if unknown:
            raise ValueError(f"Unknown parent(s) of {node}: {sorted(unknown)}")
        if len(parents) != len(set(parents)):
            raise ValueError(f"Duplicate parent listed for {node}")

    indegree = {node: len(structure[node]) for node in nodes}
    children = {node: [] for node in nodes}
    for child, parents in structure.items():
        for parent in parents:
            children[parent].append(child)

    queue = [node for node in nodes if indegree[node] == 0]
    order = []
    while queue:
        node = queue.pop(0)
        order.append(node)
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)

    if len(order) != len(nodes):
        raise ValueError("The Bayesian network structure contains a cycle")
    return order


# ===========================================================================
# STEP 3 - Explore the data (sanity-check your arrows)
# ===========================================================================
def conditional_table(df, child, parent):
    """
    TODO 3: Return a pandas DataFrame holding P(child | parent), estimated
            by counting rows of the data.

            - one row per state of `parent`   (the row label is the parent state)
            - one column per state of `child` (the column label is the child state)
            - each cell = P(child = column | parent = row)
            - every ROW sums to 1 (not the columns)

            Example: conditional_table(df, "traffic", "weather") should look like

                traffic   High    Low    Mid
                weather
                Clear    0.191  0.441  0.368      <- P(traffic | weather=Clear)
                Rainy    0.330  0.289  0.380
                Snowy    0.393  0.175  0.432

            Read it as: "when it is Snowy, traffic is High 39% of the time".
            If the rows change a lot from one parent state to the next, the
            arrow parent -> child is supported by the data. If all rows look
            the same, the variables look independent.

    Hint: pd.crosstab(df[parent], df[child], normalize="index")

    Use it on the arrows of your graph. No smoothing is needed here; this
    is only for exploring (smoothing comes in TODO 4).
    """
    if child not in df.columns or parent not in df.columns:
        raise KeyError(f"Unknown variable: {child if child not in df.columns else parent}")
    table = pd.crosstab(df[parent], df[child], normalize="index", dropna=False)
    parent_states = sorted(df[parent].dropna().unique().tolist(), key=str)
    child_states = sorted(df[child].dropna().unique().tolist(), key=str)
    return table.reindex(index=parent_states, columns=child_states, fill_value=0.0)


# ===========================================================================
# STEP 4 - Learn the CPTs (parameter learning)
# ===========================================================================
def fit_cpt(df, node, parents, states, alpha=1.0):
    """
    TODO 4: Estimate the conditional probability table P(node | parents).

    Return a dict:
        { parent_assignment_tuple : { node_state : probability } }
    For a root node use the empty tuple () as the only key.

    Steps:
      - Loop over every combination of parent states
        (hint: itertools.product(*[states[p] for p in parents])).
      - Select the rows of df that match that combination.
      - Count how often each state of `node` occurs.
      - Apply Laplace smoothing:
            P(x | pa) = (count(x, pa) + alpha) / (count(pa) + alpha * K)
        where K = number of states of `node`.
        (Why is smoothing needed? What happens to unseen combinations?)
    """
    if alpha < 0:
        raise ValueError("alpha must be non-negative")
    if node not in df.columns:
        raise KeyError(f"Unknown node: {node}")
    for parent in parents:
        if parent not in df.columns or parent not in states:
            raise KeyError(f"Unknown parent: {parent}")

    node_states = list(states[node])
    if not node_states:
        raise ValueError(f"Node {node} has no states")

    parent_combinations = product(*[states[parent] for parent in parents]) if parents else [()]
    table = {}
    for combination in parent_combinations:
        mask = pd.Series(True, index=df.index)
        for parent, value in zip(parents, combination):
            mask &= df[parent] == value
        selected = df.loc[mask, node]
        counts = selected.value_counts()
        denominator = len(selected) + alpha * len(node_states)
        if denominator == 0:
            distribution = {state: 1.0 / len(node_states) for state in node_states}
        else:
            distribution = {
                state: (float(counts.get(state, 0)) + alpha) / denominator
                for state in node_states
            }
        table[tuple(combination)] = distribution
    return table


def fit_network(df, structure, states, alpha=1.0):
    """Fit one CPT per node. (Already done for you once fit_cpt works.)"""
    return {node: fit_cpt(df, node, structure[node], states, alpha) for node in structure}


def print_cpt(cpts, structure, node):
    print(f"\nP({node} | {', '.join(structure[node]) or '-'})")
    for pa, dist in cpts[node].items():
        label = ", ".join(f"{p}={v}" for p, v in zip(structure[node], pa)) or "(no parents)"
        probs = "  ".join(f"{s}: {p:.3f}" for s, p in dist.items())
        print(f"  {label:55s} {probs}")


def save_network(structure, states, cpts, path=NETWORK_FILE):
    """
    Write the network to JSON so inference.py can load it without the CSV.
    CPT keys are tuples, which JSON does not support, so each CPT is stored
    as a list of rows: {"parents": [state, ...], "probs": [[state, p], ...]}.
    """
    data = {
        "structure": structure,
        "states": states,
        "cpts": {
            node: [
                {"parents": list(pa), "probs": [[s, p] for s, p in dist.items()]}
                for pa, dist in table.items()
            ]
            for node, table in cpts.items()
        },
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nSaved network to {path}  (now go to inference.py)")


# ===========================================================================
# Driver - runs every step that is implemented
# ===========================================================================
def _step(name, fn):
    try:
        return fn()
    except NotImplementedError as e:
        print(f"\n[{name}] skipped -> {e}")
        return None


def main():
    df = load_data()
    states = get_states(df)
    print(f"Loaded {len(df):,} mornings with columns: {list(df.columns)}")

    # Everything below is built from STRUCTURE (your graph) and the CSV.
    if all(len(p) == 0 for p in STRUCTURE.values()):
        print("\n[STEP 1] STRUCTURE has no edges yet -> fill in TODO 1 first.")
        print("         All later steps are built from your graph, so they are not run.")
        return

    print("\nYour graph (parent -> child):")
    for child, parents in STRUCTURE.items():
        for p in parents:
            print(f"  {p} -> {child}")

    try:
        order = topological_order(STRUCTURE)
    except NotImplementedError as e:
        print(f"\n[STEP 2] skipped -> {e}")
        return
    except ValueError as e:
        print(f"\n[STEP 2] Your graph is not a valid DAG: {e}")
        return
    print("\nTopological order:", " -> ".join(order))

    edges = [(p, c) for c, ps in STRUCTURE.items() for p in ps]
    for parent, child in edges[:2]:
        table = _step("STEP 3", lambda: conditional_table(df, child, parent))
        if table is None:
            break
        print(f"\nP({child} | {parent}):\n", table.round(3))

    cpts = _step("STEP 4", lambda: fit_network(df, STRUCTURE, states))
    if cpts:
        for node in [n for n in order if STRUCTURE[n]][:3]:
            print_cpt(cpts, STRUCTURE, node)
        save_network(STRUCTURE, states, cpts)


if __name__ == "__main__":
    main()
