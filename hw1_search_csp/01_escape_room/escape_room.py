
import json
import heapq


# Load input data

with open("escape_room.json", "r", encoding="utf-8") as f:
    data = json.load(f)

START = data["start"]
GOAL = data["goal"]
RED_KEY_ROOM = data["red_key_room"]
BLUE_KEY_ROOM = data["blue_key_room"]


# Build an undirected graph:
# graph["S"] = [("A", 2), ("B", 1)]
graph = {}

for u, v, cost in data["edges"]:
    if u not in graph:
        graph[u] = []
    if v not in graph:
        graph[v] = []

    graph[u].append((v, cost))
    graph[v].append((u, cost))


# Helper functions

def make_state(room, has_red, has_blue):
    """
    Create a state tuple.

    State:
        (current_room, has_red_key, has_blue_key)
    """
    return (room, has_red, has_blue)


def collect_key(room, has_red, has_blue):
    """
    Automatically collect a key when entering its room.
    """

    if room == RED_KEY_ROOM:
        has_red = True

    if room == BLUE_KEY_ROOM:
        has_blue = True

    return has_red, has_blue


def can_move(current_room, next_room, has_red, has_blue):
    """
    TODO 1

    Return True if the move is allowed.

    Rules:
    1. Moving between D and E requires the red key.
    2. Entering G from any room requires the blue key.
    3. All other graph moves are allowed.
    """

    if {current_room, next_room} == {"D", "E"} and not has_red:
        return False

    if next_room == GOAL and not has_blue:
        return False

    return True


def get_successors(state):
    """
    TODO 2

    Return all legal next states.

    Each item in the returned list must be:
        (next_state, step_cost)

    Steps:
    1. Read the current room and keys from state.
    2. Check every neighbor in graph[current_room].
    3. Use can_move(...) to check whether the move is legal.
    4. If the move is legal, automatically collect any key
       in the next room.
    5. Create the next state.
    """

    current_room, has_red, has_blue = state
    successors = []

    for next_room, step_cost in graph[current_room]:
        if not can_move(current_room, next_room, has_red, has_blue):
            continue

        next_red, next_blue = collect_key(next_room, has_red, has_blue)
        next_state = make_state(next_room, next_red, next_blue)
        successors.append((next_state, step_cost))

    return successors


def reconstruct_path(parent, goal_state):
    """
    Reconstruct the room path from start to goal.
    """

    path = []
    state = goal_state

    while state is not None:
        room = state[0]
        path.append(room)
        state = parent[state]

    path.reverse()
    return path


# Uniform Cost Search

def ucs():
    """
    TODO 3

    Implement Uniform Cost Search.

    State:
        (room, has_red_key, has_blue_key)

    Priority:
        total path cost g(n)

    Required output:
        final state
        final path
        total cost
        number of expanded nodes

    Notes:
    - Use heapq.
    - Keep the best cost found for every full state.
    - Two states in the same room with different keys are
      different states.
    """

    start_red, start_blue = collect_key(START, False, False)
    start_state = make_state(START, start_red, start_blue)

    frontier = [(0, start_state)]
    best_cost = {start_state: 0}
    parent = {start_state: None}
    expanded_nodes = 0

    while frontier:
        path_cost, state = heapq.heappop(frontier)

        if path_cost != best_cost.get(state):
            continue

        if state[0] == GOAL:
            return (
                state,
                reconstruct_path(parent, state),
                path_cost,
                expanded_nodes,
            )

        expanded_nodes += 1

        for next_state, step_cost in get_successors(state):
            new_cost = path_cost + step_cost
            if new_cost < best_cost.get(next_state, float("inf")):
                best_cost[next_state] = new_cost
                parent[next_state] = state
                heapq.heappush(frontier, (new_cost, next_state))

    return None


# Heuristic for A*

def relaxed_distance(start_room):
    """
    TODO 4

    Compute the shortest distance from start_room to G
    in the RELAXED problem.

    In the relaxed problem:
    - Ignore all key requirements.
    - Treat D-E as always open.
    - Allow entering G without the blue key.
    - Keep the original edge costs.

    A simple Dijkstra/UCS over rooms is enough.
    """

    if start_room == GOAL:
        return 0

    frontier = [(0, start_room)]
    best_distance = {start_room: 0}

    while frontier:
        distance, room = heapq.heappop(frontier)

        if distance != best_distance.get(room):
            continue

        if room == GOAL:
            return distance

        for next_room, step_cost in graph[room]:
            new_distance = distance + step_cost
            if new_distance < best_distance.get(next_room, float("inf")):
                best_distance[next_room] = new_distance
                heapq.heappush(frontier, (new_distance, next_room))

    return float("inf")


def heuristic(state):
    """
    h(n) = shortest relaxed distance from the current room to G.
    """

    room = state[0]
    return relaxed_distance(room)


# A* Search

def astar():
    """
    TODO 5

    Implement A*.

    Use:
        f(n) = g(n) + h(n)

    Important:
    - The best-cost dictionary must store g(n).
    - Search state must still include the keys.
    - Stop when G is removed from the priority queue.
    """

    start_red, start_blue = collect_key(START, False, False)
    start_state = make_state(START, start_red, start_blue)

    start_cost = 0
    frontier = [(start_cost + heuristic(start_state), start_cost, start_state)]
    best_cost = {start_state: start_cost}
    parent = {start_state: None}
    expanded_nodes = 0

    while frontier:
        _, path_cost, state = heapq.heappop(frontier)

        if path_cost != best_cost.get(state):
            continue

        if state[0] == GOAL:
            return (
                state,
                reconstruct_path(parent, state),
                path_cost,
                expanded_nodes,
            )

        expanded_nodes += 1

        for next_state, step_cost in get_successors(state):
            new_cost = path_cost + step_cost
            if new_cost < best_cost.get(next_state, float("inf")):
                best_cost[next_state] = new_cost
                parent[next_state] = state
                priority = new_cost + heuristic(next_state)
                heapq.heappush(frontier, (priority, new_cost, next_state))

    return None


# Output

def print_result(name, result):
    """
    result must be:
        (goal_state, path, total_cost, expanded_nodes)
    """

    print()
    print(name)
    print("-" * 40)

    if result is None:
        print("No solution found.")
        return

    goal_state, path, total_cost, expanded_nodes = result

    keys = []

    if goal_state[1]:
        keys.append("red")

    if goal_state[2]:
        keys.append("blue")

    print("Final Path:", " -> ".join(path))
    print("Keys Collected:", keys)
    print("Total Cost:", total_cost)
    print("Number of Expanded Nodes:", expanded_nodes)



print_result("Uniform Cost Search", ucs())
print_result("A* Search", astar())
