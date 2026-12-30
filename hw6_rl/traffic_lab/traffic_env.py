"""A small, fully observed four-approach traffic signal simulator.

No Gymnasium dependency. Actions: 0=keep phase, 1=switch phase. A switch
uses the whole tick as an amber interval, so no cars are served that tick.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np

CAPACITIES = {"small": 2, "medium": 12, "large": 12}
FIXED_ARRIVAL = 0.35
MIXED_ARRIVAL_RANGE = (0.08, 0.82)
RATE_CHANGE_PROB = 0.06


@dataclass(frozen=True)
class StepInfo:
    queue_total: int
    dropped: int
    served: int
    switched: int


class TrafficEnv:
    def __init__(self, mode: str = "large", horizon: int = 60, scenario: str = "mixed",
                 switch_cost: float = 0.2, drop_cost: float = 1.0,
                 fixed_arrival: float = FIXED_ARRIVAL, arrival_low: float = MIXED_ARRIVAL_RANGE[0],
                 arrival_high: float = MIXED_ARRIVAL_RANGE[1], rate_change: float = RATE_CHANGE_PROB):
        if mode not in ("small", "medium", "large"):
            raise ValueError("mode must be small, medium or large")
        self.mode = mode
        self.capacity = CAPACITIES[mode]
        if horizon < 1 or not 0 <= fixed_arrival <= 1 or not 0 <= arrival_low <= arrival_high <= 1 or not 0 <= rate_change <= 1:
            raise ValueError("Invalid traffic parameters")
        self.fixed_arrival, self.arrival_low, self.arrival_high = fixed_arrival, arrival_low, arrival_high
        self.rate_change = rate_change
        self.horizon = horizon
        self.scenario, self.switch_cost, self.drop_cost = scenario, switch_cost, drop_cost
        self.rng = np.random.default_rng()
        self.queues = np.zeros(4, dtype=np.int64)
        self.rates = np.zeros(4, dtype=np.float64)
        self.phase = 0
        self.t = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.queues[:] = 0
        self.phase = 0
        self.t = 0
        self._sample_rates()
        return self.observe()

    def _sample_rates(self):
        # The rates are part of the current observation, not hidden.
        u = self.rng.random(4)
        if self.mode != "large":
            self.rates[:] = self.fixed_arrival
        elif self.scenario == "mixed":
            self.rates[:] = self.arrival_low + (self.arrival_high - self.arrival_low) * u
        elif self.scenario == "light":
            self.rates[:] = 0.12 + 0.13 * u
        elif self.scenario == "unbalanced":
            self.rates[:] = 0.12 + 0.10 * u
            self.rates[[0, 2] if u[0] < 0.5 else [1, 3]] += 0.33
        elif self.scenario == "heavy":
            self.rates[:] = 0.38 + 0.10 * u
        elif self.scenario == "overload":
            self.rates[:] = 0.52 + 0.08 * u
        else:
            raise ValueError("Unknown scenario")
        # No return: update the rates in-place.

    def observe(self) -> np.ndarray:
        # State is fully observed: current queues, per-lane arrival rates, phase.
        return np.concatenate((self.queues / self.capacity, self.rates, [float(self.phase)])).astype(np.float32)

    @staticmethod
    def transition(queues: np.ndarray, phase: int, action: int,
                   arrivals: np.ndarray, capacity: int, switch_cost: float = 0.2, drop_cost: float = 1.0) -> tuple[np.ndarray, int, float, StepInfo]:
        if action not in (0, 1):
            raise ValueError("action must be 0 (keep) or 1 (switch)")
        next_phase = phase ^ action
        q = np.asarray(queues, dtype=np.int64).copy()
        served = 0
        if action == 0:
            green = (0, 2) if next_phase == 0 else (1, 3)
            for lane in green:
                if q[lane] > 0:
                    q[lane] -= 1
                    served += 1
        q += np.asarray(arrivals, dtype=np.int64)
        dropped = int(np.maximum(q - capacity, 0).sum())
        q = np.minimum(q, capacity)
        reward = -0.1 * int(q.sum()) - drop_cost * dropped - switch_cost * action
        info = StepInfo(int(q.sum()), dropped, served, action)
        return q, next_phase, float(reward), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, StepInfo]:
        arrivals = (self.rng.random(4) < self.rates).astype(np.int64)
        self.queues, self.phase, reward, info = self.transition(
            self.queues, self.phase, action, arrivals, self.capacity, self.switch_cost, self.drop_cost
        )
        self.t += 1
        # Arrivals used the OLD rates; a regime change is visible in next_obs.
        if self.mode == "large" and self.rng.random() < self.rate_change:
            self._sample_rates()
        terminated = False  # Continuing control task; time limit only resets a rollout.
        truncated = self.t >= self.horizon
        return self.observe(), reward, terminated, truncated, info

    def render_text(self) -> str:
        green = "N/S" if self.phase == 0 else "E/W"
        return f"tick={self.t:02d} green={green}  N:{self.queues[0]:02d} E:{self.queues[1]:02d} S:{self.queues[2]:02d} W:{self.queues[3]:02d}"


def fixed_policy(obs: np.ndarray, tick: int) -> int:
    return int(tick > 0 and tick % 8 == 0)


def heuristic_policy(obs: np.ndarray, tick: int = 0, capacity: int = 12, threshold: int = 4) -> int:
    q = obs[:4]
    phase = int(obs[8])
    current = q[[0, 2]].sum() if phase == 0 else q[[1, 3]].sum()
    other = q[[1, 3]].sum() if phase == 0 else q[[0, 2]].sum()
    return int(other > current + threshold / capacity + 1e-8)


def small_value_iteration(gamma: float = 0.95, tolerance: float = 1e-9,
                          max_iter: int = 1000) -> tuple[dict, dict]:
    """Provided planning reference for the 162-state small environment.

    Assumes fixed arrival probability 0.35 for each lane and a continuing
    discounted task. The finite 60-step evaluation has a different horizon.
    """
    states = [(q, phase) for q in product(range(3), repeat=4) for phase in (0, 1)]
    arrivals = list(product((0, 1), repeat=4))
    outcomes = {}
    for state in states:
        q, phase = state
        for action in (0, 1):
            entries = []
            for bits in arrivals:
                probability = float(np.prod(np.where(bits, 0.35, 0.65)))
                q2, p2, reward, _ = TrafficEnv.transition(q, phase, action, bits, 2)
                entries.append((probability, (tuple(q2), p2), reward))
            outcomes[state, action] = entries
    values = {s: 0.0 for s in states}
    for _ in range(max_iter):
        updated = {s: max(sum(prob * (reward + gamma * values[next_state])
                              for prob, next_state, reward in outcomes[s, a])
                          for a in (0, 1)) for s in states}
        delta = max(abs(updated[s] - values[s]) for s in states)
        values = updated
        if delta < tolerance:
            break
    q_values = {(s, a): sum(prob * (reward + gamma * values[next_state])
                            for prob, next_state, reward in outcomes[s, a])
                for s in states for a in (0, 1)}
    return values, q_values


def planner_action(obs: np.ndarray, q_values: dict) -> int:
    q = tuple(int(x) for x in np.rint(obs[:4] * 2))
    state = (q, int(obs[8]))
    return int(q_values[state, 1] > q_values[state, 0])
