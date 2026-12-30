"""Implement TODO 01–14 in order. All observation/reward mechanics are provided."""
from __future__ import annotations
import numpy as np
from traffic_env import CAPACITIES

QUEUE_BINS = 8
RATE_BINS = 5
KEY_COUNTS = {"small": (CAPACITIES["small"]+1)**4*2,
              "medium": (CAPACITIES["medium"]+1)**4*2,
              "large": QUEUE_BINS**4 * RATE_BINS**4 * 2}


def greedy_action(values, rng):
    """Return an integer action; sample uniformly among maximizing actions."""
    q = np.asarray(values, dtype=np.float64)
    best = np.flatnonzero(q == np.max(q))
    return int(rng.choice(best))


def epsilon_greedy(values, epsilon, rng):
    """Explore uniformly with probability epsilon, otherwise use greedy_action."""
    if rng.random() < epsilon:
        return int(rng.integers(len(values)))
    return greedy_action(values, rng)


def epsilon_at(step, decay_steps, start, end):
    """Linearly interpolate from start at step 0 to end at decay_steps; then stay at end."""
    if decay_steps <= 0:
        return float(end)
    frac = min(max(step, 0) / decay_steps, 1.0)
    return float(start + frac * (end - start))


def state_key(obs, mode):
    """Return a tuple of integers. Exact queue counts for small/medium; binned large.
    Large: floor(normalized queue * QUEUE_BINS), floor(rate * RATE_BINS),
    clip each to its last bin, then append phase. See README for examples.
    """
    phase = int(round(float(obs[8])))
    if mode in ("small", "medium"):
        cap = CAPACITIES[mode]
        queues = tuple(int(np.rint(float(x) * cap)) for x in obs[:4])
        return (*queues, phase)
    if mode == "large":
        q_bins = tuple(
            max(0, min(int(np.floor(float(x) * QUEUE_BINS)), QUEUE_BINS - 1))
            for x in obs[:4]
        )
        r_bins = tuple(
            max(0, min(int(np.floor(float(x) * RATE_BINS)), RATE_BINS - 1))
            for x in obs[4:8]
        )
        return (*q_bins, *r_bins, phase)
    raise ValueError(f"Unknown mode: {mode}")


class TabularQ:
    def __init__(self, mode, alpha, gamma, rng):
        self.mode, self.alpha, self.gamma, self.rng = mode, alpha, gamma, rng
        self.q = {}
        self.visited = set()
        self.updated = set()

    def values(self, obs):
        """Return shape (2,); unknown key -> zeros, without inserting it."""
        key = state_key(obs, self.mode)
        row = self.q.get(key)
        if row is None:
            return np.zeros(2, dtype=np.float64)
        return row.copy()

    def act(self, obs, epsilon):
        return epsilon_greedy(self.values(obs), epsilon, self.rng)

    def target(self, reward, next_obs, terminated):
        """One-step off-policy TD target; no bootstrap only if truly terminal."""
        if terminated:
            return float(reward)
        return float(reward + self.gamma * np.max(self.values(next_obs)))

    def update(self, obs, action, reward, next_obs, terminated):
        """Insert a zero row if needed; update only the experienced state-action."""
        key = state_key(obs, self.mode)
        self.visited.add(key)
        self.updated.add((key, action))
        if key not in self.q:
            self.q[key] = np.zeros(2, dtype=np.float64)
        td_target = self.target(reward, next_obs, terminated)
        td_error = td_target - self.q[key][action]
        self.q[key][action] += self.alpha * td_error


def train_step(env, agent, obs, epsilon):
    """Perform one interaction and learn from it. Return (next_obs, episode_done).
    env.step -> next_obs, reward, terminated, truncated, info.
    The outer runner resets the environment if episode_done is true.
    """
    action = agent.act(obs, epsilon)
    next_obs, reward, terminated, truncated, _info = env.step(action)
    agent.update(obs, action, reward, next_obs, terminated)
    return next_obs, bool(terminated or truncated)


def evaluate_episode(env, obs, policy, rng, gamma, agent=None):
    """Roll out a frozen policy (no learning). Return eight metrics in this order:
    mean reward/step, discounted return, mean queue, total dropped, total switches,
    total served, fraction of unseen keys, fraction of never-updated state/actions.
    Last two are zero for non-tabular policies; runner reports them as N/A.
    policy(obs, tick, rng) -> action. env is already reset.
    """
    is_tabular = isinstance(agent, TabularQ)
    total_reward = 0.0
    discounted_return = 0.0
    discount = 1.0
    total_queue = 0
    total_dropped = 0
    total_switches = 0
    total_served = 0
    unseen = 0
    unupdated = 0
    steps = 0

    while True:
        action = int(policy(obs, steps, rng))
        if is_tabular:
            key = state_key(obs, agent.mode)
            if key not in agent.visited:
                unseen += 1
            if (key, action) not in agent.updated:
                unupdated += 1
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        discounted_return += discount * float(reward)
        discount *= gamma
        total_queue += info.queue_total
        total_dropped += info.dropped
        total_switches += info.switched
        total_served += info.served
        steps += 1
        if terminated or truncated:
            break

    return (
        total_reward / steps,
        discounted_return,
        total_queue / steps,
        float(total_dropped),
        float(total_switches),
        float(total_served),
        (unseen / steps) if is_tabular else 0.0,
        (unupdated / steps) if is_tabular else 0.0,
    )


def basic_features(obs):
    """14 features: bias, 4 queues, 4 rates, phase, 4 queue*rate products."""
    q = np.asarray(obs[:4], dtype=np.float64)
    r = np.asarray(obs[4:8], dtype=np.float64)
    phase = float(obs[8])
    return np.concatenate(([1.0], q, r, [phase], q * r))


def extra_features(obs):
    """Design two bounded features in [-1,1]. At least one must capture
    an interaction between queue lengths and current green phase.
    """
    q_ns = 0.5 * (float(obs[0]) + float(obs[2]))
    q_ew = 0.5 * (float(obs[1]) + float(obs[3]))
    r_ns = 0.5 * (float(obs[4]) + float(obs[6]))
    r_ew = 0.5 * (float(obs[5]) + float(obs[7]))
    sign = 1.0 if int(round(float(obs[8]))) == 0 else -1.0
    queue_red_minus_green = sign * (q_ew - q_ns)
    rate_red_minus_green = sign * (r_ew - r_ns)
    return np.array([queue_red_minus_green, rate_red_minus_green], dtype=np.float64)


def features(obs, action, improved=False):
    """Build two action-specific blocks; only the selected block is nonzero.
    Length 28 (basic) or 32 (improved)."""
    block = basic_features(obs)
    if improved:
        block = np.concatenate((block, extra_features(obs)))
    n = len(block)
    out = np.zeros(2 * n, dtype=np.float64)
    out[action * n : (action + 1) * n] = block
    return out


class LinearQ:
    def __init__(self, alpha, gamma, rng, improved=False):
        self.alpha, self.gamma, self.rng = alpha, gamma, rng
        self.improved = improved
        self.w = np.zeros(32 if improved else 28)

    def values(self, obs):
        """Compute both action values using the same weight vector."""
        return np.array(
            [float(self.w @ features(obs, a, self.improved)) for a in (0, 1)],
            dtype=np.float64,
        )

    def act(self, obs, epsilon):
        return epsilon_greedy(self.values(obs), epsilon, self.rng)

    def update(self, obs, action, reward, next_obs, terminated):
        """Compute the semi-gradient Q-learning update using the old weights."""
        f = features(obs, action, self.improved)
        q_sa = float(self.w @ f)
        if terminated:
            td_target = float(reward)
        else:
            td_target = float(reward + self.gamma * np.max(self.values(next_obs)))
        delta = td_target - q_sa
        self.w += self.alpha * delta * f
