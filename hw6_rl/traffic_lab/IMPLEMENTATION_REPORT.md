# Smart Traffic Lights (RL) — Implementation Report

## 1. Scope and architecture

This assignment builds and compares reinforcement learning controllers for a four-approach traffic intersection (`N, E, S, W`) across three environment scales (`small`, `medium`, `large`) plus an optional fairness extension.

All main-lab changes are contained in `agents.py` (TODOs 01 through 14) and all optional fairness changes are in `bonus_fairness.py` (BONUS TODOs 01 through 04). The provided simulator (`traffic_env.py`), neural-network baselines (`dqn.py`), serialization helper (`models.py`), and evaluation scripts (`run_experiment.py`, `traffic_challenge.py`, `policy_analysis.py`) were kept untouched. A supplementary read-only script (`analysis_diagnostics.py`) was added to log the Value Iteration optimal reference on `small`, record a real cross-state linear Q-update, and extract phase-effect tables from `policy_maps/`.

## 2. Core RL components (`agents.py`)

### 2.1 Action selection and exploration schedule (TODOs 01–03)

- `greedy_action(values, rng)` converts the Q-values to a NumPy array, collects all indices matching `np.max(q)`, and returns one uniformly at random via `rng.choice`. Random tie-breaking prevents arbitrary bias toward action `0` (Keep) when Q-values are initialized to zero.
- `epsilon_greedy(values, epsilon, rng)` selects a uniform random action in `{0, 1}` with probability `epsilon`, and delegates to `greedy_action` otherwise.
- `epsilon_at(step, decay_steps, start, end)` linearly interpolates `epsilon` from `start` at `step = 0` to `end` at `step = decay_steps`, then clamps it at `end` for all later steps.

### 2.2 State discretization and Tabular Q-Learning (TODOs 04–07)

- `state_key(obs, mode)` maps the 9-dimensional observation `[qN/C, qE/C, qS/C, qW/C, rateN, rateE, rateS, rateW, phase]` to a hashable tuple of integers:
  - In `small` (`C = 2`) and `medium` (`C = 12`), arrival rates are constant, so the key stores exact rounded queue counts plus the phase: `(qN, qE, qS, qW, phase)` (`162` and `57,122` possible keys respectively).
  - In `large` (`C = 12`), each normalized queue length is discretized into `QUEUE_BINS = 8` bins and each arrival rate into `RATE_BINS = 5` bins via `min(floor(value * bins), bins - 1)`, followed by the phase (`8^4 * 5^4 * 2 = 5,120,000` possible keys).
- `TabularQ.values(obs)` performs a read-only dictionary lookup and returns a zero vector of shape `(2,)` for unseen keys without mutating `self.q`.
- `TabularQ.target(reward, next_obs, terminated)` computes the off-policy one-step TD target: `reward` if `terminated` is true, and `reward + gamma * max_a Q(next_obs, a)` otherwise. In `TrafficEnv`, episodes end via truncation at step 60 (`terminated = False`), so bootstrapping always applies at episode boundaries.
- `TabularQ.update(...)` initializes missing table rows to zeros, computes `delta = target - Q(s, a)`, and updates only the taken action entry `Q(s, a) += alpha * delta`.

### 2.3 Training step and frozen evaluation (TODOs 08–09)

- `train_step(env, agent, obs, epsilon)` selects an action with `agent.act(obs, epsilon)`, steps the environment, calls `agent.update(obs, action, reward, next_obs, terminated)`, and returns `(next_obs, terminated or truncated)`.
- `evaluate_episode(env, obs, policy, rng, gamma, agent=None)` rolls out a fixed policy without calling `update` or modifying the Q-table. For `TabularQ`, it checks before each action whether `key` is in `agent.visited` and whether `(key, action)` is in `agent.updated`. It returns the eight required metrics: mean reward per step, discounted return (starting at `gamma^0`), mean total queue, total dropped cars, total phase switches, total served cars, unseen-key fraction, and unupdated state-action fraction.

### 2.4 Linear Approximate Q-Learning and feature design (TODOs 10–14)

- `basic_features(obs)` produces the 14-dimensional base vector `[1, qN..qW, rN..rW, phase, qN*rN..qW*rW]`.
- `extra_features(obs)` adds two bounded features in `[-1, 1]` that explicitly couple the current green phase with traffic demand:
  1. **Phase-conditioned queue imbalance:** `sign * (q_ew - q_ns)`, where `q_ns = 0.5 * (qN + qS)`, `q_ew = 0.5 * (qE + qW)`, and `sign = +1` if `phase == 0` (NS green) else `-1` (EW green). Positive values mean the red approaches have longer queues than the green approaches, directly signaling pressure to switch; negative values favor keeping the current phase.
  2. **Phase-conditioned arrival-rate imbalance:** `sign * (r_ew - r_ns)`, measuring whether incoming traffic is heavier on the red direction than on the green direction. This helps the linear controller anticipate congestion shifts in `large` when arrival rates change.
- `features(obs, action, improved)` embeds the 14- or 16-dimensional block into two disjoint action slots (length 28 or 32), setting the unselected action's block to zero.
- `LinearQ.values(obs)` evaluates `w @ features(obs, a)` for `a in (0, 1)`.
- `LinearQ.update(...)` computes the TD target and TD error using the weights *before* the update, then applies semi-gradient Q-learning: `w += alpha * delta * f`.

## 3. Bonus fairness extension (`bonus_fairness.py`)

All four bonus TODOs extend the improved linear model to track per-vehicle waiting times in asymmetric traffic (`0.70` vs `0.08`, 240-step horizon, threshold `20`):

- `update_fifo` mutates the four per-lane FIFO timestamp lists in place: when `action == 0` (Keep), it pops the oldest vehicle from each nonempty green lane and records wait `tick - arrival_time`; `action == 1` (Switch) serves none. Arrivals are then admitted up to `capacity` with timestamp `tick + 1`, and excess arrivals are dropped.
- `wait_metrics` computes `(oldest, overdue, excess, newly_overdue)` at timestamp `tick`: `oldest` holds each lane's maximum queued age (0 if empty), `overdue` counts queued cars with `age >= threshold`, `excess` sums `max(age - threshold, 0)`, and `newly_overdue` counts queued cars with `age == threshold` so threshold crossings are counted once.
- `waiting_features(obs, oldest, threshold)` constructs two smooth, phase-conditioned features in `[0, 1)`:
  - `red_urgency = red_max / (red_max + threshold)` (longest wait on currently red approaches),
  - `green_urgency = green_max / (green_max + threshold)` (longest wait on currently green approaches).
  Rational normalization keeps values strictly bounded in `[0, 1)` without flat saturation at the threshold, letting the agent still distinguish waits of 20, 40, and 80 steps.
- `waiting_penalty(oldest, overdue, excess, threshold)` returns `0.0` whenever `overdue == 0`, and `overdue + excess / threshold` otherwise. Combining the count of overdue cars with normalized excess wait scales smoothly with `beta` and avoids weight divergence in `FairLinearQ`.

## 4. Verification

Both provided test suites passed with zero modifications to any check or simulator file:

- `python check_public.py` — provided checks and TODOs `01` through `14` all passed.
- `python bonus_fairness.py --check` — FIFO agreement, wait metrics, boundary regression (single crossing count), feature sensitivity, and penalty checks all passed.
