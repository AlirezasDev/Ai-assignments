# Four Rooms Q-Learning and Multi-Step Skills — Implementation Report

## 1. Objective and environment

This exercise implements tabular Q-learning in the classic Four Rooms gridworld (`four_rooms_q_learning.ipynb`) and compares three ways of handling multi-step temporal skills under a fixed primitive interaction budget (`BUDGET = 60,000` steps, 6 seeds `7, 19, 31, 43, 59, 71`, `ALPHA = 0.3`, `GAMMA = 0.99`, `EPSILON = 0.2`):

- **Baseline:** primitive 1-step tabular Q-learning (4 actions: up, right, down, left).
- **Exploration-Skill:** off-policy 1-step tabular Q-learning whose behavior policy selects a 3-step straight-line skill with probability `EPSILON * SKILL_PROBABILITY` (`0.2 * 0.7 = 0.14`) during exploration, while still learning only 4 primitive Q-columns.
- **Action-Skill:** semi-Markov tabular Q-learning that appends the four 3-step skills directly to the action set (8 Q-columns total) and updates each decision at its starting state using multi-step discounted returns.

Two map sizes are tested: room width `4` (`9x9` grid, `68` walkable states, episode limit `72`) and room width `8` (`17x17` grid, `260` walkable states, episode limit `136`). Reward is `+1` upon entering the lower-right corner goal and `0` everywhere else.

## 2. Implemented functions

All four TODO functions were implemented in `four_rooms_q_learning.ipynb` without changing any function signature or provided harness code:

1. `epsilon_greedy(q_row, epsilon, rng)`: with probability `epsilon`, samples uniformly from all action indices; otherwise finds all indices tied for `np.max(q_row)` and selects one uniformly via `rng.choice`. Random tie-breaking is essential because all Q-values start at `0.0`.
2. `update_primitive(q, state, action, reward, next_state, terminal, alpha, gamma)`: computes `target = reward` when `terminal` is true (goal reached) and `reward + gamma * np.max(q[next_state])` otherwise (including episode time-limit cutoffs, where the underlying task is nonterminal), then updates `q[state, action]` in place.
3. `choose_exploration_sequence(q_row, epsilon, skill_probability, skills, rng)`: exploits with probability `1 - epsilon` by returning `(epsilon_greedy(q_row, 0.0, rng),)`; explores with probability `epsilon`, picking a uniform 3-step skill tuple with probability `skill_probability` or a uniform 1-step primitive tuple otherwise.
4. `update_macro(q, state, action, rewards, next_state, terminal, alpha, gamma)`: computes the observed $k$-step discounted return $R = \sum_{i=0}^{k-1} \gamma^i r_i$ using the actual length $k = \text{len(rewards)}$ (including blocked steps or cutoff prefixes), sets `target = R` if `terminal` else `R + (gamma ** k) * np.max(q[next_state])`, and updates `q[state, action]` in place.

## 3. Verification

All three built-in assertion blocks in the notebook (cells 07, 13, and 17) passed with zero errors:

- Greedy tie-breaking, full exploration, terminal vs. bootstrapping primitive updates.
- Greedy, pure-skill, and pure-primitive branches of `choose_exploration_sequence`.
- Multi-step semi-Markov discounting for both nonterminal (`[1.0, 2.0]`, `gamma=0.5` -> `1.5`) and terminal (`[0.0, 1.0]`, `gamma=0.5` -> `0.5`) sequences, verifying only the updated entry changes.
