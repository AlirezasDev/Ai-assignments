# Smart Traffic Lights (RL) — Output Analysis and Answers to Questions

## 1. Hyperparameter selection (validation checkpoints)

Before touching the independent test seed, ten 3-seed tuning runs (`40,000` training steps each, `gamma = 0.95`, 16 greedy evaluation episodes per checkpoint) were executed under `trials/`.

| Trial | Step-40k reward/step (mean ± std) | Last-3 ckpts mean | Mean queue | Drops/ep |
|---|---:|---:|---:|---:|
| Small Tabular: baseline (`alpha=0.15`, `eps 1.0->0.05 @ 0.7`) | -0.6843 ± 0.0469 | -0.7075 | 3.81 | 14.79 |
| Small Tabular: low lr (`alpha=0.05`) | -0.7409 ± 0.0161 | -0.7533 | 4.03 | 16.54 |
| **Small Tabular: high lr (`alpha=0.40`)** | **-0.6456 ± 0.0054** | **-0.6527** | **3.72** | **13.48** |
| Small Tabular: fast decay (`eps 1.0->0.01 @ 0.25`) | -0.7024 ± 0.0484 | -0.7438 | 3.98 | 14.65 |
| Small Tabular: slow decay (`eps 1.0->0.20 @ 0.90`) | -0.6703 ± 0.0291 | -0.6705 | 3.80 | 13.98 |
| Large Linear Improved (`alpha=0.001`) | -1.5407 ± 0.1619 | -1.5686 | 14.88 | 2.23 |
| Large Linear Improved (`alpha=0.003`) | -1.5841 ± 0.1498 | -1.5820 | 15.18 | 2.90 |
| **Large Linear Improved (`alpha=0.010`)** | **-1.4865 ± 0.1832** | **-1.4901** | **14.28** | **2.10** |
| Large DQN (`lr=5e-4`) | -1.4719 ± 0.2084 | -1.5221 | 14.00 | 3.50 |
| **Large DQN (`lr=1.5e-3`)** | **-1.4245 ± 0.1759** | **-1.4447** | **13.52** | **3.21** |

![Small tabular tuning comparison](trials/compare_small_tabular.png)

![Large linear learning-rate comparison](trials/compare_large_linear.png)

![Large DQN learning-rate comparison](trials/compare_large_dqn.png)

Selected final configuration (shared budget `40,000` steps, `gamma = 0.95`, `epsilon: 1.0 -> 0.05` over `decay_fraction = 0.7`, 3 seeds `0, 1, 2`, independent final evaluation `--test-seed 12345 --test-episodes 32`):
- `tabular_alpha = 0.40`
- `linear_alpha = 0.01`
- `dqn_lr = 0.0015` (identical for both `dqn` and `dqn-linear`)

---

## 2. Independent final evaluation (`final_results/test_summary.csv`)

### 2.1 Small and Medium environments

| Mode | Algorithm | Reward/step (mean ± std) | Mean queue | Drops/ep | Switches/ep | Coverage | Unseen rate | Train (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small | Value Iteration (ref) | -0.5670 | 3.43 | 10.75 | 13.34 | — | — | — |
| Small | Heuristic | -0.6042 | 3.70 | 11.09 | 14.66 | — | — | 0.00 |
| Small | Tabular Q | -0.6329 ± 0.0112 | 3.71 | 12.73 | 14.82 | 100.00% | 0.00% | 2.61 |
| Small | Fixed | -0.8123 | 4.12 | 22.59 | 7.00 | — | — | 0.00 |
| Small | Random | -1.1646 | 5.22 | 32.69 | 29.47 | — | — | 0.00 |
| Medium | Heuristic | -0.6793 | 6.56 | 0.00 | 7.03 | — | — | 0.00 |
| Medium | Fixed | -0.7813 | 7.58 | 0.00 | 7.00 | — | — | 0.00 |
| Medium | Tabular Q | -1.5476 ± 0.0530 | 14.42 | 1.31 | 25.22 | 29.47% | 22.71% | 2.61 |
| Medium | Random | -1.8459 | 17.08 | 2.38 | 29.47 | — | — | 0.00 |

### 2.2 Large environment (main comparison)

| Algorithm | Reward/step (mean ± std) | Mean queue | Drops/ep | Switches/ep | Served/ep | Updates | Samples proc. | Train (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DQN** | **-1.3840 ± 0.0194** | **13.14** | 3.13 | 5.53 | **84.50** | 9,876 | 316,032 | 21.80 |
| Heuristic | -1.3862 | 13.36 | **1.59** | 7.03 | 84.00 | 0 | 0 | 0.00 |
| **Linear Improved** | -1.4273 ± 0.0129 | 13.68 | 2.16 | 6.97 | 83.63 | 40,000 | 40,000 | 4.94 |
| Fixed | -1.5664 | 14.90 | 3.16 | 7.00 | 80.91 | 0 | 0 | 0.00 |
| Linear Basic | -2.3570 ± 0.0372 | 18.64 | 29.52 | 0.33 | 52.94 | 40,000 | 40,000 | 4.30 |
| DQN-Linear | -2.3824 ± 0.0168 | 18.74 | 30.44 | 0.41 | 51.91 | 9,876 | 316,032 | 19.71 |
| Tabular Q | -2.6930 ± 0.0107 | 23.22 | 16.75 | 27.66 | 54.06 | 40,000 | 40,000 | 3.48 |
| Random | -2.7552 | 23.69 | 17.28 | 29.47 | 53.72 | 0 | 0 | 0.00 |

![Large learning curves (reward per step)](final_results/large_reward_per_step.png)

![Large dropped vehicles per episode](final_results/large_dropped_per_episode.png)

---

## 3. Answers to the five main analytical questions

### Question 1 — Exploration and the learning process

**Effect of learning rate and epsilon schedule:**
In `small`, the learning rate strongly governed both convergence speed and final quality within the 40k-step budget. At `alpha = 0.05`, updates were too slow (`-0.7409 ± 0.0161`), whereas `alpha = 0.40` reached `-0.6456 ± 0.0054` with the lowest variance and fewest drops (`13.48`). For exploration, rapid decay (`1.0 -> 0.01` over 25% of steps) locked into suboptimal greedy trajectories early (`-0.7024 ± 0.0484`), while keeping exploration active longer (`decay_fraction = 0.7` to `0.9`) improved performance because Q-learning is off-policy: exploratory actions continue updating rare congested states while evaluation remains strictly greedy. For the final comparison, `tabular_alpha = 0.40`, `linear_alpha = 0.01`, `dqn_lr = 0.0015`, and `epsilon: 1.0 -> 0.05` over `70%` of steps were selected from the checkpoint curves before running the test seed.

**Does a flat reward curve guarantee optimality?**
No. In `small`, Tabular Q-Learning reaches **100% state-action coverage** (`162/162` states, `324/324` pairs) and its curve flattens before 40k steps, yet its test reward (`-0.6329 ± 0.0112`, `12.73` drops) still trails the exact Value Iteration planner (`-0.5670`, `10.75` drops) on the exact same 32 test episodes. A flat curve can arise from a constant step size `alpha` oscillating around $Q^*$ under stochastic arrivals, insufficient visits to rare high-queue states, or structural approximation error (as seen in `linear-basic` and `dqn-linear`, which flatten around `-2.36`).

**Confidence and improving validity:**
Single-seed runs carry substantial variance from random initialization, arrival realizations, and exploration noise. Reliability is improved by running multiple independent training seeds (here 3 seeds reporting mean ± std), using a held-out `--test-seed` separated from checkpoint tuning, increasing test episodes (32 here, more for tighter confidence intervals), and reporting distributional spread alongside averages.

---

### Question 2 — Limits of tabular RL and experience generalization

**Coverage and unseen rates across environment sizes (`test_summary.csv`):**

| Environment | Possible keys | Visited keys | Coverage | Unseen-key rate | Unupdated `(s,a)` rate | Test reward/step |
|---|---:|---:|---:|---:|---:|---:|
| Small | 162 | 162.0 | 100.00% | 0.00% | 0.00% | -0.6329 |
| Medium | 57,122 | 16,834.0 | 29.47% | 22.71% | 40.28% | -1.5476 |
| Large | 5,120,000 | 27,085.3 | 0.53% | 86.75% | 92.34% | -2.6930 |

With `40,000` total interactions, an agent can update at most `40,000` state-action pairs. In `medium`, over 40% of test decisions hit state-action pairs never updated during training, causing random tie-breaking (`25.22` switches/ep). In `large`, `5.12M` discretized keys leave **99.47%** of the table unvisited; `86.75%` of test steps land on unseen keys and `92.34%` on unupdated pairs, collapsing Tabular Q-Learning (`-2.6930`) to nearly Random (`-2.7552`).

**Concrete cross-state generalization update (`analysis_diagnostics.py`):**
Consider two nearby congested states in `large` (both `phase = 0`, rates `[0.65, 0.12, 0.65, 0.12]`):
- `s1`: queues `[9, 1, 9, 1]` -> tabular key `(6, 0, 6, 0, 3, 0, 3, 0, 0)`
- `s2`: queues `[11, 2, 11, 2]` -> tabular key `(7, 1, 7, 1, 3, 0, 3, 0, 0)`
- `s3` (contrasting state, EW congested instead of NS): queues `[1, 11, 1, 11]`, rates `[0.12, 0.65, 0.12, 0.65]`, `phase = 0` -> key `(0, 7, 0, 7, 0, 3, 0, 3, 0)`

After a single Keep update on `s1` with reward `-2.0` from zero-initialized weights:
- In `TabularQ`, `Q(s1, Keep)` becomes `-0.8000`, while `Q(s2, Keep)` remains **`0.0000`** because `key(s1) != key(s2)`.
- In `LinearQ` (`improved=True`, `alpha=0.01`), updating `w += alpha * delta * f(s1, 0)` changes `Q(s1, Keep)` to `-0.0843`, and *immediately* changes `Q(s2, Keep)` from `0.0` to **`-0.0928`** because the feature inner product `f(s1, 0) · f(s2, 0) = 4.6388` is large and positive.

**Is generalization always helpful?**
No. In the same single update, `Q(s3, Keep)` also shifted from `0.0` to `-0.0155` (`f(s1, 0) · f(s3, 0) = 0.7750`, driven by the shared bias and non-negative queue/rate features). When states that require *opposite* actions share positively correlated features (aliasing), updating one state degrades value estimates for the other (destructive interference). In `linear-basic`, this interference is severe enough to prevent learning a phase-dependent policy altogether.

---

### Question 3 — Linear approximation limits and feature design

Using `policy_maps/policy_values.csv` and `policy_maps/phase_effect.csv` at fixed arrival rates `[0.65, 0.12, 0.65, 0.12]`, consider two opposite queue configurations:
- **State A (`NS = 10/lane, EW = 2/lane`):** NS is heavily congested; optimal action is `Keep` under NS green (`phase=0`) and `Switch` under EW green (`phase=1`).
- **State B (`NS = 2/lane, EW = 10/lane`):** EW is heavily congested; optimal action is `Switch` under NS green (`phase=0`) and `Keep` under EW green (`phase=1`).

| Model | State | `Q_gap` (`phase=0`, NS green) | Decision (`p=0`) | `Q_gap` (`phase=1`, EW green) | Decision (`p=1`) | `phase_effect` (`gap_EW - gap_NS`) | Grid `phase_effect` std |
|---|---|---:|---|---:|---|---:|---:|
| Linear Basic | NS=10, EW=2 | -1.3404 | Keep | -4.0757 | Keep | **-2.7353** | **0.0000** |
| Linear Basic | NS=2, EW=10 | -1.8391 | Keep | -4.5744 | Keep | **-2.7353** | **0.0000** |
| Linear Improved | NS=10, EW=2 | -11.4951 | Keep | +7.2112 | Switch | **+18.7063** | 8.5833 |
| Linear Improved | NS=2, EW=10 | +0.9222 | Switch | -6.3249 | Keep | **-7.2470** | 8.5833 |
| DQN | NS=10, EW=2 | -6.3773 | Keep | +0.5675 | Switch | **+6.9447** | 3.9908 |
| DQN | NS=2, EW=10 | -0.7864 | Keep | -5.0881 | Keep | **-4.3017** | 3.9908 |
| DQN-Linear | NS=10, EW=2 | -1.2594 | Keep | -3.2651 | Keep | **-2.0057** | **0.0000** |
| DQN-Linear | NS=2, EW=10 | -1.5174 | Keep | -3.5231 | Keep | **-2.0056** | **0.0000** |

![Learned policy maps across Large models](policy_maps/policy_map.png)

![Q(Switch) - Q(Keep) maps across Large models](policy_maps/q_gap_map.png)

**Why `linear-basic` fails structurally:**
In `basic_features`, `phase` enters only as a single additive scalar (index 9). Consequently, for every queue and rate vector, flipping `phase` from `0` to `1` shifts `Q(Switch) - Q(Keep)` by the exact same constant `w_switch[9] - w_keep[9] = -2.7353` across the entire 13×13 grid (`std = 0.0`). An additive model cannot make `Switch` attractive when `NS` is jammed under EW green *and* also attractive when `EW` is jammed under NS green—that is a classic XOR-like interaction (`phase × queue_imbalance`).

**How TODO 11 fixes this:**
The two features in `extra_features` — `queue_red_minus_green` and `rate_red_minus_green` — flip sign when `phase` flips:
- At `(NS=10, EW=2)`: `[-0.6667, -0.5300]` for `phase=0` vs `[+0.6667, +0.5300]` for `phase=1`.
- At `(NS=2, EW=10)`: `[+0.6667, -0.5300]` for `phase=0` vs `[-0.6667, +0.5300]` for `phase=1`.

This single change gives `linear-improved` a strongly state-dependent `phase_effect` (`+18.71` vs `-7.25`), cuts test drops from `29.52` down to `2.16`, and improves test reward from `-2.3570` to `-1.4273`. DQN learns the same interaction automatically from the raw 9D observation through its hidden ReLU layers (`phase_effect` `+6.94` vs `-4.30`, grid range `[-8.84, +8.56]`) without any manual feature engineering.

**Can longer training fix `linear-basic`?**
No. The failure is in the *hypothesis class*, not optimization budget: no finite weight vector over `basic_features` can produce a non-constant `phase_effect`, so training for 10× or 100× more steps still cannot represent a valid phase-conditional switching policy.

---

### Question 4 — Role of nonlinearity in Deep Q-Learning

Both `dqn` and `dqn-linear` share the exact same 9D input, `4,930` parameters, replay buffer (`20,000`), batch size (`32`), target sync interval (`500`), Adam optimizer (`lr = 1.5e-3`), exploration schedule, and interaction budget (`40,000` steps, `9,876` optimizer updates, `316,032` replayed samples). The *only* difference is replacing `ReLU` with `Identity`.

Without nonlinear activations, a stack of linear layers `W3 (W2 (W1 x + b1) + b2) + b3` collapses mathematically to a single affine map `W_eff x + b_eff`. Consequently:
- `dqn-linear` exhibits a constant `phase_effect = -2.0057` (`std = 0.0`) across the entire grid, almost never switches (`0.41` switches/ep), drops `30.44` cars/ep, and scores `-2.3824 ± 0.0168` — nearly identical to `linear-basic` (`-2.3570`).
- `dqn` learns a clear diagonal switching boundary in `policy_map.png` that flips cleanly between NS-green and EW-green panels, achieves **`-1.3840 ± 0.0194`**, reduces mean queue from `18.74` to `13.14`, and cuts drops by **90%** (`30.44 -> 3.13`).

This controlled ablation proves that replay buffers, target networks, Adam, and thousands of parameters cannot compensate for linearity; **nonlinearity is what allows DQN to automatically synthesize the `phase × queue` and `phase × rate` interactions** from raw observations.

---

### Question 5 — Final comparison, rush-hour adaptation, and method selection

**Rush-hour direction-change challenge (no retraining):**

| Controller | Default (`0.65/0.12`) Reward | Default Queue | Default Drops | Heavy (`0.78/0.10`) Reward | Heavy Queue | Heavy Drops |
|---|---:|---:|---:|---:|---:|---:|
| Heuristic | -0.8722 | 8.58 | 0.00 | -1.1614 | 11.51 | 0.00 |
| **DQN** | -0.9433 | 9.35 | 0.00 | **-1.1135** | **11.08** | 0.00 |
| **Linear Improved** | -0.9556 | 9.51 | 0.00 | -1.1706 | 11.66 | 0.00 |
| Fixed | -1.8921 | 18.33 | 3.13 | -2.4967 | 23.25 | 13.25 |
| Linear Basic | -2.2638 | 19.29 | 30.13 | -2.4154 | 20.14 | 36.13 |
| DQN-Linear | -2.2638 | 19.29 | 30.13 | -2.4154 | 20.14 | 36.13 |
| Tabular Q | -3.7935 | 32.00 | 45.88 | -4.0179 | 32.64 | 60.63 |

![Rush-hour default queue response](challenge_default/queue_response.png)

![Rush-hour heavy queue response](challenge_heavy/queue_response.png)

Both `dqn` and `linear-improved` track the scripted NS -> EW -> NS rush-hour reversals with **zero dropped cars** in both scenarios, and under heavier traffic (`0.78 / 0.10`) `dqn` even outperforms `heuristic` (`-1.1135` vs `-1.1614`). Meanwhile `tabular` hits `79.7%` unseen keys and degrades severely (`45.88` drops), and `linear-basic` / `dqn-linear` remain stuck at `0.0` switches (`30.13` drops).

**Does equal environment interaction mean equal learning cost?**
No. All five learning agents took `40,000` environment steps, yet `dqn` processed **`316,032`** replayed transitions across `9,876` mini-batch gradient steps and took **`21.80 s`** per seed, whereas `linear-improved` performed `40,000` lightweight dot-product updates in **`4.94 s`** (4.4× faster) and `tabular` took **`3.48 s`**. Sample efficiency and wall-clock/compute cost are distinct dimensions.

**Does winning in one scenario prove better generalization?**
No. A policy can overfit a specific arrival range or horizon; for example, `heuristic` leads on `challenge_default` (`-0.8722`), whereas `dqn` leads on `challenge_heavy` (`-1.1135`) and `large` test (`-1.3840`), and on the bonus asymmetric 240-step scenario frozen `dqn` lags behind `heuristic` (`-0.8632` vs `-0.6174`) because it was never trained on fixed 240-step asymmetric flows.

**When to choose each method — and is a neural network necessary here?**
- **Tabular Q-Learning:** Best only for tiny discrete state spaces (like `small`, 162 states) where complete coverage is cheap and zero function-approximation bias is desired.
- **Heuristic:** Best when the domain dynamics are simple, transparent, and well understood—here a 3-line queue-difference rule requires zero training and matches DQN on default `large`.
- **Linear Approximate Q-Learning (Improved):** Best when fast training, tiny memory footprint (`32` weights), interpretability, and domain-informed interaction features are available.
- **DQN:** Best when observations are high-dimensional or the required feature interactions are unknown or too complex to hand-design. For this specific 9D single-intersection task, a neural network is **not strictly necessary**, because `linear-improved` (4.4× faster, fewer drops) and `heuristic` (zero training) achieve nearly identical performance.

---

## 4. Bonus section: Fair traffic control (`bonus/fairness_results/summary.csv`)

Scenario: asymmetric `large` (`high = 0.70`, `low = 0.08`, fixed busy direction per episode, `horizon = 240`, wait threshold `20`, `steps = 40,000`, `alpha = 0.01`, `gamma = 0.95`, `beta in {0.05, 0.15, 0.4}`).

| Agent | `beta` | Base reward/step | Mean queue | Dropped | Served | Switches | Max wait | Low-lane max wait | Overdue car-ticks | Cars >= 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Fixed | 0.00 | -2.6139 | 21.47 | 106.31 | 244.38 | 29.00 | 29.00 | 8.94 | 947.50 | 153.31 |
| Heuristic | 0.00 | -0.6174 | 6.07 | 0.00 | 365.38 | 12.38 | 52.63 | 52.63 | 177.31 | 14.00 |
| DQN (frozen ref) | 0.00 | -0.8632 | 8.56 | 0.00 | 363.25 | 8.50 | 92.19 | 92.19 | 744.56 | 25.75 |
| Linear Improved | 0.00 | -1.5690 | 15.58 | 1.13 | 350.13 | 7.69 | 164.19 | 164.19 | 2,550.81 | 32.25 |
| Reward-Only | 0.05 | -1.2834 | 12.70 | 0.13 | 355.56 | 15.69 | 123.75 | 123.75 | 1,718.94 | 33.19 |
| Reward-Only | 0.15 | -1.1309 | 11.14 | 0.00 | 357.88 | 20.56 | 109.25 | 109.25 | 1,315.63 | 32.44 |
| Reward-Only | 0.40 | -1.0226 | 10.03 | 0.00 | 359.75 | 22.94 | 98.06 | 98.06 | 1,042.25 | 30.56 |
| Fair | 0.05 | -1.1577 | 11.49 | 0.00 | 358.69 | 10.94 | 111.94 | 111.94 | 1,454.56 | 32.50 |
| Fair | 0.15 | -0.6388 | 6.23 | 0.00 | 365.25 | 19.50 | 42.63 | 42.63 | 219.44 | 14.69 |
| **Fair** | **0.40** | **-0.5935** | **5.68** | **0.00** | **366.00** | 30.06 | **23.13** | **23.13** | **12.63** | **2.19** |

![Congestion vs. overdue car-ticks tradeoff](bonus/fairness_results/tradeoff.png)

### Answers to the bonus conceptual questions

1. **Comparison of Improved Linear, Reward-Only, and Fairness-Aware (`fair`):**
   - `linear-improved` (`beta = 0`) ignores wait times completely: quiet-lane vehicles wait up to **164.19 steps**, accumulating **2,550.81** overdue car-ticks per episode (`32.25` cars crossing threshold 20).
   - `reward-only` receives the exact same wait penalty during training but cannot observe waiting ages in its state representation. Even at `beta = 0.40`, it only reduces `overdue_car_ticks` to `1,042.25` and `max_wait` to `98.06` (`30.56` cars still reach threshold 20).
   - `fair` receives both the penalty *and* the two phase-conditioned wait features (`red_urgency`, `green_urgency`). At `beta = 0.15` it cuts overdue car-ticks by **91.4%** (`2,550.8 -> 219.4`) and at `beta = 0.40` by **99.5%** (`2,550.8 -> 12.63`), reducing `max_wait` to **`23.13`** and `cars_reaching_threshold` to **`2.19`**, while also achieving the lowest mean queue (`5.68`), zero drops, and highest base reward (`-0.5935`).

2. **Is changing the reward alone sufficient, or are waiting features essential?**
   Changing the reward alone is **not sufficient**. Without waiting features, the agent faces **partial observability** with respect to its own objective: two states with the same queue lengths (e.g., 1 car on the quiet red lane that arrived 1 step ago vs. 25 steps ago) produce identical feature vectors, so the policy can only react by switching more frequently overall rather than switching *when a car has actually waited long*. Adding waiting features restores observability of the penalty signal and unlocks targeted, timely switches.

3. **Effect of penalty strength `beta` and the congestion-fairness trade-off:**
   As seen in `tradeoff.png`, increasing `beta` from `0.05` -> `0.15` -> `0.40` moves `fair` sharply downward in `overdue_car_ticks` (`1,454.6 -> 219.4 -> 12.6`) while also improving `mean_queue` (`11.49 -> 6.23 -> 5.68`) by breaking starvation cycles cleanly. The trade-off appears in switching frequency (`10.94 -> 19.50 -> 30.06` switches per episode), since each switch costs one unserved amber step (`switch_cost = 0.2`). Pushing `beta` much higher would eventually cause excessive switching and start increasing queue lengths and drops on the busy approaches; here `beta = 0.40` offers the strongest balance among the tested values.

4. **Can lower average wait or a larger `beta` guarantee a hard maximum wait?**
   **No.** A reward penalty is a *soft* incentive averaged in expectation over stochastic arrivals and linear function approximation errors. Even at `beta = 0.40`, `fair` still exhibits `max_wait = 23.13 > 20` and `2.19` vehicles per episode crossing the threshold. Lowering the average wait does not bound the tail of the wait distribution, and making `beta` arbitrarily large can destabilize TD updates or starve the busy lanes instead. Enforcing a strict upper bound requires an explicit hard constraint (such as a deterministic safety override that forces a switch once any red-lane wait reaches the limit).
