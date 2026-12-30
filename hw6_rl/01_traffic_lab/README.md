# Smart Traffic Lights (Reinforcement Learning)

Reinforcement learning controllers for a four-approach traffic signal (`N, E, S, W`), progressing from Tabular Q-Learning to Linear Approximate Q-Learning (basic and improved features) and Deep Q-Learning (DQN and a linear-architecture ablation `dqn-linear`), plus the optional fairness extension tracking per-vehicle FIFO waits.

## Implementations

- [agents.py](agents.py): all 14 main TODOs — random tie-breaking `greedy_action`, `epsilon_greedy`, linear `epsilon_at`, `state_key` (exact counts for `small`/`medium`, binned `8^4 * 5^4 * 2` keys for `large`), `TabularQ`, `train_step`, frozen `evaluate_episode`, `basic_features`, two phase-conditioned `extra_features` (`queue_red_minus_green` and `rate_red_minus_green`), action-blocked `features`, and `LinearQ`.
- [bonus_fairness.py](bonus_fairness.py) (also archived under [bonus/](bonus/)): all 4 bonus TODOs — `update_fifo`, `wait_metrics`, smooth phase-conditioned `waiting_features`, and `waiting_penalty`.
- [analysis_diagnostics.py](analysis_diagnostics.py): supplementary script logging the exact `small` Value Iteration reference, a single-step linear generalization update trace, and `phase_effect` tables from `policy_maps/`.

The provided simulator (`traffic_env.py`), `dqn.py`, `models.py`, and evaluation scripts were kept unchanged. Both `check_public.py` (TODOs 01–14) and `bonus_fairness.py --check` pass.

## Final test results (`large`, 3 seeds, 32 held-out test episodes)

Settings selected on checkpoint evaluations before running `--test-seed 12345`: `steps = 40000`, `gamma = 0.95`, `epsilon: 1.0 -> 0.05` over `decay_fraction = 0.7`, `tabular_alpha = 0.40`, `linear_alpha = 0.01`, `dqn_lr = 0.0015`. Source: [final_results/test_summary.csv](final_results/test_summary.csv).

| Algorithm | Reward/step (mean +/- std) | Mean queue | Drops/ep | Switches/ep | Train time (s) |
|---|---:|---:|---:|---:|---:|
| DQN | -1.3840 +/- 0.0194 | 13.14 | 3.13 | 5.53 | 21.80 |
| Heuristic | -1.3862 | 13.36 | 1.59 | 7.03 | 0.00 |
| Linear Improved | -1.4273 +/- 0.0129 | 13.68 | 2.16 | 6.97 | 4.94 |
| Fixed | -1.5664 | 14.90 | 3.16 | 7.00 | 0.00 |
| Linear Basic | -2.3570 +/- 0.0372 | 18.64 | 29.52 | 0.33 | 4.30 |
| DQN-Linear | -2.3824 +/- 0.0168 | 18.74 | 30.44 | 0.41 | 19.71 |
| Tabular Q | -2.6930 +/- 0.0107 | 23.22 | 16.75 | 27.66 | 3.48 |
| Random | -2.7552 | 23.69 | 17.28 | 29.47 | 0.00 |

Tabular coverage drops from `100.0%` in `small` (`0.0%` unseen) to `29.47%` in `medium` (`22.71%` unseen) and `0.53%` in `large` (`86.75%` unseen).

## Bonus fairness results (`0.70 / 0.08`, 240 steps, threshold 20)

Source: [bonus/fairness_results/summary.csv](bonus/fairness_results/summary.csv).

| Agent | `beta` | Base reward/step | Mean queue | Max wait | Overdue car-ticks | Cars >= 20 |
|---|---:|---:|---:|---:|---:|---:|
| Linear Improved | 0.00 | -1.5690 | 15.58 | 164.19 | 2,550.81 | 32.25 |
| Reward-Only | 0.40 | -1.0226 | 10.03 | 98.06 | 1,042.25 | 30.56 |
| Fair | 0.15 | -0.6388 | 6.23 | 42.63 | 219.44 | 14.69 |
| Fair | 0.40 | -0.5935 | 5.68 | 23.13 | 12.63 | 2.19 |
| Heuristic | 0.00 | -0.6174 | 6.07 | 52.63 | 177.31 | 14.00 |

## Figures

![Large reward learning curves](final_results/large_reward_per_step.png)

![Policy maps on Large](policy_maps/policy_map.png)

![Rush-hour direction-change response](challenge_default/queue_response.png)

![Fairness vs. congestion tradeoff](bonus/fairness_results/tradeoff.png)

## Reports

- [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf): implementation walkthrough for all 14 main and 4 bonus TODOs.
- [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf): tuning tables, independent test results, rush-hour challenge, policy maps, and full answers to all main and bonus questions.

## Run

From `hw6_rl/01_traffic_lab/`:

```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
python check_public.py
python bonus_fairness.py --check
```

Reproduce the final benchmark, rush-hour challenge, policy maps, and fairness runs:

```bash
python run_experiment.py --mode all --algorithm all --steps 40000 --seeds 3 --seed 0 --test-seed 12345 --test-episodes 32 --tabular-alpha 0.40 --linear-alpha 0.01 --dqn-lr 0.0015 --gamma 0.95 --epsilon-start 1.0 --epsilon-final 0.05 --epsilon-decay-fraction 0.7 --output final_results
python traffic_challenge.py --models final_results/large_tabular_seed0.npz final_results/large_linear-basic_seed0.npz final_results/large_linear-improved_seed0.npz final_results/large_dqn_seed0.npz final_results/large_dqn-linear_seed0.npz --output challenge_default
python policy_analysis.py --models final_results/large_tabular_seed0.npz final_results/large_linear-basic_seed0.npz final_results/large_linear-improved_seed0.npz final_results/large_dqn_seed0.npz final_results/large_dqn-linear_seed0.npz --output policy_maps
python bonus_fairness.py --steps 40000 --beta 0.05 0.15 0.4 --alpha 0.01 --gamma 0.95 --epsilon-start 1.0 --epsilon-final 0.05 --decay-fraction 0.7 --seed 0 --dqn-model final_results/large_dqn_seed0.npz --output bonus/fairness_results
```
