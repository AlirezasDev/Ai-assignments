# Bonus: Fair Traffic Control

In the main exercise, the agent earns higher rewards by reducing queue lengths and vehicle drops. A lightly traveled approach can still face a long red light even when the average total queue length at the intersection is low. Extend the same Approximate Q-Learning implementation to account for long waits in its decisions. This exercise uses the existing DQN and requires no new learning algorithm.

## 1. Experimental Scenario

In the Large environment, one pair of opposite approaches has an arrival rate of 0.70, and the other pair has a rate of 0.08. The busy direction is selected at the beginning of each episode and stays fixed throughout it. Each queue holds up to 12 vehicles, and each episode lasts 240 steps. The queues start empty. The rules for service, arrivals, and vehicle drops and the base reward are the same as in the main exercise. Use `--high` and `--low` to change the traffic intensity. The two rates must add up to less than one. This condition alone does not guarantee stability, since switching the light also has a cost.

## 2. Implementation

Once you have completed all 14 TODOs in the main exercise, complete the four bonus TODOs in `bonus_fairness.py` in order. All changes for this section go in that file.

| Bonus TODO | Function | Task |
|---|---|---|
| 01 | `update_fifo` | Track arrival times for admitted vehicles, serve the oldest vehicle on each approach with a green light, and discard arrivals that exceed capacity |
| 02 | `wait_metrics` | Compute the longest wait on each approach, the number of vehicles with long waits, the total wait time beyond the threshold, and the number of vehicles that just reached the threshold |
| 03 | `waiting_features` | Design two normalized features with values between zero and one. At least one must respond to long waits on an approach with a red light |
| 04 | `waiting_penalty` | Design a nonnegative penalty for long waits. The penalty must be zero if no vehicle has reached the threshold |

### Time and Queue Conventions

The `fifo` array contains four lists in N, E, S, W order. Each list stores the arrival times of admitted vehicles in arrival order. At the start of step `tick`, Keep serves the oldest vehicle from each nonempty queue with a green light. Switch serves no vehicles. A served vehicle's wait is `tick - arrival_timestamp`. Arrivals are then admitted up to capacity and assigned the arrival time `tick + 1`. Record only admitted arrivals. At the end of the step, measure the wait of each remaining vehicle using the time `tick + 1`. By this convention, a vehicle served at its first opportunity has waited zero steps.

`update_fifo` must modify the lists in place and return a list of wait times for served vehicles. `wait_metrics` returns the vector of longest waits per approach (zero for an empty queue), the number of vehicles whose waits are at least the threshold, the total wait time beyond the threshold, and the number of vehicles whose waits are exactly at the threshold. Include vehicles that are still waiting in these metrics. Count a vehicle reaching the threshold at the end of that step. If the vehicle is served at the start of the next step with a wait equal to the threshold, it has already been counted and should be counted only once.

### Features and Reward

`waiting_features` takes the same nine-dimensional observation as in the main exercise, the vector of four maximum waits, and the threshold. Design two features of your own using only information available at the time. The provided `FairLinearQ` agent adds your features to the improved linear model, increasing the number of weights from 32 to 36. It uses the same Approximate Q-Learning update rule.

`waiting_penalty` must return a finite, nonnegative number based on the available information. During training, the program modifies the reward as follows.

```text
r_new = r_original - beta * waiting_penalty(...)
```

Choose the penalty strength (`beta`) yourself. The default wait threshold is 20 steps. Design the penalty to target long waits and explain why your chosen form is appropriate. The penalty cannot guarantee a hard limit on waiting time.

## 3. Running the Experiment

First, run the tests.

```bash
python check_public.py
python bonus_fairness.py --check
```

Choose at least three distinct positive values for beta. The command below illustrates the syntax. Substitute your own beta values and learning settings. All three agent types are trained under the same interaction budget and environment conditions.

```bash
python bonus_fairness.py --steps 40000 --beta 0.05 0.15 0.4 --output fairness_results
```

| Agent | Waiting features | Waiting penalty |
|---|---|---|
| `linear-improved` | No | No |
| `reward-only` | No | Yes |
| `fair` | Yes | Yes |

Train the baseline agent once and train the other two agents from scratch for each beta value. All agents use the improved features you designed in the main exercise. Fixed and Heuristic are also evaluated automatically. Set your chosen learning parameters with `--alpha`, `--gamma`, `--epsilon-start`, `--epsilon-final`, and `--decay-fraction`. Use `--help` to see all options.

You can optionally add the DQN model from the main exercise to the evaluation with `--dqn-model final_results/large_dqn_seed0.npz`, substituting your own filename. Use the existing model without modifying the network or retraining it. This model serves only as an additional reference, outside the comparison under a matched training budget and training distribution.

## 4. Analyzing the Results

After training, evaluate the agents with their weights fixed. Because the agents use different training rewards, `summary.csv` reports rewards for all agents using the environment's base reward function to make the comparison fair. Use the wait metrics to examine the effect of the additional penalty.

| Metric | Meaning |
|---|---|
| `mean_queue` | Mean total queue length per step |
| `max_wait` | Average of the longest wait observed in each episode, including vehicles served and vehicles still waiting |
| `low_lane_max_wait` | Average of the longest wait on the lightly traveled approaches in each episode |
| `overdue_car_ticks` | Sum across all steps in an episode of the number of vehicles that have waited at least as long as the threshold. A vehicle may be counted multiple times |
| `cars_reaching_threshold` | Number of admitted vehicles that reach the threshold for the first time during the episode |
| `dropped`, `served`, `switches` | Vehicles dropped, vehicles served, and phase changes per episode |
| `mean_served_wait` | Mean wait among served vehicles. This metric is insufficient on its own and is undefined when no vehicles are served |
| `pending_at_end` | Number of vehicles still in the queues at the end of the episode |
| `base_reward_per_step` | Mean base reward per step |

Models are saved by setting number, for example `fair_setting01.npz` and `reward-only_setting01.npz`. The exact beta value and model filename for each setting are recorded in the `model_settings` section of `config.json` and in the model itself. `tradeoff.png` plots congestion against long waits. The numbers next to the points follow the order of beta values in the settings. Use the CSV and the plot to examine whether changing the reward alone was sufficient and whether adding wait information also helped. Which penalty strength gives the best balance among congestion, dropped vehicles, and long waits? Did reducing one metric make another worse?

Provide a short analysis explaining your choice of features and penalty. You are under no obligation to show that the new agent performs better or reaches a specific numerical target. Submit `bonus_fairness.py`, the configuration file, the CSVs, and the plot in the `bonus/` directory. The main exercise runs independently of this optional section.

Also answer the bonus questions in the original course assignment.
