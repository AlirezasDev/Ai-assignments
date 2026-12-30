# Four Rooms Q-Learning and Multi-Step Skills

Tabular Q-learning in the Four Rooms gridworld, comparing primitive 1-step learning (**Baseline**) against two ways of using 3-step straight-line skills: **Exploration-Skill** (skills used only in the off-policy behavior policy) and **Action-Skill** (skills added directly to the action set with semi-Markov Q-updates).

Completed in [four_rooms_q_learning.ipynb](four_rooms_q_learning.ipynb) with all cells executed, outputs saved, and all 12 analysis questions answered inline.

## Summary results (`BUDGET = 60,000`, 6 seeds)

| Method | Room width | Q entries | Seeds w/ goal | Median first goal | Median train goals | Greedy success |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 4 | 272 | 6/6 | 9,711 | 1,340.5 | 100.0% |
| Exploration-Skill | 4 | 272 | 6/6 | 2,316 | 1,646.5 | 100.0% |
| Action-Skill | 4 | 544 | 6/6 | 3,156 | 1,619.5 | 83.3% |
| Baseline | 8 | 1,040 | 1/6 | 1,071 | 0.0 | 0.0% |
| Exploration-Skill | 8 | 1,040 | 1/6 | 34,102 | 0.0 | 0.0% |
| Action-Skill | 8 | 2,080 | 5/6 | 20,936 | 4.5 | 4.2% |

On width 4, Exploration-Skill keeps the compact 272-entry table, cuts median first-goal discovery by 4.2x (`9,711 -> 2,316`), and reaches `100.0%` greedy success across all 6 seeds. On width 8, Action-Skill is the only method that reliably discovers the sparse goal (`5/6` seeds vs. `1/6`) because uniform tie-breaking over 8 zero-valued actions invokes 3-step skills 50% of the time (versus 14% in Exploration-Skill).

## Figures

![Cumulative training goals reached](assets/learning_curves.png)

![Final greedy paths on room width 4](assets/paths_width4.png)

![Final greedy paths on room width 8](assets/paths_width8.png)

![Final greedy success comparison](assets/greedy_success_comparison.png)

## Files

- [four_rooms_q_learning.ipynb](four_rooms_q_learning.ipynb): completed and executed notebook with all four TODO functions (`epsilon_greedy`, `update_primitive`, `choose_exploration_sequence`, `update_macro`), plots, summary tables, and written answers.
- [IMPLEMENTATION_REPORT.md](IMPLEMENTATION_REPORT.md) / [PDF](IMPLEMENTATION_REPORT.pdf): overview of the four implemented functions and verification checks.
- [OUTPUT_ANALYSIS_REPORT.md](OUTPUT_ANALYSIS_REPORT.md) / [PDF](OUTPUT_ANALYSIS_REPORT.pdf): summary tables, plots, and answers to all 12 questions.
- [assets/](assets/): extracted PNG plots from the executed notebook.
- [requirements.txt](requirements.txt): `notebook`, `numpy`, and `matplotlib`.

## Run

From `hw6_rl/02_four_rooms/`:

```bash
pip install -r requirements.txt
jupyter notebook four_rooms_q_learning.ipynb
```
