# Four Rooms Q-Learning — Output Analysis and Answers

## 1. Summary results (`BUDGET = 60,000`, 6 seeds)

| Method | Room width | Walkable states | Q entries | Seeds w/ goal | Median first goal | Median train goals | Total train goals | Final greedy success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 4 | 68 | 272 | 6/6 | 9,711 | 1,340.5 | 8,755 | 100.0% |
| Exploration-Skill | 4 | 68 | 272 | 6/6 | 2,316 | 1,646.5 | 9,459 | 100.0% |
| Action-Skill | 4 | 68 | 544 | 6/6 | 3,156 | 1,619.5 | 9,499 | 83.3% |
| Baseline | 8 | 260 | 1,040 | 1/6 | 1,071 | 0.0 | 1 | 0.0% |
| Exploration-Skill | 8 | 260 | 1,040 | 1/6 | 34,102 | 0.0 | 1 | 0.0% |
| Action-Skill | 8 | 260 | 2,080 | 5/6 | 20,936 | 4.5 | 25 | 4.2% |

![Four Rooms maps](assets/maps.png)

![Cumulative training goals reached](assets/learning_curves.png)

![Final greedy paths on room width 4 (seed 0)](assets/paths_width4.png)

![Final greedy paths on room width 8 (seed 0)](assets/paths_width8.png)

![Final greedy goal success comparison](assets/greedy_success_comparison.png)

## 2. Section 1 — Baseline analysis

1. **Q-table size across maps:** Each room of width $w$ has $w^2$ walkable tiles plus 4 single-tile doorways, giving $|S| = 4w^2 + 4$ states and $4|S|$ Q entries: **272** entries (`68` states) for width 4 and **1,040** entries (`260` states) for width 8 (a 3.82x increase when doubling room width).
2. **Effect of room size on discovery:** On width 4, **6/6** seeds found the goal (median first goal **9,711** steps, **100.0%** greedy success). On width 8, only **1/6** seeds reached the goal (a single lucky visit at step **1,071** on seed 71; the other 5 seeds recorded zero goals). Reporting median first-goal steps without the `1/6` discovery count would be misleading.
3. **Seed-0 large-map rollout vs. aggregate success:** Seed 0 had zero training goals, so its Q-table remained all zeros and the greedy rollout wandered inside the upper-left room until the **136-step** limit without crossing any doorway. This matches the **0.0%** aggregate greedy success across all 6 seeds.

## 3. Section 2 — Exploration-Skill analysis

1. **Map impact:** Exploration-Skill delivered its main gain on **width 4**, cutting median first-goal steps 4.2x from **9,711** to **2,316** (`6/6` seeds) and raising median training goals from **1,340.5** to **1,646.5** while maintaining **100.0%** greedy success. On **width 8**, both Baseline and Exploration-Skill found the goal on only **1/6** seeds (`34,102` vs `1,071`) with **0.0%** greedy success because while `Q = 0`, Exploration-Skill picks a 3-step skill only `0.2 * 0.7 = 14%` of the time.
2. **Same table size, different paths:** Both methods maintain **272** (width 4) and **1,040** (width 8) Q entries and only 4 primitive actions at evaluation. On width 4, different training visitation orders break ties among equal-length optimal paths differently (both find 16-step paths through the upper-right room with different turns inside the starting room).
3. **Where 3-step skills help vs. waste steps:** They help across open room interiors by moving steadily toward doorways instead of dithering; they waste steps next to walls or misaligned by one tile from a doorway. On width 4, the learning curve and narrower interquartile band show consistent gains across seeds; on width 8, median curves remain flat at 0.

## 4. Section 3 — Action-Skill analysis

1. **Table growth vs. discovery:** Adding four skills doubles the Q-table to **544** (width 4) and **2,080** (width 8) entries, yet first-goal discovery improved markedly: width 4 median first goal dropped to **3,156** (`6/6`), and width 8 seeds finding the goal jumped from **1/6** to **5/6** (median **20,936**, total **25** goals). With 8 zero-initialized actions, uniform tie-breaking selects a 3-step skill **50%** of the time before the first reward.
2. **Paths and control granularity:** On width 8 seed 0, Action-Skill sweeps a larger region of the upper-left room in straight 3-tile bursts before hitting the 136-step limit. Three-step skills speed up open-room traversal and back-propagate rewards 3 tiles per decision, whereas primitives are essential for doorway alignment and finishing the last 1–2 steps into the corner goal.
3. **Training goals vs. greedy success disagreement:** On width 4, Action-Skill beat Baseline in training goals (median **1,619.5**, total **9,499** vs **1,340.5**, total **8,755**), yet scored lower in final greedy success (**83.3%** vs **100.0%**) because seed 71 achieved **1,197** training goals but **0.0%** greedy success. During training, $\varepsilon = 0.2$ random moves break deterministic loops or wall-bumping macro-actions, whereas pure greedy evaluation ($\varepsilon = 0$) has no escape mechanism if any state on the greedy path points into a cycle.

## 5. Section 4 — Overall conclusions

1. **Best choice on width 8 under 60,000 steps:** **Action-Skill** is the only method that reliably discovers the goal (**5/6** seeds, median first goal **20,936**, **25** total goals) and achieves non-zero greedy success (**4.2%**, **25.0%** on seed 59) despite doubling the table to **2,080** entries. However, 60,000 steps is still insufficient for reliable convergence on width 8.
2. **Sensitivity to room width:** **Action-Skill** was least affected in goal discovery (`6/6 -> 5/6` vs `6/6 -> 1/6`), showing that sparse-reward **exploration** dominates over table-size growth on the large map, while on width 4 (where discovery is easy) **Exploration-Skill** wins by combining fast discovery (`2,316`) with a compact 272-entry table and `100.0%` greedy success.
3. **Follow-up experiment:** Vary only **skill length** $L \in \{2, 3, 4, 5, 6\}$ on width 8, holding width = 8, `BUDGET = 60,000`, `SEEDS`, `ALPHA = 0.3`, `GAMMA = 0.99`, `EPSILON = 0.2`, and `SKILL_PROBABILITY = 0.7` fixed. Prediction: $L \in \{4, 5\}$ will raise Exploration-Skill `Seeds w/ goal` from `1/6` to at least `3/6` without growing the 1,040-entry Q-table, while $L = 6$ will degrade from wall collisions and doorway overshoots. Disproved if `Seeds w/ goal` remains `<= 1/6` and the width-8 learning curve / greedy-success chart show no improvement at $L \in \{4, 5\}$.
