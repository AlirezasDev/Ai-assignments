"""Supplementary diagnostics for the RL Traffic Lab report.

Runs three read-only analyses against the saved experiment outputs:
1. Exact Value Iteration planning benchmark on Small (same test-seed episodes).
2. A concrete single-step LinearQ update showing cross-state generalization.
3. Phase-effect and extra_features comparison on two states with equal rates
   and opposite queue imbalances, using policy_maps/policy_values.csv.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from agents import (
    LinearQ,
    TabularQ,
    evaluate_episode,
    extra_features,
    features,
    state_key,
)
from run_experiment import evaluation_seeds
from traffic_env import CAPACITIES, TrafficEnv, planner_action, small_value_iteration


def analyze_small_optimal(test_seed: int = 12345, episodes: int = 32, gamma: float = 0.95):
    _, q_values = small_value_iteration(gamma=gamma)
    totals = []
    for ep in range(episodes):
        env = TrafficEnv("small")
        env_seed, pol_seed = evaluation_seeds(test_seed, ep, final_test=True)
        obs = env.reset(seed=env_seed)
        rng = np.random.default_rng(pol_seed)
        policy = lambda o, t, r: planner_action(o, q_values)
        totals.append(evaluate_episode(env, obs, policy, rng, gamma, agent=None))
    means = np.mean(totals, axis=0)
    return {
        "reward_per_step": float(means[0]),
        "discounted_return": float(means[1]),
        "mean_queue": float(means[2]),
        "dropped_per_episode": float(means[3]),
        "switches_per_episode": float(means[4]),
        "served_per_episode": float(means[5]),
    }


def analyze_generalization_update():
    """Demonstrate one real TD update changing Q(s2, a) for a different tabular key."""
    rng = np.random.default_rng(0)
    lin = LinearQ(alpha=0.01, gamma=0.95, rng=rng, improved=True)
    tab = TabularQ("large", alpha=0.40, gamma=0.95, rng=rng)

    cap = CAPACITIES["large"]
    s1 = np.array([9 / cap, 1 / cap, 9 / cap, 1 / cap, 0.65, 0.12, 0.65, 0.12, 0.0], dtype=np.float32)
    s2 = np.array([11 / cap, 2 / cap, 11 / cap, 2 / cap, 0.65, 0.12, 0.65, 0.12, 0.0], dtype=np.float32)
    s3 = np.array([1 / cap, 11 / cap, 1 / cap, 11 / cap, 0.12, 0.65, 0.12, 0.65, 0.0], dtype=np.float32)
    next_obs = np.array([8 / cap, 2 / cap, 8 / cap, 2 / cap, 0.65, 0.12, 0.65, 0.12, 0.0], dtype=np.float32)

    q_s1_before_lin = lin.values(s1).tolist()
    q_s2_before_lin = lin.values(s2).tolist()
    q_s3_before_lin = lin.values(s3).tolist()
    q_s2_before_tab = tab.values(s2).tolist()

    lin.update(s1, action=0, reward=-2.0, next_obs=next_obs, terminated=False)
    tab.update(s1, action=0, reward=-2.0, next_obs=next_obs, terminated=False)

    f1 = features(s1, 0, improved=True)
    f2 = features(s2, 0, improved=True)
    f3 = features(s3, 0, improved=True)

    return {
        "key_s1": state_key(s1, "large"),
        "key_s2": state_key(s2, "large"),
        "key_s3": state_key(s3, "large"),
        "tabular_s1_after": tab.values(s1).tolist(),
        "tabular_s2_before": q_s2_before_tab,
        "tabular_s2_after": tab.values(s2).tolist(),
        "linear_s1_before": q_s1_before_lin,
        "linear_s1_after": lin.values(s1).tolist(),
        "linear_s2_before": q_s2_before_lin,
        "linear_s2_after": lin.values(s2).tolist(),
        "linear_s3_before": q_s3_before_lin,
        "linear_s3_after": lin.values(s3).tolist(),
        "dot_f1_f2": float(f1 @ f2),
        "dot_f1_f3": float(f1 @ f3),
    }


def analyze_policy_states(policy_dir: Path):
    """Compare Basic Linear, Improved Linear, DQN, and DQN-Linear on two contrasting queue states."""
    with (policy_dir / "policy_values.csv").open(encoding="utf-8") as f:
        val_rows = list(csv.DictReader(f))
    with (policy_dir / "phase_effect.csv").open(encoding="utf-8") as f:
        eff_rows = list(csv.DictReader(f))

    targets = [(10, 2), (2, 10)]
    cap = CAPACITIES["large"]
    rates = [0.65, 0.12, 0.65, 0.12]

    out = {"extra_features": {}, "models": {}}
    for ns, ew in targets:
        for phase in (0, 1):
            obs = np.array([ns / cap, ew / cap, ns / cap, ew / cap, *rates, float(phase)], dtype=np.float32)
            out["extra_features"][f"ns={ns},ew={ew},phase={phase}"] = [round(float(x), 4) for x in extra_features(obs)]

    models = ["linear-basic", "linear-improved", "dqn", "dqn-linear"]
    for alg in models:
        out["models"][alg] = {}
        for ns, ew in targets:
            key = f"ns={ns},ew={ew}"
            sub_v = [r for r in val_rows if r["algorithm"] == alg and int(r["ns_per_lane"]) == ns and int(r["ew_per_lane"]) == ew]
            sub_e = [r for r in eff_rows if r["algorithm"] == alg and int(r["ns_per_lane"]) == ns and int(r["ew_per_lane"]) == ew][0]
            p0 = [r for r in sub_v if int(r["phase"]) == 0][0]
            p1 = [r for r in sub_v if int(r["phase"]) == 1][0]
            out["models"][alg][key] = {
                "phase0_NS_green": {"q_keep": round(float(p0["q_keep"]), 4), "q_switch": round(float(p0["q_switch"]), 4), "q_gap": round(float(p0["q_gap"]), 4), "decision": p0["decision"]},
                "phase1_EW_green": {"q_keep": round(float(p1["q_keep"]), 4), "q_switch": round(float(p1["q_switch"]), 4), "q_gap": round(float(p1["q_gap"]), 4), "decision": p1["decision"]},
                "phase_effect": round(float(sub_e["phase_effect"]), 4),
            }
        all_eff = [float(r["phase_effect"]) for r in eff_rows if r["algorithm"] == alg]
        out["models"][alg]["phase_effect_grid_min"] = round(min(all_eff), 4)
        out["models"][alg]["phase_effect_grid_max"] = round(max(all_eff), 4)
        out["models"][alg]["phase_effect_grid_std"] = round(float(np.std(all_eff)), 4)

    return out


def main():
    report = {
        "small_value_iteration_test": analyze_small_optimal(),
        "generalization_update": analyze_generalization_update(),
        "policy_slice_analysis": analyze_policy_states(Path("policy_maps")),
    }
    Path("diagnostics_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
