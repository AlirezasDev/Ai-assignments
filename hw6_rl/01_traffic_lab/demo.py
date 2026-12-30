"""Draw a traffic snapshot using the supplied heuristic (no TODOs needed)."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from traffic_env import TrafficEnv, heuristic_policy


def draw(env: TrafficEnv, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_facecolor("#e8f4ec")
    ax.add_patch(Rectangle((-0.9, -3), 1.8, 6, color="#435364"))
    ax.add_patch(Rectangle((-3, -0.9), 6, 1.8, color="#435364"))
    ax.add_patch(Rectangle((-0.9, -0.9), 1.8, 1.8, color="#617486"))
    positions = [(0.23, 1.5), (1.5, -0.23), (-0.23, -1.5), (-1.5, 0.23)]
    labels = [(-1.85, 2.0), (1.85, 2.0), (1.85, -2.0), (-1.85, -2.0)]
    names = ("North", "East", "South", "West")
    for lane, ((x, y), (lx, ly), name) in enumerate(zip(positions, labels, names)):
        green = (lane % 2 == env.phase)
        ax.scatter([x], [y], s=300, c=("#37d67a" if green else "#f46b69"),
                   edgecolors="white", linewidths=2, zorder=5)
        ax.text(lx, ly, f"{name}\n{env.queues[lane]} cars\nrate {env.rates[lane]:.2f}",
                ha="center", va="center", color="#1c2b38", fontsize=11, weight="bold",
                bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "#becdd1"})
    ax.text(0, 0, "NS" if env.phase == 0 else "EW", ha="center", va="center",
            color="white", weight="bold", fontsize=18)
    ax.set(xlim=(-3, 3), ylim=(-3, 3), title=f"Smart intersection | tick {env.t}")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def greedy_demo_action(values, rng):
    """Uniform tie-breaking, independent of the student TODOs."""
    q = np.asarray(values)
    if not np.isfinite(q).all():
        raise FloatingPointError('Non-finite Q values')
    return int(rng.choice(np.flatnonzero(q == q.max())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--output", type=Path, default=Path("intersection_demo.png"))
    parser.add_argument("--model", type=Path, help="Optional learned model from run_experiment.py")
    args = parser.parse_args()
    mode = "large"
    if args.model is not None:
        from models import load_agent
        mode, _, values = load_agent(args.model)
        rng = np.random.default_rng(2026)
        policy = lambda state, tick: greedy_demo_action(values(state), rng)
    else:
        policy = heuristic_policy
    env = TrafficEnv(mode)
    obs = env.reset(seed=2026)
    for _ in range(args.steps):
        action = policy(obs, env.t)
        obs, _, _, truncated, _ = env.step(action)
        if truncated:
            break
    print(env.render_text())
    draw(env, args.output)
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
