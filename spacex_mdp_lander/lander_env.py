"""
SpaceX Autonomous Rocket Lander — MDP Environment, Visualizer & Evaluator
========================================================================
Course: Artificial Intelligence (MDP Practical Assignment)
Dependencies: numpy, scipy, matplotlib
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from scipy import sparse

StateTuple = Tuple[int, int, int, int, int]
State = Union[str, StateTuple]


@dataclass(frozen=True)
class EnvConfig:
    """Configurable physics and reward parameters for the Rocket Lander MDP."""

    # Grid & state bounds
    width: int = 9                  # Horizontal cells: 0 .. width - 1
    height: int = 10                # Altitude cells: 0 (sea/deck) .. height - 1
    pad_cells: Tuple[int, ...] = (3, 4, 5)
    vx_min: int = -2
    vx_max: int = 2
    vy_min: int = -3
    vy_max: int = 1
    max_fuel: int = 8

    # Stochastic wind & physics
    p_wind: float = 0.30            # Base probability of a horizontal wind gust
    wind_altitude_scaling: bool = False  # Toggle: higher wind shear at high altitude
    gravity: int = -1               # Vertical acceleration per step

    # Touchdown criteria
    strict_horizontal_touchdown: bool = False  # Toggle: False -> |vx| <= 1, True -> vx == 0
    max_safe_landing_vy: int = -1   # Must have vy >= -1 at y == 0

    # Reward shaping
    reward_landed: float = 100.0
    fuel_bonus_beta: float = 0.0    # Toggle: extra reward per remaining fuel unit on landing
    reward_oob: float = -60.0       # Range safety abort (out of horizontal bounds)
    reward_crashed: float = -120.0  # Deck/ocean crash (destroys booster + drone ship)
    living_reward: float = -0.5     # Per-step time penalty in air
    fuel_cost_alpha: float = 1.0    # Per-unit fuel burn penalty


# Action definitions: (name, ux, uy, fuel_cost)
ACTIONS: List[Tuple[str, int, int, int]] = [
    ("COAST",        0, 0, 0),
    ("MAIN_LOW",     0, 1, 1),
    ("MAIN_HIGH",    0, 2, 2),
    ("THRUST_LEFT", -1, 1, 1),
    ("THRUST_RIGHT", 1, 1, 1),
]
ACTION_NAMES: List[str] = [a[0] for a in ACTIONS]


class RocketLanderMDP:
    """
    Exact discrete Markov Decision Process for 2D Rocket Booster Landing.

    State representation:
        - Non-terminal states: tuple (x, y, vx, vy, fuel) with y >= 1
        - Absorbing terminal states: "LANDED", "CRASHED", "OUT_OF_BOUNDS"
    """

    TERMINAL_STATES: Tuple[str, str, str] = ("LANDED", "CRASHED", "OUT_OF_BOUNDS")

    def __init__(self, config: Optional[EnvConfig] = None) -> None:
        self.config: EnvConfig = config or EnvConfig()
        self.actions: List[Tuple[str, int, int, int]] = ACTIONS
        self.action_names: List[str] = ACTION_NAMES
        self.num_actions: int = len(ACTIONS)

        # Enumerate all valid states (terminal states placed first at indices 0, 1, 2)
        self.states: List[State] = [*self.TERMINAL_STATES]
        for x in range(self.config.width):
            for y in range(1, self.config.height):
                for vx in range(self.config.vx_min, self.config.vx_max + 1):
                    for vy in range(self.config.vy_min, self.config.vy_max + 1):
                        for fuel in range(self.config.max_fuel + 1):
                            self.states.append((x, y, vx, vy, fuel))

        self.num_states: int = len(self.states)
        self.state_to_idx: Dict[State, int] = {
            s: i for i, s in enumerate(self.states)
        }
        self.idx_to_state: List[State] = self.states

        self.terminal_mask: np.ndarray = np.zeros(self.num_states, dtype=bool)
        for t_state in self.TERMINAL_STATES:
            self.terminal_mask[self.state_to_idx[t_state]] = True

        self._build_transition_tables()

    def is_terminal(self, state: State) -> bool:
        return isinstance(state, str) and state in self.TERMINAL_STATES

    def get_wind_prob(self, y: int) -> float:
        """Return effective horizontal gust probability at altitude y."""
        if not self.config.wind_altitude_scaling:
            return self.config.p_wind
        frac = y / max(1, self.config.height - 1)
        return self.config.p_wind * (0.4 + 0.6 * frac)

    def get_transitions(
        self, state: State, action_idx: int
    ) -> List[Tuple[State, float, float]]:
        """
        Compute exact transition distribution T(s, a, s') and reward R(s, a, s').
        """
        if isinstance(state, str):
            return [(state, 1.0, 0.0)]

        x, y, vx, vy, fuel = state
        _, ux, uy, fuel_cost = self.actions[action_idx]

        if fuel < fuel_cost:
            ux, uy, actual_cost = 0, 0, 0
        else:
            actual_cost = fuel_cost

        next_fuel = fuel - actual_cost
        step_cost = self.config.living_reward - self.config.fuel_cost_alpha * actual_cost

        p_eff = self.get_wind_prob(y)
        wind_outcomes: Tuple[Tuple[int, float], ...] = (
            (-1, 0.5 * p_eff),
            (0, 1.0 - p_eff),
            (1, 0.5 * p_eff),
        )

        outcome_probs: Dict[State, float] = {}
        outcome_rewards: Dict[State, float] = {}

        for w, prob in wind_outcomes:
            if prob <= 0.0:
                continue

            next_vx = max(self.config.vx_min, min(vx + ux + w, self.config.vx_max))
            next_vy = max(
                self.config.vy_min,
                min(vy + uy + self.config.gravity, self.config.vy_max),
            )
            next_x = x + next_vx
            next_y = max(0, min(y + next_vy, self.config.height - 1))

            if next_x < 0 or next_x >= self.config.width:
                next_state: State = "OUT_OF_BOUNDS"
                reward = step_cost + self.config.reward_oob
            elif next_y == 0:
                on_pad = next_x in self.config.pad_cells
                vx_limit = 0 if self.config.strict_horizontal_touchdown else 1
                vx_ok = abs(next_vx) <= vx_limit
                vy_ok = next_vy >= self.config.max_safe_landing_vy

                if on_pad and vx_ok and vy_ok:
                    next_state = "LANDED"
                    reward = (
                        step_cost
                        + self.config.reward_landed
                        + self.config.fuel_bonus_beta * next_fuel
                    )
                else:
                    next_state = "CRASHED"
                    reward = step_cost + self.config.reward_crashed
            else:
                next_state = (next_x, next_y, next_vx, next_vy, next_fuel)
                reward = step_cost

            outcome_probs[next_state] = outcome_probs.get(next_state, 0.0) + prob
            outcome_rewards[next_state] = reward

        return [
            (ns, outcome_probs[ns], outcome_rewards[ns]) for ns in outcome_probs
        ]

    def _build_transition_tables(self) -> None:
        """
        Precompute compact branching arrays for fast vectorized NumPy Bellman backups.
        Each (s, a) has at most 3 possible stochastic outcomes (left, none, right gust).
        """
        S, A = self.num_states, self.num_actions
        self.next_state_idx: np.ndarray = np.zeros((S, A, 3), dtype=np.int32)
        self.trans_probs: np.ndarray = np.zeros((S, A, 3), dtype=np.float64)
        self.trans_rewards: np.ndarray = np.zeros((S, A, 3), dtype=np.float64)

        for s_idx, state in enumerate(self.states):
            for a_idx in range(A):
                transitions = self.get_transitions(state, a_idx)
                for k, (ns, prob, rew) in enumerate(transitions):
                    self.next_state_idx[s_idx, a_idx, k] = self.state_to_idx[ns]
                    self.trans_probs[s_idx, a_idx, k] = prob
                    self.trans_rewards[s_idx, a_idx, k] = rew

    def get_policy_matrices(
        self, policy: np.ndarray
    ) -> Tuple[sparse.csr_matrix, np.ndarray]:
        """
        Construct sparse transition matrix P^pi (S x S, CSR format) and expected
        reward vector R^pi (S,) for a deterministic policy array `policy`.

        Enables fast sparse linear solves:
            scipy.sparse.linalg.spsolve(sparse.eye(S, format="csr") - gamma * P_pi, R_pi)
        """
        S = self.num_states
        idx = np.arange(S, dtype=np.int32)
        pi_next = self.next_state_idx[idx, policy]     # (S, 3)
        pi_probs = self.trans_probs[idx, policy]       # (S, 3)
        pi_rewards = self.trans_rewards[idx, policy]   # (S, 3)

        R_pi = np.sum(pi_probs * pi_rewards, axis=1)
        R_pi[self.terminal_mask] = 0.0

        rows = np.repeat(idx, 3)
        cols = pi_next.ravel()
        vals = pi_probs.ravel()

        # Zero out terminal rows in P_pi so terminal state values stay 0
        non_term_entries = ~self.terminal_mask[rows]
        P_pi = sparse.csr_matrix(
            (vals[non_term_entries], (rows[non_term_entries], cols[non_term_entries])),
            shape=(S, S),
            dtype=np.float64,
        )
        return P_pi, R_pi

    def default_start_state(self) -> StateTuple:
        """Standard high-altitude entry state slightly off-center with downward velocity."""
        return (1, self.config.height - 1, 1, -1, self.config.max_fuel)


# =====================================================================
# Monte Carlo Rollout & Benchmarking Utilities
# =====================================================================

def simulate_episode(
    mdp: RocketLanderMDP,
    policy: np.ndarray,
    start_state: Optional[StateTuple] = None,
    gamma: float = 0.99,
    max_steps: int = 100,
    rng: Optional[np.random.Generator] = None,
) -> Dict[str, Any]:
    """
    Simulate one stochastic descent under a deterministic policy array `policy[s_idx]`.
    """
    rng = rng or np.random.default_rng()
    state: State = start_state if start_state is not None else mdp.default_start_state()

    trajectory: List[Dict[str, Any]] = []
    discounted_return = 0.0
    discount = 1.0

    for step in range(max_steps):
        if isinstance(state, str):
            break

        s_idx = mdp.state_to_idx[state]
        action_idx = int(policy[s_idx])
        transitions = mdp.get_transitions(state, action_idx)
        probs = [t[1] for t in transitions]
        choice = int(rng.choice(len(transitions), p=probs))
        next_state, _, reward = transitions[choice]

        trajectory.append(
            {
                "step": step,
                "state": state,
                "action_idx": action_idx,
                "action_name": ACTION_NAMES[action_idx],
                "reward": reward,
                "next_state": next_state,
            }
        )
        discounted_return += discount * reward
        discount *= gamma
        state = next_state

    final_fuel = 0
    if trajectory:
        last_step = trajectory[-1]
        last_state: StateTuple = last_step["state"]
        last_action_idx: int = last_step["action_idx"]
        _, _, _, cost = ACTIONS[last_action_idx]
        f_prev = last_state[4]
        final_fuel = f_prev - (cost if f_prev >= cost else 0)

    outcome_str = state if isinstance(state, str) else "TIMEOUT"
    return {
        "outcome": outcome_str,
        "steps": len(trajectory),
        "discounted_return": discounted_return,
        "fuel_remaining": final_fuel if outcome_str == "LANDED" else 0,
        "trajectory": trajectory,
    }


def evaluate_policy_mc(
    mdp: RocketLanderMDP,
    policy: np.ndarray,
    num_episodes: int = 1000,
    gamma: float = 0.99,
    start_state: Optional[StateTuple] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Run Monte Carlo rollouts and compute landing, crash, abort, and return statistics."""
    rng = np.random.default_rng(seed)
    outcomes: Dict[str, int] = {
        "LANDED": 0,
        "CRASHED": 0,
        "OUT_OF_BOUNDS": 0,
        "TIMEOUT": 0,
    }
    returns: List[float] = []
    fuel_left: List[int] = []
    steps_list: List[int] = []

    for _ in range(num_episodes):
        res = simulate_episode(mdp, policy, start_state=start_state, gamma=gamma, rng=rng)
        out = str(res["outcome"])
        outcomes[out] = outcomes.get(out, 0) + 1
        returns.append(float(res["discounted_return"]))
        steps_list.append(int(res["steps"]))
        if out == "LANDED":
            fuel_left.append(int(res["fuel_remaining"]))

    return {
        "landed_rate": 100.0 * outcomes["LANDED"] / num_episodes,
        "crashed_rate": 100.0 * outcomes["CRASHED"] / num_episodes,
        "oob_rate": 100.0 * outcomes["OUT_OF_BOUNDS"] / num_episodes,
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "mean_fuel_saved": float(np.mean(fuel_left)) if fuel_left else 0.0,
        "mean_steps": float(np.mean(steps_list)),
    }


# =====================================================================
# Graphical Visualizer (Animated Replay & Policy Phase Maps)
# =====================================================================

class LanderVisualizer:
    """Renders animated SpaceX booster landings and 2D policy/value phase plots."""

    # Vertical coordinate of the yellow landing deck surface in plot coordinates
    DECK_SURFACE_Y: float = 0.42

    def __init__(self, mdp: RocketLanderMDP, asset_dir: str = "assets") -> None:
        self.mdp: RocketLanderMDP = mdp
        self.rocket_img: Optional[np.ndarray] = self._load_image(
            os.path.join(asset_dir, "rocket_sprite.png")
        )
        self.ship_img: Optional[np.ndarray] = self._load_image(
            os.path.join(asset_dir, "droneship_sprite.png")
        )

    @staticmethod
    def _load_image(path: str) -> Optional[np.ndarray]:
        if os.path.exists(path):
            return plt.imread(path)
        return None

    def plot_policy_slices(
        self,
        V: np.ndarray,
        policy: np.ndarray,
        fixed_vx: int = 0,
        fixed_vy: int = -1,
        fixed_fuel: int = 5,
        pad_x: int = 4,
    ) -> Figure:
        """
        Generates a 2-panel diagnostic figure:
          Left:  Spatial (x, y) Value heatmap + optimal thrust arrows at fixed (vx, vy, fuel).
          Right: Vertical Braking Curve (y vs vy) directly above the landing pad (x = pad_x).
        """
        cfg = self.mdp.config
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=110)

        ax1 = axes[0]
        val_grid = np.zeros((cfg.height - 1, cfg.width))
        act_grid = np.zeros((cfg.height - 1, cfg.width), dtype=int)

        for y in range(1, cfg.height):
            for x in range(cfg.width):
                s_idx = self.mdp.state_to_idx[(x, y, fixed_vx, fixed_vy, fixed_fuel)]
                val_grid[y - 1, x] = V[s_idx]
                act_grid[y - 1, x] = int(policy[s_idx])

        im1 = ax1.imshow(
            val_grid,
            origin="lower",
            extent=(-0.5, cfg.width - 0.5, 0.5, cfg.height - 0.5),
            cmap="viridis",
            aspect="auto",
        )
        plt.colorbar(im1, ax=ax1, label="Optimal State Value V*(s)")

        arrow_map: Dict[int, Tuple[float, float]] = {
            0: (0.0, 0.0),
            1: (0.0, 0.28),
            2: (0.0, 0.45),
            3: (-0.32, 0.25),
            4: (0.32, 0.25),
        }
        for y in range(1, cfg.height):
            for x in range(cfg.width):
                a = int(act_grid[y - 1, x])
                dx, dy = arrow_map[a]
                if a == 0:
                    ax1.plot(x, y, "o", color="white", markersize=4, alpha=0.8)
                else:
                    ax1.arrow(
                        x, y - 0.12, dx, dy,
                        head_width=0.18, head_length=0.15,
                        fc="white", ec="black", linewidth=0.6,
                    )

        for px in cfg.pad_cells:
            ax1.axvspan(px - 0.5, px + 0.5, ymin=0.0, ymax=0.04, color="#facc15", alpha=0.95)
        ax1.set_title(f"Spatial Policy Map (vx={fixed_vx}, vy={fixed_vy}, fuel={fixed_fuel})")
        ax1.set_xlabel("Horizontal Position x")
        ax1.set_ylabel("Altitude y")
        ax1.set_xticks(range(cfg.width))
        ax1.set_yticks(range(1, cfg.height))

        ax2 = axes[1]
        vy_vals = list(range(cfg.vy_min, cfg.vy_max + 1))
        phase_val = np.zeros((cfg.height - 1, len(vy_vals)))
        short_labels = ["COAST", "LOW", "HIGH", "LEFT", "RIGHT"]

        for y in range(1, cfg.height):
            for j, vy in enumerate(vy_vals):
                s_idx = self.mdp.state_to_idx[(pad_x, y, fixed_vx, vy, fixed_fuel)]
                phase_val[y - 1, j] = V[s_idx]
                act = int(policy[s_idx])
                ax2.text(
                    j, y, short_labels[act],
                    ha="center", va="center", color="white",
                    fontsize=8, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.45, lw=0),
                )

        im2 = ax2.imshow(
            phase_val,
            origin="lower",
            extent=(-0.5, len(vy_vals) - 0.5, 0.5, cfg.height - 0.5),
            cmap="plasma",
            aspect="auto",
        )
        plt.colorbar(im2, ax=ax2, label="Optimal State Value V*(s)")
        ax2.set_title(f"Vertical Braking Curve Above Pad (x={pad_x}, fuel={fixed_fuel})")
        ax2.set_xlabel("Vertical Velocity vy (negative = falling)")
        ax2.set_ylabel("Altitude y")
        ax2.set_xticks(range(len(vy_vals)))
        ax2.set_xticklabels([str(v) for v in vy_vals])
        ax2.set_yticks(range(1, cfg.height))

        plt.tight_layout()
        return fig

    def animate_episode(
        self,
        episode_result: Dict[str, Any],
        interval_ms: int = 450,
    ) -> animation.FuncAnimation:
        """
        Creates a smooth matplotlib FuncAnimation of a single descent rollout.
        Uses bottom-center sprite anchoring (`box_alignment=(0.5, 0.0)`) so the
        booster's landing legs rest cleanly on top of the yellow drone-ship deck.
        """
        cfg = self.mdp.config
        traj: List[Dict[str, Any]] = episode_result["trajectory"]

        # Frame tuple: (x, foot_y, vx, vy, fuel, action_idx, action_name, status)
        # Note: `foot_y` is the exact y-coordinate of the bottom of the rocket's landing legs.
        frames: List[Tuple[float, float, int, int, int, int, str, str]] = []
        for step_info in traj:
            s: StateTuple = step_info["state"]
            a_idx = int(step_info["action_idx"])
            a_name = str(step_info["action_name"])
            # Map integer altitude y in [1..H-1] above the deck surface
            foot_y = self.DECK_SURFACE_Y + (s[1] - 0.55)
            frames.append((float(s[0]), foot_y, s[2], s[3], s[4], a_idx, a_name, "IN FLIGHT"))

        if traj:
            last = traj[-1]
            s_last: StateTuple = last["state"]
            last_act = int(last["action_idx"])
            _, _, _, cost = ACTIONS[last_act]
            f_end = s_last[4] - (cost if s_last[4] >= cost else 0)
            next_s: State = last["next_state"]

            if next_s == "LANDED":
                # Compute exact horizontal touchdown position on pad
                end_x = float(np.clip(s_last[0] + s_last[2], min(cfg.pad_cells), max(cfg.pad_cells)))
                frames.append((end_x, self.DECK_SURFACE_Y, 0, 0, f_end, 0, "TOUCHDOWN", "LANDED!"))
            elif next_s == "CRASHED":
                crash_x = float(np.clip(s_last[0] + s_last[2], 0, cfg.width - 1))
                frames.append((crash_x, 0.05, s_last[2], s_last[3], f_end, 0, "IMPACT", "CRASHED!"))
            elif next_s == "OUT_OF_BOUNDS":
                foot_y = self.DECK_SURFACE_Y + (s_last[1] - 0.55)
                frames.append((float(s_last[0]), foot_y, s_last[2], s_last[3], f_end, 0, "ABORT", "OUT OF BOUNDS"))
            else:
                foot_y = self.DECK_SURFACE_Y + (s_last[1] - 0.55)
                frames.append((float(s_last[0]), foot_y, s_last[2], s_last[3], f_end, 0, "TIMEOUT", "TIMEOUT"))

        if not frames:
            s0 = self.mdp.default_start_state()
            foot_y = self.DECK_SURFACE_Y + (s0[1] - 0.55)
            frames.append((float(s0[0]), foot_y, s0[2], s0[3], s0[4], 0, "COAST", "IDLE"))

        fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=100)

        def draw_frame(idx: int) -> None:
            ax.clear()
            x, foot_y, vx, vy, fuel, a_idx, a_name, status = frames[idx]

            # Sky & ocean background
            ax.set_facecolor("#0f172a")
            ax.axhspan(-0.8, 0.35, color="#0284c7", alpha=0.85)
            ax.set_xlim(-0.8, cfg.width - 0.2)
            ax.set_ylim(-0.7, cfg.height + 0.4)
            ax.grid(True, color="#334155", linestyle=":", linewidth=0.7, alpha=0.6)

            # Drone ship barge: top-center anchored so its yellow deck sits right at DECK_SURFACE_Y
            pad_center = float(np.mean(cfg.pad_cells))
            if self.ship_img is not None:
                # In droneship_sprite.png (360x90), the yellow deck sits ~28% down from top.
                # Anchoring top-center at y=0.68 places the yellow pad right at y=0.42!
                ab_ship = AnnotationBbox(
                    OffsetImage(self.ship_img, zoom=0.42),
                    (pad_center, 0.68),
                    xybox=(0.0, 0.0),
                    boxcoords="offset points",
                    box_alignment=(0.5, 1.0),
                    frameon=False,
                    zorder=3,
                )
                ax.add_artist(ab_ship)
            else:
                pad_left = min(cfg.pad_cells) - 0.45
                pad_w = len(cfg.pad_cells) - 0.1
                barge = patches.Rectangle((pad_left, 0.06), pad_w, 0.28, color="#475569", zorder=3)
                target = patches.Rectangle(
                    (pad_left + 0.2, 0.34), pad_w - 0.4, self.DECK_SURFACE_Y - 0.34,
                    color="#facc15", zorder=4,
                )
                ax.add_patch(barge)
                ax.add_patch(target)

            # Thruster exhaust plume (extends downward from nozzle above foot_y)
            if a_idx in (1, 2, 3, 4):
                flame_len = 0.85 if a_idx == 2 else 0.50
                flame_w = 0.22 if a_idx == 2 else 0.15
                nozzle_y = foot_y + 0.14
                flame = patches.Polygon(
                    [
                        (x - flame_w, nozzle_y),
                        (x + flame_w, nozzle_y),
                        (x, nozzle_y - flame_len),
                    ],
                    closed=True,
                    color="#f97316",
                    alpha=0.92,
                    zorder=4,
                )
                ax.add_patch(flame)

            # Side RCS puff for lateral thrust
            if a_idx == 3:
                ax.plot([x + 0.18, x + 0.55], [foot_y + 1.15, foot_y + 1.15], color="#38bdf8", lw=3, zorder=5)
            elif a_idx == 4:
                ax.plot([x - 0.18, x - 0.55], [foot_y + 1.15, foot_y + 1.15], color="#38bdf8", lw=3, zorder=5)

            # Rocket sprite anchored at bottom-center (0.5, 0.0) -> landing legs touch `foot_y` exactly!
            if self.rocket_img is not None:
                ab_rocket = AnnotationBbox(
                    OffsetImage(self.rocket_img, zoom=0.33),
                    (x, foot_y),
                    xybox=(0.0, 0.0),
                    boxcoords="offset points",
                    box_alignment=(0.5, 0.0),
                    frameon=False,
                    zorder=5,
                )
                ax.add_artist(ab_rocket)
            else:
                body = patches.Rectangle((x - 0.14, foot_y + 0.15), 0.28, 0.9, color="#f8fafc", ec="#94a3b8", zorder=5)
                ax.add_patch(body)

            hud = (
                f"Step: {idx}/{len(frames)-1} | Status: {status}\n"
                f"Pos: ({x:.1f}, {max(0.0, foot_y - self.DECK_SURFACE_Y):.1f}) | Vel: (vx={vx}, vy={vy})\n"
                f"Fuel: {fuel}/{cfg.max_fuel} | Action: {a_name}"
            )
            badge_color = (
                "#16a34a" if status == "LANDED!"
                else ("#dc2626" if "CRASH" in status or "OUT" in status else "#1e293b")
            )
            ax.text(
                0.03, 0.96, hud,
                transform=ax.transAxes,
                fontsize=9.5,
                color="white",
                verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.4", facecolor=badge_color, alpha=0.88, edgecolor="#64748b"),
                zorder=10,
            )
            ax.set_title("SpaceX Autonomous Drone Ship Landing — MDP Policy Replay", fontsize=11, fontweight="bold")
            ax.set_xlabel("Horizontal Grid Coordinate (x)")
            ax.set_ylabel("Altitude (y)")

        anim = animation.FuncAnimation(fig, draw_frame, frames=len(frames), interval=interval_ms, repeat=True)
        plt.close(fig)
        return anim
