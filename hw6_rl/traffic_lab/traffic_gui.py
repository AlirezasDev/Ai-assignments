"""Interactive traffic light game. Tkinter UI; the simulator and policies stay separate."""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from traffic_env import TrafficEnv, fixed_policy, heuristic_policy, small_value_iteration
from models import load_agent
import numpy as np


class TrafficApp:
    WIDTH, HEIGHT = 760, 620
    CX, CY = 380, 310
    BG, ROAD = "#e9f4f1", "#293845"
    CAR_COLORS = ("#64c8f4", "#ffca73", "#a4e39e", "#e6a3d8")
    NAMES = ("NORTH", "EAST", "SOUTH", "WEST")

    def __init__(self, root: tk.Tk, mode: str = "large", seed: int = 2026):
        self.root = root
        root.title("Smart Intersection | چراغ تقاطع")
        root.configure(bg="#f5f8fb")
        self.mode = tk.StringVar(value=mode)
        self.seed = tk.StringVar(value=str(seed))
        self.controller = tk.StringVar(value="Human")
        self.speed_ms = tk.IntVar(value=400)
        self.models = {}
        self.planner = None
        self.amber = False
        self.total_served = 0
        self.last_reward = 0.0
        self.model_label = tk.StringVar(value="No trained agent loaded")
        self.status = tk.StringVar()
        self.metrics = tk.StringVar()
        self.suggestion = tk.StringVar()
        self.auto = False
        self.auto_job = None
        self.animation_job = None
        self.generation = 0
        self.busy = False
        self.total_reward = 0.0
        self.total_queue = 0
        self.total_dropped = 0
        self.total_switches = 0
        self.env = TrafficEnv(mode)
        self.obs = self.env.reset(seed=seed)
        self._build_ui()
        self.reset()
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _build_ui(self) -> None:
        viewport = tk.Canvas(self.root, bg="#f5f8fb", highlightthickness=0)
        vertical = ttk.Scrollbar(self.root, orient="vertical", command=viewport.yview)
        horizontal = ttk.Scrollbar(self.root, orient="horizontal", command=viewport.xview)
        viewport.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)
        viewport.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        content = tk.Frame(viewport, bg="#f5f8fb")
        viewport.create_window(0, 0, window=content, anchor="nw")
        content.bind("<Configure>", lambda _: viewport.configure(scrollregion=viewport.bbox("all")))

        header = tk.Frame(content, bg="#f5f8fb", padx=22, pady=14)
        header.pack(fill="x")
        tk.Label(header, text="SMART INTERSECTION", bg="#f5f8fb", fg="#183045",
                 font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(header, text="Play the signal yourself, then compare rules, planning and learned Q functions.",
                 bg="#f5f8fb", fg="#526878", font=("Segoe UI", 10)).pack(anchor="w")

        body = tk.Frame(content, bg="#f5f8fb", padx=16, pady=5)
        body.pack()
        self.canvas = tk.Canvas(body, width=self.WIDTH, height=self.HEIGHT, bg=self.BG,
                                highlightthickness=1, highlightbackground="#c9dadc")
        self.canvas.grid(row=0, column=0, sticky="n")
        panel = tk.Frame(body, bg="white", padx=16, pady=10,
                         highlightthickness=1, highlightbackground="#d7e3e7")
        body.columnconfigure(1, minsize=329)
        panel.grid(row=0, column=1, sticky="nsew", padx=(14, 0))

        self._label(panel, "EPISODE", 12, True).pack(anchor="w")
        row = tk.Frame(panel, bg="white")
        row.pack(fill="x", pady=(5, 2))
        self._label(row, "Mode", 9).pack(side="left")
        mode_box = ttk.Combobox(row, textvariable=self.mode, values=("small", "medium", "large"),
                                state="readonly", width=10)
        mode_box.pack(side="right")
        mode_box.bind("<<ComboboxSelected>>", lambda _: self.reset())
        row2 = tk.Frame(panel, bg="white")
        row2.pack(fill="x", pady=2)
        self._label(row2, "Seed (repeatable arrivals)", 9).pack(side="left")
        ttk.Entry(row2, textvariable=self.seed, width=9).pack(side="right")
        ttk.Button(panel, text="New episode / same seed", command=self.reset).pack(fill="x", pady=(3, 9))

        self._label(panel, "CONTROLLER", 12, True).pack(anchor="w")
        selector = ttk.Combobox(panel, textvariable=self.controller,
                                values=("Human", "Random", "Fixed", "Heuristic", "Planner", "Tabular", "Linear-basic", "Linear-improved", "DQN", "DQN-linear"), state="readonly")
        selector.pack(fill="x", pady=(5, 4))
        selector.bind("<<ComboboxSelected>>", self._change_controller)
        self.keep_button = ttk.Button(panel, text="Keep green   [K]", command=lambda: self.step(0))
        self.keep_button.pack(fill="x", pady=2)
        self.switch_button = ttk.Button(panel, text="Switch phase   [S]", command=lambda: self.step(1))
        self.switch_button.pack(fill="x", pady=2)
        self.step_button = ttk.Button(panel, text="One agent step", command=self.agent_step)
        self.step_button.pack(fill="x", pady=(5, 2))
        self.auto_button = ttk.Button(panel, text="Auto play", command=self.toggle_auto)
        self.auto_button.pack(fill="x", pady=2)
        self._label(panel, "Playback speed", 9).pack(anchor="w", pady=(3, 0))
        tk.Scale(panel, from_=100, to=1000, resolution=50, orient="horizontal",
                 variable=self.speed_ms, showvalue=False, bg="white", highlightthickness=0
                 ).pack(fill="x")

        ttk.Separator(panel).pack(fill="x", pady=7)
        self._label(panel, "TRAINED AGENT", 12, True).pack(anchor="w")
        ttk.Button(panel, text="Load agent (.npz)", command=self.choose_model).pack(fill="x", pady=(4, 3))
        self._label(panel, self.model_label, 9, wrap=275).pack(anchor="w")
        self._label(panel, self.suggestion, 9, wrap=275, color="#35618b").pack(anchor="w", pady=(4, 0))
        ttk.Separator(panel).pack(fill="x", pady=7)
        self._label(panel, self.metrics, 10, wrap=275).pack(anchor="w")
        self._label(panel, self.status, 9, wrap=275, color="#35618b").pack(anchor="w", pady=(5, 0))

        self.root.bind("<KeyPress-k>", lambda _: self._manual_key(0))
        self.root.bind("<KeyPress-s>", lambda _: self._manual_key(1))
        self.root.update_idletasks()
        max_width, max_height = self.root.maxsize()
        width = min(content.winfo_reqwidth() + vertical.winfo_reqwidth(), max_width)
        height = min(content.winfo_reqheight() + horizontal.winfo_reqheight(), max_height)
        self.root.geometry(f"{width}x{height}")

    @staticmethod
    def _label(parent, value, size: int, bold: bool = False, wrap: int = 0,
               color: str = "#273d4c") -> tk.Label:
        return tk.Label(parent, textvariable=value if isinstance(value, tk.Variable) else None,
                        text="" if isinstance(value, tk.Variable) else value,
                        bg="white" if parent.cget("bg") == "white" else parent.cget("bg"),
                        fg=color, justify="left", anchor="w", wraplength=wrap,
                        font=("Segoe UI", size, "bold" if bold else "normal"))

    def _manual_key(self, action: int) -> None:
        if self.root.focus_get() is not None and isinstance(self.root.focus_get(), (ttk.Entry, ttk.Combobox)):
            return
        if self.controller.get() == "Human":
            self.step(action)

    def _choice_values(self):
        choice = self.controller.get()
        mode = self.env.mode
        if choice == "Planner" and mode == "small":
            if self.planner is None:
                _, self.planner = small_value_iteration()
            key = (tuple(np.rint(self.obs[:4]*2).astype(int)), int(self.obs[8]))
            return np.array([self.planner[key,a] for a in (0,1)])
        fn = self.models.get((mode, choice))
        return fn(self.obs) if fn else None

    def _validate_controller(self):
        choice = self.controller.get()
        mode = self.env.mode
        if choice == "Planner" and mode != "small" or choice in ("Tabular","Linear-basic","Linear-improved","DQN","DQN-linear") and (mode, choice) not in self.models:
            self.controller.set("Heuristic")
            return False
        return True

    def _change_controller(self, _event=None):
        self._stop_auto()
        ok = self._validate_controller()
        self._update_controls()
        self._update_info("Controller changed. Reset for a paired comparison." if ok else "No matching model for this mode; using Heuristic.")

    def choose_model(self):
        path = filedialog.askopenfilename(title="Select agent", filetypes=[("Agent checkpoint", "*.npz")])
        if path: self.load_model(Path(path))

    def load_model(self, path, announce=True):
        seed = self._read_seed() if announce else 0
        if seed is None:
            return False
        try:
            mode, algorithm, values = load_agent(path)
            choice = {"tabular":"Tabular","linear-basic":"Linear-basic","linear-improved":"Linear-improved","dqn":"DQN","dqn-linear":"DQN-linear"}[algorithm]
            env = TrafficEnv(mode)
            obs = env.reset(seed=seed)
            q = np.asarray(values(obs))
            if q.shape != (2,) or not np.isfinite(q).all():
                raise ValueError("The agent must produce two finite Q values.")
        except Exception as exc:
            if announce: messagebox.showerror("Could not load agent",str(exc))
            return False
        self.models[mode, choice] = values
        self.model_label.set(f"Loaded: {mode} / {choice}")
        if announce:
            self.mode.set(mode)
            self.controller.set(choice)
            self._reset_episode(env, obs, seed)
        return True

    def _read_seed(self) -> int | None:
        try:
            seed = int(self.seed.get())
            if seed < 0:
                raise ValueError("Seed must be nonnegative")
        except ValueError:
            messagebox.showerror("Seed", "Enter a nonnegative integer seed.")
            return None
        return seed

    def reset(self) -> None:
        seed = self._read_seed()
        if seed is None:
            self.mode.set(self.env.mode)
            return
        env = TrafficEnv(self.mode.get())
        self._reset_episode(env, env.reset(seed=seed), seed)

    def _reset_episode(self, env: TrafficEnv, obs: np.ndarray, seed: int) -> None:
        self._stop_auto()
        self.generation += 1
        if self.animation_job is not None:
            self.root.after_cancel(self.animation_job)
            self.animation_job = None
        self.busy = False
        self.amber = False
        self.total_served = 0
        self.last_reward = 0.0
        self.policy_rng = np.random.default_rng(seed)
        self.env = env
        self.obs = obs
        self._validate_controller()
        self.total_reward = 0.0
        self.total_queue = 0
        self.total_dropped = 0
        self.total_switches = 0
        self._render()
        self._update_info("Keep green or switch; switching serves no cars this tick.")
        self._update_controls()

    def _stop_auto(self) -> None:
        self.auto = False
        if self.auto_job is not None:
            self.root.after_cancel(self.auto_job)
            self.auto_job = None
        if hasattr(self, "auto_button"):
            self.auto_button.configure(text="Auto play")
            self._update_controls()

    def _update_controls(self) -> None:
        ended = self.env.t >= self.env.horizon
        human = self.controller.get() == "Human"
        self.keep_button.configure(state="normal" if human and not ended and not self.busy else "disabled")
        self.switch_button.configure(state="normal" if human and not ended and not self.busy else "disabled")
        self.step_button.configure(state="normal" if not human and not ended and not self.busy and not self.auto else "disabled")
        self.auto_button.configure(state="normal" if not human and not ended else "disabled")

    def _update_info(self, message: str) -> None:
        self.status.set(message)
        mean = self.total_queue / self.env.t if self.env.t else 0.0
        self.metrics.set(f"Tick                 {self.env.t:2d} / {self.env.horizon}\n"
                         f"Mean queue       {mean:.2f} cars\n"
                         f"Dropped             {self.total_dropped}\n"
                         f"Switches            {self.total_switches}\n"
                         f"Total reward      {self.total_reward:.2f}\n"
                         f"Last reward        {self.last_reward:.2f} | Served {self.total_served}")
        q = self._choice_values()
        if q is not None:
            self.suggestion.set(f"Q(keep)={q[0]:.2f}, Q(switch)={q[1]:.2f} (next decision)")
        else:
            self.suggestion.set("Q values appear for Planner or a loaded agent.")

    def _policy_action(self):
        choice = self.controller.get()
        if choice == "Random": return int(self.policy_rng.integers(2))
        if choice == "Fixed": return fixed_policy(self.obs,self.env.t)
        if choice == "Heuristic": return heuristic_policy(self.obs,self.env.t,self.env.capacity,1 if self.env.mode=="small" else 4)
        q = self._choice_values()
        if q is not None: return int(self.policy_rng.choice(np.flatnonzero(q==q.max())))
        raise ValueError("Select a matching agent")

    def agent_step(self) -> None:
        if self.controller.get() != "Human":
            self.step(self._policy_action())

    def step(self, action: int) -> None:
        if self.busy or self.env.t >= self.env.horizon:
            return
        self.busy = True
        old_queues = self.env.queues.copy()
        old_phase = self.env.phase
        self.obs, reward, _, truncated, info = self.env.step(action)
        self.total_reward += reward
        self.last_reward = reward
        self.total_served += info.served
        self.amber = bool(action)
        self.total_queue += info.queue_total
        self.total_dropped += info.dropped
        self.total_switches += info.switched
        if action:
            message = "Amber interval: switched phase; no cars served."
        else:
            message = f"Green held: {info.served} cars crossed."
        if info.dropped:
            message += f" {info.dropped} arrivals were dropped."
        if truncated:
            message += " Episode finished; reset to play again."
            self._stop_auto()
        self._render()
        self._update_info(message)
        self._update_controls()
        lanes = (0, 2) if old_phase == 0 else (1, 3)
        served_lanes = [lane for lane in lanes if not action and old_queues[lane] > 0]
        if action:
            self.animation_job = self.root.after(300, self._finish_step)
        elif served_lanes:
            self._animate(served_lanes)
        else:
            self._finish_step()

    def _animate(self, lanes: list[int]) -> None:
        objects = []
        positions = {0: (self.CX - 30, self.CY - 76, 0, 17),
                     1: (self.CX + 76, self.CY - 30, -17, 0),
                     2: (self.CX + 30, self.CY + 76, 0, -17),
                     3: (self.CX - 76, self.CY + 30, 17, 0)}
        for lane in lanes:
            x, y, dx, dy = positions[lane]
            item = self.canvas.create_rectangle(x - 9, y - 9, x + 9, y + 9,
                                                fill=self.CAR_COLORS[lane], outline="white", width=2)
            objects.append((item, dx, dy))
        token = self.generation

        def frame(left: int) -> None:
            if token != self.generation:
                return
            for item, dx, dy in objects:
                self.canvas.move(item, dx, dy)
            if left > 1:
                self.animation_job = self.root.after(30, frame, left - 1)
            else:
                for item, _, _ in objects:
                    self.canvas.delete(item)
                self.animation_job = None
                self._finish_step()

        self.animation_job = self.root.after(30, frame, 8)

    def _finish_step(self) -> None:
        self.animation_job = None
        if self.amber:
            self.amber = False
            self._render()
        self.busy = False
        self._update_controls()
        if self.auto and self.env.t < self.env.horizon:
            self.auto_job = self.root.after(self.speed_ms.get(), self._auto_tick)

    def _auto_tick(self) -> None:
        self.auto_job = None
        if self.auto and self.controller.get() != "Human":
            self.agent_step()

    def toggle_auto(self) -> None:
        if self.auto:
            self._stop_auto()
        elif self.controller.get() != "Human" and self.env.t < self.env.horizon:
            self.auto = True
            self.auto_button.configure(text="Pause")
            self._update_controls()
            if not self.busy:
                self.auto_job = self.root.after(100, self._auto_tick)

    def _render(self) -> None:
        c = self.canvas
        c.delete("all")
        x, y = self.CX, self.CY
        c.create_rectangle(0, 0, self.WIDTH, self.HEIGHT, fill=self.BG, outline="")
        for bx, by, bw, bh in ((15, 15, 160, 90), (585, 15, 160, 90),
                                (15, 515, 160, 90), (585, 515, 160, 90)):
            c.create_rectangle(bx, by, bx + bw, by + bh, fill="#d5e9dd", outline="")
        c.create_rectangle(x - 70, 0, x + 70, self.HEIGHT, fill=self.ROAD, outline="")
        c.create_rectangle(0, y - 70, self.WIDTH, y + 70, fill=self.ROAD, outline="")
        c.create_rectangle(x - 70, y - 70, x + 70, y + 70, fill="#354958", outline="")
        c.create_line(x, 0, x, y - 80, fill="#c9d2d3", width=2, dash=(14, 11))
        c.create_line(x, y + 80, x, self.HEIGHT, fill="#c9d2d3", width=2, dash=(14, 11))
        c.create_line(0, y, x - 80, y, fill="#c9d2d3", width=2, dash=(14, 11))
        c.create_line(x + 80, y, self.WIDTH, y, fill="#c9d2d3", width=2, dash=(14, 11))
        for coords in ((x - 70, y - 73, x + 70, y - 73),
                       (x - 70, y + 73, x + 70, y + 73),
                       (x - 73, y - 70, x - 73, y + 70),
                       (x + 73, y - 70, x + 73, y + 70)):
            c.create_line(*coords, fill="#f5e9a1", width=4)
        for lane, (lx, ly) in enumerate(((x - 42, y - 85), (x + 85, y - 42),
                                         (x + 42, y + 85), (x - 85, y + 42))):
            green = lane % 2 == self.env.phase
            c.create_oval(lx - 13, ly - 13, lx + 13, ly + 13,
                          fill="#ffbe4a" if self.amber else ("#42d685" if green else "#f17371"), outline="white", width=3)
        if self.amber:
            phase_text = "AMBER / NO SERVICE"
        elif self.env.phase == 0:
            phase_text = "N / S GREEN"
        else:
            phase_text = "E / W GREEN"
        c.create_text(x, y, text=phase_text, fill="white", font=("Segoe UI", 13, "bold"))

        for lane, count in enumerate(self.env.queues):
            for idx in range(int(count)):
                locations = ((x - 32, y - 102 - idx * 18),
                             (x + 102 + idx * 18, y - 32),
                             (x + 32, y + 102 + idx * 18),
                             (x - 102 - idx * 18, y + 32))
                px, py = locations[lane]
                c.create_rectangle(px - 8, py - 7, px + 8, py + 7,
                                   fill=self.CAR_COLORS[lane], outline="#ecf6f7", width=1)
                c.create_line(px - 3, py - 2, px + 3, py - 2, fill="#f3fcff", width=2)
        labels = ((100, 54), (660, 54), (660, 566), (100, 566))
        for lane, (lx, ly) in enumerate(labels):
            c.create_text(lx, ly, text=f"{self.NAMES[lane]}  {self.env.queues[lane]} / {self.env.capacity}\n"
                          f"arrival rate {self.env.rates[lane]:.2f}",
                          fill="#173043", font=("Segoe UI", 10, "bold"), justify="center")

    def close(self) -> None:
        self._stop_auto()
        self.generation += 1
        if self.animation_job is not None:
            self.root.after_cancel(self.animation_job)
        self.root.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("small", "medium", "large"), default="large")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--model", type=Path, help="Optional agent .npz checkpoint")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    root = tk.Tk()
    app = TrafficApp(root, mode=args.mode, seed=args.seed)
    bundled = Path(__file__).parent / "models" / "demo_dqn.npz"
    if bundled.exists(): app.load_model(bundled, announce=False)
    if args.model is not None: app.load_model(args.model)
    root.mainloop()


if __name__ == "__main__":
    main()
