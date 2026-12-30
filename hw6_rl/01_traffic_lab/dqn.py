"""Provided black box. Students need only DQNAgent.values/act/update."""
from collections import deque
import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    def __init__(self, nonlinear=True):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(9,64), (nn.ReLU() if nonlinear else nn.Identity()), nn.Linear(64,64), (nn.ReLU() if nonlinear else nn.Identity()), nn.Linear(64,2))

    def forward(self, states):
        return self.layers(states)


class DQNAgent:
    def __init__(self, seed=0, gamma=0.95, lr=5e-4, nonlinear=True):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.online, self.target = QNetwork(nonlinear), QNetwork(nonlinear)
        self.target.load_state_dict(self.online.state_dict())
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=lr)
        self.memory = deque(maxlen=20000)
        self.action_rng = np.random.default_rng(np.random.SeedSequence([seed, 21]))
        self.replay_rng = np.random.default_rng(np.random.SeedSequence([seed, 22]))
        self.gamma, self.steps, self.updates, self.samples = gamma, 0, 0, 0

    @torch.no_grad()
    def values(self, obs):
        return self.online(torch.as_tensor(obs, dtype=torch.float32).reshape(1,9))[0].numpy().copy()

    def act(self, obs, epsilon):
        if self.action_rng.random() < epsilon:
            return int(self.action_rng.integers(2))
        q = self.values(obs)
        return int(self.action_rng.choice(np.flatnonzero(q == q.max())))

    def _next_values(self, next_states):
        """Standard DQN bootstrap, called under torch.no_grad()."""
        return self.target(next_states).max(1, keepdim=True).values

    def update(self, obs, action, reward, next_obs, terminated):
        self.memory.append((obs.copy(), action, reward, next_obs.copy(), terminated))
        self.steps += 1
        if self.steps >= 500 and self.steps % 4 == 0:
            ix = self.replay_rng.choice(len(self.memory), 32, replace=False)
            s, a, r, nxt, term = zip(*(self.memory[int(i)] for i in ix))
            s = torch.tensor(np.asarray(s), dtype=torch.float32)
            nxt = torch.tensor(np.asarray(nxt), dtype=torch.float32)
            a = torch.tensor(a, dtype=torch.long).reshape(-1,1)
            r = torch.tensor(r, dtype=torch.float32).reshape(-1,1)
            term = torch.tensor(term, dtype=torch.float32).reshape(-1,1)
            with torch.no_grad():
                y = r + self.gamma * (1-term) * self._next_values(nxt)
            pred = self.online(s).gather(1,a)
            loss = nn.functional.smooth_l1_loss(pred,y)
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.online.parameters(),10)
            self.optimizer.step()
            self.updates += 1
            self.samples += 32
        if self.steps % 500 == 0:
            self.target.load_state_dict(self.online.state_dict())
