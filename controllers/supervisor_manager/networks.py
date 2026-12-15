"""SAC 的 Actor / 双 Q Critic。"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=256, max_action=1.0):
        super().__init__()
        self.max_action = max_action
        self.l1 = nn.Linear(state_dim, hidden)
        self.l2 = nn.Linear(hidden, hidden)
        self.mean_layer = nn.Linear(hidden, action_dim)
        self.log_std_layer = nn.Linear(hidden, action_dim)

    def forward(self, x, deterministic=False, with_logprob=True):
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        mean = self.mean_layer(x)
        log_std = torch.clamp(self.log_std_layer(x), -20, 2)
        std = torch.exp(log_std)

        dist = Normal(mean, std)
        raw_action = mean if deterministic else dist.rsample()

        if with_logprob:
            log_prob = dist.log_prob(raw_action).sum(dim=-1, keepdim=True)
            # tanh 压缩带来的雅可比修正
            log_prob -= (
                2.0 * (np.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
            ).sum(dim=-1, keepdim=True)
        else:
            log_prob = None

        action = self.max_action * torch.tanh(raw_action)
        return action, log_prob

    def log_prob_of(self, x, action):
        """Log-probability of a given (already tanh-squashed) action under the current policy."""
        h = F.relu(self.l1(x))
        h = F.relu(self.l2(h))
        mean = self.mean_layer(h)
        log_std = torch.clamp(self.log_std_layer(h), -20, 2)
        std = torch.exp(log_std)

        scaled = torch.clamp(action / self.max_action, -0.999999, 0.999999)
        raw_action = torch.atanh(scaled)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(raw_action).sum(dim=-1, keepdim=True)
        log_prob -= (
            2.0 * (np.log(2.0) - raw_action - F.softplus(-2.0 * raw_action))
        ).sum(dim=-1, keepdim=True)
        return log_prob

    def entropy_of(self, x):
        h = F.relu(self.l1(x))
        h = F.relu(self.l2(h))
        mean = self.mean_layer(h)
        log_std = torch.clamp(self.log_std_layer(h), -20, 2)
        dist = Normal(mean, torch.exp(log_std))
        return dist.entropy().sum(dim=-1)


class Critic(nn.Module):
    """Twin Q：两个独立 Q 网络，取 min 抑制过估计。"""

    def __init__(self, state_dim, action_dim, hidden=256):
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=-1)
        return self.q1(sa), self.q2(sa)
