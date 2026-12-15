"""MAPPO: centralized critic + shared actor (CTDE) for the 5-agent task.

- Actor: shared by all 5 agents, input = local 22-dim observation.
- Critic: centralized, input = joint observation of all 5 agents (5*22=110),
  trained on the team reward (mean of the 5 per-agent rewards).
- PPO with GAE, clipped ratio, optional entropy bonus.
"""

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from networks import Actor


class ValueNet(nn.Module):
    def __init__(self, global_dim=110, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x)


class MAPPO:
    def __init__(
        self,
        obs_dim,
        action_dim,
        global_dim,
        hidden=256,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip=0.2,
        epochs=10,
        minibatch=256,
        entropy_coef=0.01,
        value_coef=0.5,
        device=None,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.global_dim = global_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip = clip
        self.epochs = epochs
        self.minibatch = minibatch
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.actor = Actor(obs_dim, action_dim, hidden, 1.0).to(self.device)
        self.value = ValueNet(global_dim, hidden).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.value_optimizer = torch.optim.Adam(self.value.parameters(), lr=lr)

    def choose_actions(self, states, deterministic=True):
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            actions, _ = self.actor(
                states, deterministic=deterministic, with_logprob=False
            )
        return actions.cpu().numpy().astype(np.float32)

    def sample_actions(self, states):
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            actions, logprobs = self.actor(
                states, deterministic=False, with_logprob=True
            )
        return (
            actions.cpu().numpy().astype(np.float32),
            logprobs.squeeze(-1).cpu().numpy().astype(np.float32),
        )

    def value_of(self, global_state):
        x = torch.as_tensor(
            global_state, dtype=torch.float32, device=self.device
        )
        if x.dim() == 1:
            x = x.unsqueeze(0)
        with torch.no_grad():
            return self.value(x).squeeze(-1).cpu().numpy()

    def update(
        self,
        obs,
        global_obs,
        actions,
        logprobs,
        team_rewards,
        values,
        next_values,
        dones,
        terminals,
    ):
        T, N = logprobs.shape

        # GAE on the team reward; done resets the advantage, terminal (success)
        # also zeroes the bootstrap value.
        advantages = np.zeros(T, dtype=np.float32)
        last_adv = 0.0
        for t in reversed(range(T)):
            if t == T - 1:
                next_v = float(next_values[t])
                next_adv = 0.0
            elif dones[t] > 0.5:
                next_v = float(next_values[t])
                next_adv = 0.0
            else:
                next_v = float(values[t + 1])
                next_adv = last_adv
            delta = (
                float(team_rewards[t])
                + self.gamma * next_v * (1.0 - float(terminals[t]))
                - float(values[t])
            )
            last_adv = delta + self.gamma * self.gae_lambda * (1.0 - float(dones[t])) * next_adv
            advantages[t] = last_adv
        returns = advantages + values
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        obs_t = torch.as_tensor(obs.reshape(T * N, -1), dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(actions.reshape(T * N, -1), dtype=torch.float32, device=self.device)
        old_logp_t = torch.as_tensor(logprobs.reshape(T * N), dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(np.repeat(adv_norm, N), dtype=torch.float32, device=self.device)
        glob_t = torch.as_tensor(global_obs, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

        actor_losses = []
        value_losses = []
        for _ in range(self.epochs):
            perm = np.random.permutation(T * N)
            for start in range(0, T * N, self.minibatch):
                idx = perm[start : start + self.minibatch]
                new_logp = self.actor.log_prob_of(obs_t[idx], act_t[idx]).squeeze(-1)
                ratio = torch.exp(new_logp - old_logp_t[idx])
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv_t[idx]
                entropy = self.actor.entropy_of(obs_t[idx]).mean()
                actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()
                actor_losses.append(float(actor_loss.item()))

            perm = np.random.permutation(T)
            for start in range(0, T, self.minibatch):
                idx = perm[start : start + self.minibatch]
                value_pred = self.value(glob_t[idx]).squeeze(-1)
                value_loss = F.mse_loss(value_pred, ret_t[idx])
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.value.parameters(), 0.5)
                self.value_optimizer.step()
                value_losses.append(float(value_loss.item()))

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        }

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "value": self.value.state_dict(),
            },
            path,
        )

    def load_actor(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        return checkpoint

    def load(self, path):
        """Resume both actor and centralized value network."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        if "value" in checkpoint:
            self.value.load_state_dict(checkpoint["value"])
        return checkpoint
