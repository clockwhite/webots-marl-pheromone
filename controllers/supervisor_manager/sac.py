"""参数共享 SAC。

5 个智能体共用同一个 Actor/Critic；每个时间步把每个智能体的
(s_i, a_i, r_i, s'_i) 分别存进回放池，相当于“共享参数的独立 SAC”。
"""

import copy
import math
import os

import numpy as np
import torch
import torch.nn.functional as F

from networks import Actor, Critic


class SAC:
    def __init__(
        self,
        state_dim,
        action_dim,
        max_action=1.0,
        hidden=256,
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        batch_size=256,
        alpha_min=0.0,
        device=None,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.max_action = float(max_action)
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.alpha_min = float(alpha_min)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.actor = Actor(state_dim, action_dim, hidden, self.max_action).to(self.device)
        self.critic = Critic(state_dim, action_dim, hidden).to(self.device)
        self.critic_target = copy.deepcopy(self.critic).to(self.device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr)

        # 自动温度系数：学习 log_alpha 保证 alpha > 0
        self.target_entropy = -float(action_dim)
        self.log_alpha = torch.zeros(1, requires_grad=True, device=self.device)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def choose_action(self, state, deterministic=False):
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            action, _ = self.actor(state, deterministic=deterministic, with_logprob=False)
        return action.cpu().numpy().flatten()

    def choose_actions(self, states, deterministic=False):
        """一次前向为 N 个智能体出动作（参数共享）。"""
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            actions, _ = self.actor(states, deterministic=deterministic, with_logprob=False)
        return actions.cpu().numpy().astype(np.float32)

    def learn(self, buffer):
        if len(buffer) < max(32, self.batch_size // 8):
            return None

        batch_size = min(self.batch_size, len(buffer))
        states, actions, rewards, next_states, dones = buffer.sample(batch_size, self.device)
        alpha = self.log_alpha.exp().detach()

        with torch.no_grad():
            next_actions, next_log_probs = self.actor(next_states)
            target_q1, target_q2 = self.critic_target(next_states, next_actions)
            target_q = rewards + self.gamma * (1.0 - dones) * (
                torch.min(target_q1, target_q2) - alpha * next_log_probs
            )

        current_q1, current_q2 = self.critic(states, actions)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        for param in self.critic.parameters():
            param.requires_grad_(False)

        new_actions, log_probs = self.actor(states)
        q1, q2 = self.critic(states, new_actions)
        actor_loss = (alpha * log_probs - torch.min(q1, q2)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for param in self.critic.parameters():
            param.requires_grad_(True)

        alpha_loss = -(
            self.log_alpha.exp() * (log_probs.detach() + self.target_entropy)
        ).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        if self.alpha_min > 0.0:
            with torch.no_grad():
                self.log_alpha.clamp_(min=math.log(self.alpha_min))

        with torch.no_grad():
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.mul_(1.0 - self.tau).add_(self.tau * param)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
        }

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "critic_target": self.critic_target.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.critic_target.load_state_dict(checkpoint["critic_target"])
        if "log_alpha" in checkpoint:
            self.log_alpha.data.copy_(checkpoint["log_alpha"].to(self.device))
        return checkpoint

    def load_actor(self, path):
        """Load only the actor (works for SAC and MAPPO checkpoints)."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(checkpoint["actor"])
        return checkpoint
