"""PPO actor-critic over a flat observation: stacked VAE latents + race state."""
from typing import Sequence, Tuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from src.features import ACCELERATE, ACTION_SPACE

ACTION_SHAPE = ACTION_SPACE


class MultiCategorical:
    """Independent categorical distributions, one per action head."""

    def __init__(self, action_shape: Sequence[int]):
        self.action_shape = tuple(action_shape)
        self.dist = None

    def update_logits(self, logits: torch.Tensor) -> "MultiCategorical":
        self.dist = [Categorical(logits=split) for split in torch.split(logits, self.action_shape, dim=-1)]
        return self

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [d.log_prob(a) for d, a in zip(self.dist, torch.unbind(actions, dim=-1))], dim=-1
        ).sum(dim=-1)

    def entropy(self) -> torch.Tensor:
        return torch.stack([d.entropy() for d in self.dist], dim=-1).sum(dim=-1)

    def sample(self) -> torch.Tensor:
        return torch.stack([d.sample() for d in self.dist], dim=-1)

    def mode(self) -> torch.Tensor:
        return torch.stack([d.probs.argmax(dim=-1) for d in self.dist], dim=-1)


def _mlp(in_dim: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())


class ActorCritic(nn.Module):
    """Separate actor and critic MLPs on the same flat observation.

    The observation is `[latent_{t-4}, ..., latent_t, state_t]`, so every stacked frame
    reaches both heads.
    """

    def __init__(self, obs_dim: int, action_shape: Sequence[int] = ACTION_SHAPE, hidden: int = 256):
        super().__init__()
        self.action_shape = tuple(action_shape)
        self.actor = _mlp(obs_dim, hidden)
        self.policy_head = nn.Linear(hidden, int(np.sum(action_shape)))
        self.critic = _mlp(obs_dim, hidden)
        self.value_head = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        if self.action_shape == ACTION_SHAPE:  # start out mostly driving forward, not reversing
            with torch.no_grad():
                self.policy_head.bias[ACCELERATE] = 1.0

    def forward(self, obs: torch.Tensor) -> Tuple[MultiCategorical, torch.Tensor]:
        logits = self.policy_head(self.actor(obs))
        value = self.value_head(self.critic(obs)).squeeze(-1)
        return MultiCategorical(self.action_shape).update_logits(logits), value

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        dist, value = self(obs)
        actions = dist.mode() if deterministic else dist.sample()
        return actions, dist.log_prob(actions), value
