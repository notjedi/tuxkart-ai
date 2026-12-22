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

    state_size = 0  # no memory

    def initial_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.state_size, device=self.value_head.weight.device)

    def evaluate(self, obs: torch.Tensor, state: torch.Tensor, starts: torch.Tensor):
        """Distribution and values for (time, batch, obs) sequences."""
        return self(obs)

    def value(self, obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self(obs)[1]

    @torch.no_grad()
    def act(self, obs: torch.Tensor, state: torch.Tensor = None, deterministic: bool = False):
        """(actions, log-probs, values, next memory state)."""
        dist, value = self(obs)
        actions = dist.mode() if deterministic else dist.sample()
        return actions, dist.log_prob(actions), value, state


class RecurrentActorCritic(nn.Module):
    """Actor and critic with a short memory each (GRU), so the policy can tell how the road and the
    kart have been moving. No layers are shared: value errors must not disturb the driving."""

    def __init__(self, obs_dim: int, action_shape: Sequence[int] = ACTION_SHAPE, hidden: int = 128):
        super().__init__()
        self.action_shape, self.hidden = tuple(action_shape), hidden
        self.state_size = 2 * hidden
        self.embed = nn.ModuleList([nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh()) for _ in range(2)])
        self.memory = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in range(2)])
        self.trunk = nn.ModuleList([nn.Sequential(nn.Linear(2 * hidden, hidden), nn.Tanh()) for _ in range(2)])
        self.policy_head = nn.Linear(hidden, int(np.sum(action_shape)))
        self.value_head = nn.Linear(hidden, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRUCell):
                nn.init.orthogonal_(m.weight_hh)
                nn.init.orthogonal_(m.weight_ih)
                nn.init.zeros_(m.bias_hh)
                nn.init.zeros_(m.bias_ih)
        nn.init.orthogonal_(self.policy_head.weight, gain=0.01)
        nn.init.orthogonal_(self.value_head.weight, gain=1.0)
        if self.action_shape == ACTION_SHAPE:
            with torch.no_grad():
                self.policy_head.bias[ACCELERATE] = 1.0

    def initial_state(self, n: int) -> torch.Tensor:
        return torch.zeros(n, self.state_size, device=self.value_head.weight.device)

    def _part(self, i: int, embedded: torch.Tensor, state: torch.Tensor):
        """One step of the actor (i=0) or critic (i=1): (features, new memory)."""
        state = self.memory[i](embedded, state)
        return self.trunk[i](torch.cat([embedded, state], dim=-1)), state

    def forward(self, obs: torch.Tensor, state: torch.Tensor):
        """One step: (action distribution, values, next memory state)."""
        actor, h_actor = self._part(0, self.embed[0](obs), state[:, : self.hidden])
        critic, h_critic = self._part(1, self.embed[1](obs), state[:, self.hidden :])
        dist = MultiCategorical(self.action_shape).update_logits(self.policy_head(actor))
        return dist, self.value_head(critic).squeeze(-1), torch.cat([h_actor, h_critic], dim=-1)

    def evaluate(self, obs: torch.Tensor, state: torch.Tensor, starts: torch.Tensor):
        """Replay (time, batch, obs) sequences from `state`, wiping memory where an episode starts."""
        keep = (~starts).to(obs.dtype).unsqueeze(-1)
        features = []
        for i in range(2):
            embedded, h, out = self.embed[i](obs), state[:, i * self.hidden : (i + 1) * self.hidden], []
            for t in range(len(obs)):
                h = self.memory[i](embedded[t], h * keep[t])
                out.append(h)
            features.append(self.trunk[i](torch.cat([embedded, torch.stack(out)], dim=-1)))
        dist = MultiCategorical(self.action_shape).update_logits(self.policy_head(features[0]))
        return dist, self.value_head(features[1]).squeeze(-1)

    def value(self, obs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return self(obs, state)[1]

    @torch.no_grad()
    def act(self, obs: torch.Tensor, state: torch.Tensor, deterministic: bool = False):
        """(actions, log-probs, values, next memory state)."""
        dist, value, state = self(obs, state)
        actions = dist.mode() if deterministic else dist.sample()
        return actions, dist.log_prob(actions), value, state


def build_policy(kind: str, obs_dim: int) -> nn.Module:
    return {"mlp": ActorCritic, "gru": RecurrentActorCritic}[kind](obs_dim)
