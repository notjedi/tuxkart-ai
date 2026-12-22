"""PPO core: GAE, rollout buffer, clipped loss and the update loop.

References:
    https://arxiv.org/abs/1707.06347
    https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py
"""
from dataclasses import asdict, dataclass
from typing import Dict, Iterator, Tuple

import numpy as np
import torch
from torch import nn

from src.model import ACTION_SHAPE


@dataclass
class PPOConfig:
    num_steps: int = 256
    gamma: float = 0.995  # looks ~18 s ahead at 11 decisions/s, so place and finish matter
    lam: float = 0.95
    lr: float = 3e-4
    adam_eps: float = 1e-5
    epochs: int = 4
    minibatch_size: int = 512
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    chunk: int = 16  # steps per training sequence, so the policy's memory is trained too

    def to_dict(self) -> dict:
        return asdict(self)


def compute_gae(rewards, values, next_values, terminals, dones, gamma: float, lam: float):
    """Generalized advantage estimation over (T, N) arrays.

    `next_values[t]` is V of the observation after step t; for a time-limit cut-off it is
    V of the final (pre-reset) observation. `terminals` stop bootstrapping; `dones`
    (terminal or cut-off) stop the advantage chain at the episode boundary.
    Returns (advantages, returns = advantages + values).
    """
    not_terminal = 1.0 - np.asarray(terminals, np.float32)
    not_done = 1.0 - np.asarray(dones, np.float32)
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros(rewards.shape[1:], np.float32)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * next_values[t] * not_terminal[t] - values[t]
        last = delta + gamma * lam * not_done[t] * last
        advantages[t] = last
    return advantages, advantages + values


class RolloutBuffer:
    """Fixed-length (T, N) rollout storage."""

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int, action_dims: int = len(ACTION_SHAPE),
                 state_size: int = 0):
        shape = (num_steps, num_envs)
        self.obs = np.zeros(shape + (obs_dim,), np.float32)
        self.actions = np.zeros(shape + (action_dims,), np.int64)
        self.log_probs = np.zeros(shape, np.float32)
        self.values = np.zeros(shape, np.float32)
        self.rewards = np.zeros(shape, np.float32)
        self.next_values = np.zeros(shape, np.float32)
        self.terminals = np.zeros(shape, bool)
        self.dones = np.zeros(shape, bool)
        self.starts = np.zeros(shape, bool)  # first step of an episode
        self.states = np.zeros(shape + (state_size,), np.float32)  # policy memory before each step

    def add(self, t: int, **fields):
        for name, value in fields.items():
            getattr(self, name)[t] = value

    def minibatches(self, advantages, returns, batch_size: int, rng, chunk: int = 1) -> Iterator[Dict[str, np.ndarray]]:
        """Yield every (t, env) sample exactly once, as shuffled sequences of `chunk` steps.

        Arrays are (chunk, sequences, ...) with chunk * sequences = `batch_size`; `states` is the
        policy memory at the start of each sequence.
        """
        num_steps, num_envs = self.log_probs.shape
        if num_steps % chunk or batch_size % chunk:
            raise ValueError(f"chunk {chunk} must divide num_steps {num_steps} and minibatch size {batch_size}")
        fields = {
            "obs": self.obs, "actions": self.actions, "log_probs": self.log_probs, "values": self.values,
            "starts": self.starts, "advantages": np.asarray(advantages, np.float32),
            "returns": np.asarray(returns, np.float32),
        }
        order = rng.permutation(num_steps // chunk * num_envs)
        for start in range(0, len(order), batch_size // chunk):
            idx = order[start : start + batch_size // chunk]
            first, env = idx // num_envs * chunk, idx % num_envs
            steps = first[None] + np.arange(chunk)[:, None]
            yield {**{k: v[steps, env] for k, v in fields.items()}, "states": self.states[first, env]}


def ppo_loss(model: nn.Module, batch: Dict[str, torch.Tensor], cfg: PPOConfig) -> Tuple[torch.Tensor, Dict[str, float]]:
    dist, values = model.evaluate(batch["obs"], batch["states"], batch["starts"])
    log_probs = dist.log_prob(batch["actions"])
    log_ratio = log_probs - batch["log_probs"]
    ratio = log_ratio.exp()

    adv = batch["advantages"]
    if cfg.norm_adv and adv.numel() > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    policy_loss = -torch.min(ratio * adv, torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv).mean()
    value_loss = 0.5 * ((values - batch["returns"]) ** 2).mean()
    entropy = dist.entropy().mean()
    loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy

    with torch.no_grad():
        stats = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.item(),
            "approx_kl": ((ratio - 1) - log_ratio).mean().item(),
            "clipfrac": ((ratio - 1).abs() > cfg.clip_eps).float().mean().item(),
        }
    return loss, stats


def ppo_update(model, optimizer, buffer: RolloutBuffer, cfg: PPOConfig, device, rng) -> Dict[str, float]:
    """Compute GAE from the buffer, then `cfg.epochs` shuffled minibatch passes."""
    advantages, returns = compute_gae(
        buffer.rewards, buffer.values, buffer.next_values, buffer.terminals, buffer.dones,
        cfg.gamma, cfg.lam,
    )
    model.train()
    totals: Dict[str, float] = {}
    count = 0
    for _ in range(cfg.epochs):
        for batch in buffer.minibatches(advantages, returns, cfg.minibatch_size, rng, cfg.chunk):
            batch = {k: torch.from_numpy(v).to(device) for k, v in batch.items()}
            loss, stats = ppo_loss(model, batch, cfg)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()
            for k, v in stats.items():
                totals[k] = totals.get(k, 0.0) + v
            count += 1
    stats = {k: v / max(count, 1) for k, v in totals.items()}
    returns_var = np.var(returns)
    stats["explained_variance"] = float(
        1 - np.var(returns - buffer.values) / returns_var if returns_var > 0 else 0.0
    )
    return stats
