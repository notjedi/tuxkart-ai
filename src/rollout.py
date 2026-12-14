"""Turn vec-env observations into policy inputs and collect PPO rollouts.

Policy observation = [VAE latents of the last `num_frames` frames, race state vector].
"""
from typing import Callable, List, Optional

import numpy as np
import torch

from src.frame_stack import FrameStack
from src.ppo import RolloutBuffer
from src.vae.model import SmallVAE, preprocess


class ObsEncoder:
    """Frozen VAE: uint8 frames (B, 96, 144) -> latent means (B, zdim) as numpy."""

    def __init__(self, vae: SmallVAE, device):
        self.device = torch.device(device)
        self.vae = vae.to(self.device).eval()
        self.zdim = vae.zdim
        for p in self.vae.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, images: np.ndarray) -> np.ndarray:
        x = preprocess(torch.from_numpy(np.ascontiguousarray(images)).to(self.device))
        return self.vae.encode(x)[0].float().cpu().numpy()


def _episode_stats(info: dict, ep_return: float, ep_length: int) -> dict:
    finished = bool(info.get("finish_time", 0) > 0)
    if info.get("early_end_reason"):
        reason = info["early_end_reason"]
    elif finished:
        reason = "finished"
    elif info.get("truncated"):
        reason = "time_limit"
    else:
        reason = "unknown"
    return {
        "track": info.get("track", "unknown"),
        "return": float(ep_return),
        "length": int(ep_length),
        "progress": float(info.get("progress", 0.0)),
        "finished": finished,
        "finish_time": float(info.get("finish_time", 0.0)),
        "reason": reason,
    }


class RolloutCollector:
    """Steps a vec env with the current policy and fills a `RolloutBuffer`.

    Episodes continue across `collect` calls (the env and frame stacks persist).
    """

    def __init__(self, venv, encoder: ObsEncoder, model, num_frames: int, policy_device):
        self.venv = venv
        self.encoder = encoder
        self.model = model
        self.device = torch.device(policy_device)
        self.num_envs = venv.num_envs
        self.stack = FrameStack(self.num_envs, num_frames, encoder.zdim)
        self.state = None
        self.ep_return = np.zeros(self.num_envs)
        self.ep_length = np.zeros(self.num_envs, int)

    def reset(self):
        obs = self.venv.reset()
        self.stack.reset_all(self.encoder.encode(obs["image"]))
        self.state = np.asarray(obs["state"], np.float32)
        self.ep_return[:] = 0
        self.ep_length[:] = 0

    def _policy_obs(self) -> np.ndarray:
        return np.concatenate([self.stack.get(), self.state], axis=1)

    def _value(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.model(torch.from_numpy(obs).to(self.device))[1].cpu().numpy()

    def collect(self, buffer: RolloutBuffer) -> List[dict]:
        self.model.eval()
        num_steps = len(buffer.rewards)
        boot = {}  # (t, env) -> V(final obs) for time-limit cut-offs
        finished = []
        for t in range(num_steps):
            obs = self._policy_obs()
            actions, log_probs, values = self.model.act(torch.from_numpy(obs).to(self.device))
            actions = actions.cpu().numpy()
            next_obs, rewards, dones, infos = self.venv.step(actions)
            terminals = np.array([bool(info.get("terminal", False)) for info in infos])
            buffer.add(
                t, obs=obs, actions=actions, log_probs=log_probs.cpu().numpy(),
                values=values.cpu().numpy(), rewards=rewards, dones=dones, terminals=terminals,
            )
            self.ep_return += rewards
            self.ep_length += 1

            latents = self.encoder.encode(next_obs["image"])
            for i in np.flatnonzero(dones):
                info = infos[i]
                if not terminals[i]:  # cut off by the step cap: bootstrap from the final obs
                    final = info["terminal_observation"]
                    z_final = self.encoder.encode(final["image"][None])[0]
                    final_obs = np.concatenate([self.stack.peek_with(i, z_final), final["state"]])
                    boot[(t, i)] = self._value(final_obs[None].astype(np.float32))[0]
                finished.append(_episode_stats(info, self.ep_return[i], self.ep_length[i]))
                self.ep_return[i] = 0
                self.ep_length[i] = 0

            self.stack.push(latents)
            for i in np.flatnonzero(dones):
                self.stack.reset(i, latents[i])  # first frame of the new episode
            self.state = np.asarray(next_obs["state"], np.float32)

        buffer.next_values[:-1] = buffer.values[1:]
        buffer.next_values[-1] = self._value(self._policy_obs())
        for (t, i), value in boot.items():
            buffer.next_values[t, i] = value
        return finished


def run_episode(
    venv1,
    encoder: ObsEncoder,
    model,
    num_frames: int,
    policy_device,
    deterministic: bool = True,
    on_frame: Optional[Callable[[np.ndarray], None]] = None,
) -> dict:
    """Play one episode in a single-env vec env and return its stats."""
    device = torch.device(policy_device)
    stack = FrameStack(1, num_frames, encoder.zdim)
    obs = venv1.reset()
    stack.reset_all(encoder.encode(obs["image"]))
    state = np.asarray(obs["state"], np.float32)
    ep_return, length = 0.0, 0
    model.eval()
    while True:
        policy_obs = np.concatenate([stack.get(), state], axis=1)
        actions = model.act(torch.from_numpy(policy_obs).to(device), deterministic)[0].cpu().numpy()
        obs, rewards, dones, infos = venv1.step(actions)
        ep_return += float(rewards[0])
        length += 1
        if dones[0]:
            if on_frame is not None:
                on_frame(infos[0]["terminal_observation"]["image"])
            return _episode_stats(infos[0], ep_return, length)
        if on_frame is not None:
            on_frame(obs["image"][0])
        stack.push(encoder.encode(obs["image"]))
        state = np.asarray(obs["state"], np.float32)
