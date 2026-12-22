"""Turn vec-env observations into policy inputs and collect PPO rollouts.

Policy observation = [VAE latents of the last `num_frames` frames, race state vector].
"""
from typing import List

import numpy as np
import torch

from src.frame_stack import FrameStack
from src.ppo import RolloutBuffer
from src.vae.model import SmallVAE, preprocess


class ObsEncoder:
    """Frozen image encoder (VAE or RoadEncoder): uint8 frames -> latents (B, zdim) as numpy.

    Frames are (B, 2, 96, 144), grey and depth; an encoder gets the first `inputs` layers, the ones it
    was trained on. Plain (B, 96, 144) grey frames work too.
    """

    def __init__(self, vae: SmallVAE, device):
        self.device = torch.device(device)
        self.vae = vae.to(self.device).eval()
        self.zdim = vae.zdim
        self.inputs = getattr(vae, "inputs", 1)
        for p in self.vae.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def encode(self, images: np.ndarray) -> np.ndarray:
        if images.ndim == 4:
            images = images[:, : self.inputs]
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
        "reverse": bool(info.get("reverse", False)),
        "return": float(ep_return),
        "length": int(ep_length),
        "progress": float(info.get("progress", 0.0)),
        "finished": finished,
        "finish_time": float(info.get("finish_time", 0.0)),
        "reason": reason,
        "place": int(info.get("position", 0)),
        **info.get("summary", {}),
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
        self.memory = model.initial_state(self.num_envs)
        self.starts = np.ones(self.num_envs, bool)
        self.ep_return = np.zeros(self.num_envs)
        self.ep_length = np.zeros(self.num_envs, int)

    def reset(self):
        obs = self.venv.reset()
        self.stack.reset_all(self.encoder.encode(obs["image"]))
        self.state = np.asarray(obs["state"], np.float32)
        self.memory = self.model.initial_state(self.num_envs)
        self.starts[:] = True
        self.ep_return[:] = 0
        self.ep_length[:] = 0

    def _policy_obs(self) -> np.ndarray:
        return np.concatenate([self.stack.get(), self.state], axis=1)

    def _value(self, obs: np.ndarray, memory: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return self.model.value(torch.from_numpy(obs).to(self.device), memory).cpu().numpy()

    def collect(self, buffer: RolloutBuffer) -> List[dict]:
        self.model.eval()
        num_steps = len(buffer.rewards)
        boot = {}  # (t, env) -> V(final obs) for time-limit cut-offs
        finished = []
        for t in range(num_steps):
            obs = self._policy_obs()
            before, starts = self.memory, self.starts.copy()
            actions, log_probs, values, self.memory = self.model.act(torch.from_numpy(obs).to(self.device), before)
            actions = actions.cpu().numpy()
            next_obs, rewards, dones, infos = self.venv.step(actions)
            terminals = np.array([bool(info.get("terminal", False)) for info in infos])
            buffer.add(
                t, obs=obs, actions=actions, log_probs=log_probs.cpu().numpy(),
                values=values.cpu().numpy(), rewards=rewards, dones=dones, terminals=terminals,
                states=before.cpu().numpy(), starts=starts,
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
                    boot[(t, i)] = self._value(final_obs[None].astype(np.float32), self.memory[i : i + 1])[0]
                finished.append(_episode_stats(info, self.ep_return[i], self.ep_length[i]))
                self.ep_return[i] = 0
                self.ep_length[i] = 0

            self.stack.push(latents)
            for i in np.flatnonzero(dones):
                self.stack.reset(i, latents[i])  # first frame of the new episode
            self.state = np.asarray(next_obs["state"], np.float32)
            self.starts = np.asarray(dones, bool)
            self.memory = self.memory * torch.from_numpy(~self.starts).to(self.device)[:, None]  # new episode, blank memory

        buffer.next_values[:-1] = buffer.values[1:]
        buffer.next_values[-1] = self._value(self._policy_obs(), self.memory)
        for (t, i), value in boot.items():
            buffer.next_values[t, i] = value
        return finished
