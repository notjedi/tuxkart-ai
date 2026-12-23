"""Turn vec-env observations into policy inputs and collect PPO rollouts.

Policy observation = [encoder output for the last `num_frames` frames, race state vector].
"""
from multiprocessing import connection
from typing import List

import numpy as np
import torch

from src.frame_stack import FrameStack
from src.ppo import RolloutBuffer
from src.road import RoadEncoder


class ObsEncoder:
    """Frozen road encoder: uint8 frames -> latents (B, zdim) as numpy.

    Frames are (B, 4, 96, 144), see `picture`; an encoder gets the first `inputs` layers, the ones it
    was trained on. `detail` is how the game has to render for it.
    """

    def __init__(self, model: RoadEncoder, device):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.zdim, self.inputs, self.detail = model.zdim, model.inputs, model.detail
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._run = self._latents
        if self.device.type == "cuda":  # half the time per batch; the first few batches are slow
            self._run = torch.compile(self._latents, dynamic=True)

    def _latents(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.encode(images.float() / 255).float()

    @torch.no_grad()
    def encode(self, images: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(images[:, : self.inputs])).to(self.device)
        return self._run(x).cpu().numpy()


def episode_stats(info: dict, ep_return: float, ep_length: int) -> dict:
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


class Games:
    """Lets every env of a vec env step at its own pace, so a race that restarts does not hold up the others."""

    def __init__(self, venv):
        self.venv, self.num_envs = venv, venv.num_envs
        self.remotes = list(getattr(venv, "remotes", []))  # only envs in their own processes can go ahead
        self.sent = {}

    def send(self, envs, actions):
        for i, action in zip(envs, actions):
            self.sent[int(i)] = action
            if self.remotes:
                self.remotes[i].send(("step", action))

    def receive(self, at_least: int) -> list:
        """[(env, observation, reward, done, info)] of the envs that are done with their step."""
        if not self.remotes:
            obs, rewards, dones, infos = self.venv.step(np.stack([self.sent[i] for i in range(self.num_envs)]))
            self.sent = {}
            return [(i, {k: v[i] for k, v in obs.items()}, rewards[i], dones[i], infos[i]) for i in range(self.num_envs)]
        got, at_least = [], min(at_least, len(self.sent))
        while len(got) < at_least:
            waiting = {self.remotes[i]: i for i in self.sent}
            for remote in connection.wait(list(waiting)):
                got.append((waiting[remote], *remote.recv()))
                del self.sent[waiting[remote]]
        return sorted(got, key=lambda g: g[0])


class RolloutCollector:
    """Steps a vec env with the current policy and fills a `RolloutBuffer`.

    Episodes continue across `collect` calls (the env and frame stacks persist).

    :param at_once: how many envs may step at the same time (default: all). With more envs than the computer
        can run, those with the fewest steps go first, so slow tracks do not keep everybody waiting at the end.
    """

    def __init__(self, venv, encoder: ObsEncoder, model, num_frames: int, policy_device, at_once: int = None):
        self.venv, self.games = venv, Games(venv)
        self.encoder = encoder
        self.model = model
        self.device = torch.device(policy_device)
        self.num_envs = venv.num_envs
        self.at_once = min(at_once or self.num_envs, self.num_envs) if self.games.remotes else self.num_envs
        self.stack = FrameStack(self.num_envs, num_frames, encoder.zdim)
        self.state = None
        self.memory = model.initial_state(self.num_envs)
        self.starts = np.ones(self.num_envs, bool)
        self.cut_off = np.zeros(self.num_envs, bool)  # the last step ended at the step cap
        self.ep_return = np.zeros(self.num_envs)
        self.ep_length = np.zeros(self.num_envs, int)

    def reset(self):
        obs = self.venv.reset()
        self.stack.reset_all(self.encoder.encode(obs["image"]))
        self.state = np.array(obs["state"], np.float32)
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
        """Fill the buffer. Every env makes the same number of steps, but not at the same time."""
        self.model.eval()
        num_steps = len(buffer.rewards)
        finished = []
        steps = np.zeros(self.num_envs, int)  # taken by each env
        waiting = np.arange(self.num_envs)
        while len(waiting) or self.games.sent:
            waiting = waiting[np.argsort(steps[waiting], kind="stable")]
            free = self.at_once - len(self.games.sent)
            ready, waiting = np.sort(waiting[:free]), waiting[free:]
            if len(ready):
                before = self.memory[ready]
                obs = self._policy_obs()[ready]
                actions, log_probs, values, after = self.model.act(torch.from_numpy(obs).to(self.device), before)
                actions, values = actions.cpu().numpy(), values.cpu().numpy()
                self.memory[ready] = after
                buffer.add((steps[ready], ready), obs=obs, actions=actions, log_probs=log_probs.cpu().numpy(), values=values,
                           states=before.cpu().numpy(), starts=self.starts[ready])
                later = (steps[ready] > 0) & ~self.cut_off[ready]
                buffer.next_values[steps[ready][later] - 1, ready[later]] = values[later]
                self.games.send(ready, actions)
            got = self.games.receive(max(1, self.at_once // 4))
            envs = np.array([g[0] for g in got])
            self._take_in(buffer, steps[envs], got, finished)
            steps[envs] += 1
            waiting = np.concatenate([waiting, envs[steps[envs] < num_steps]])

        last = self._value(self._policy_obs(), self.memory)
        buffer.next_values[-1, ~self.cut_off] = last[~self.cut_off]
        return finished

    def _take_in(self, buffer: RolloutBuffer, t: np.ndarray, got: list, finished: list):
        """Store what step `t` of these envs led to and get their next observation ready."""
        envs = np.array([g[0] for g in got])
        dones = np.array([bool(g[3]) for g in got])
        terminals = np.array([bool(g[4].get("terminal", False)) for g in got])
        rewards = np.array([g[2] for g in got], np.float32)
        buffer.add((t, envs), rewards=rewards, dones=dones, terminals=terminals)
        self.ep_return[envs] += rewards
        self.ep_length[envs] += 1
        self.cut_off[envs] = dones & ~terminals

        latents = self.encoder.encode(np.stack([g[1]["image"] for g in got]))
        for k in np.flatnonzero(dones):
            i, info = envs[k], got[k][4]
            if not terminals[k]:  # cut off by the step cap: bootstrap from the final obs
                final = info["terminal_observation"]
                z_final = self.encoder.encode(final["image"][None])[0]
                final_obs = np.concatenate([self.stack.peek_with(i, z_final), final["state"]])
                buffer.next_values[t[k], i] = self._value(final_obs[None].astype(np.float32), self.memory[i : i + 1])[0]
            finished.append(episode_stats(info, self.ep_return[i], self.ep_length[i]))
            self.ep_return[i] = 0
            self.ep_length[i] = 0
        self.stack.push(latents, envs)
        for k in np.flatnonzero(dones):
            self.stack.reset(envs[k], latents[k])  # first frame of the new episode
        self.state[envs] = np.stack([g[1]["state"] for g in got])
        self.starts[envs] = dones
        self.memory[torch.from_numpy(envs[dones]).to(self.device)] = 0  # new episode, blank memory
