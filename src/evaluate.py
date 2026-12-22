"""Deterministic evaluation laps on several tracks at once, and colour videos of them."""
from pathlib import Path

import gym
import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.env import SkipFrame, StateObservation, STKAgent, STKEnv, STKReward
from src.features import ACTION_SPACE, STATE_DIM, depth_to_byte, to_gray
from src.frame_stack import FrameStack
from src.rollout import _episode_stats
from src.utils import STK, make_env

FPS = 1 / STK.STEP_SIZE


def check_layout(ckpt: dict):
    """Refuse checkpoints trained with other inputs or outputs (V1 had 31 state values, 6 heads)."""
    config = ckpt.get("config", {})
    found = (config.get("state_dim"), tuple(config.get("action_space", ())))
    if found != (STATE_DIM, ACTION_SPACE):
        raise ValueError(
            f"this policy was trained with state/action layout {found}, the code uses "
            f"{(STATE_DIM, ACTION_SPACE)}; check out the commit it was trained with (V1: 8f4fb5f)"
        )


def split_of(track: str) -> str:
    return "held_out" if track in STK.HELD_OUT else "train"


def make_eval_venv(tracks: list, race_args: dict, quality: str, max_steps: int) -> SubprocVecEnv:
    """One env per entry of `tracks` (repeat a track for more laps at once)."""
    return SubprocVecEnv(
        [make_env(1000 + i, quality, {**race_args, "track": [t]}, max_steps) for i, t in enumerate(tracks)],
        start_method="spawn",
    )


@torch.no_grad()
def evaluate(venv, encoder, model, num_frames: int, device, laps: int, deterministic: bool = True,
             on_step=None) -> list:
    """Drive `laps` laps in every env; returns one record per lap."""
    n = venv.num_envs
    stack = FrameStack(n, num_frames, encoder.zdim)
    obs = venv.reset()
    stack.reset_all(encoder.encode(obs["image"]))
    returns, lengths, done_laps, records = np.zeros(n), np.zeros(n, int), np.zeros(n, int), []
    model.eval()
    memory = model.initial_state(n)
    while (done_laps < laps).any():
        policy_obs = np.concatenate([stack.get(), np.asarray(obs["state"], np.float32)], axis=1)
        actions, _, _, memory = model.act(torch.from_numpy(policy_obs).to(device), memory, deterministic)
        actions = actions.cpu().numpy()
        obs, rewards, dones, infos = venv.step(actions)
        returns += rewards
        lengths += 1
        if on_step is not None:
            on_step(infos)
        latents = encoder.encode(obs["image"])
        stack.push(latents)
        memory = memory * torch.from_numpy(~np.asarray(dones, bool)).to(memory.device)[:, None]
        for i in np.flatnonzero(dones):
            if done_laps[i] < laps:
                stats = _episode_stats(infos[i], returns[i], lengths[i])
                records.append({"split": split_of(stats["track"]), "lap": int(done_laps[i]), **stats})
            done_laps[i] += 1
            returns[i], lengths[i] = 0, 0
            stack.reset(i, latents[i])
    return records


class ColourAgent(STKAgent):
    """Renders `scale` times larger in colour; hands the policy the usual small frame."""

    def __init__(self, graphics, race_args, env_id=0, scale=4):
        super().__init__(graphics, race_args, env_id)
        self.scale = scale
        self.frame_shape = (2, STK.HEIGHT, STK.WIDTH)
        self.image = np.zeros(self.frame_shape, np.uint8)
        self.frames = []

    def _advance(self, action=None):
        if self.ai_controlled:
            self.race.step()
        else:
            if action is not None:
                self._set_action(action)
            self.race.step(self.action)
        self.state.update()
        self._track_distances()
        view = self.race.render_data[0]
        rgb = np.asarray(view.image)
        s, h, w = self.scale, STK.HEIGHT, STK.WIDTH
        small = rgb.reshape(h, s, w, s, 3).mean(axis=(1, 3))
        depth = np.asarray(view.depth)[s // 2::s, s // 2::s]
        self.image = np.stack([to_gray(np.rint(small).astype(np.uint8)), depth_to_byte(depth)])
        self.frames.append(rgb.copy())


class CollectFrames(gym.Wrapper):
    """Hands every colour frame rendered since the last step to the caller via info."""

    def __init__(self, env, agent):
        super().__init__(env)
        self.agent = agent

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        info["frames"], self.agent.frames = self.agent.frames, []
        return obs, reward, done, info


def make_colour_env(race_args, scale, max_steps):
    def _init():
        graphics = STK.get_graphic_config("ld", STK.WIDTH * scale, STK.HEIGHT * scale)
        agent = ColourAgent(graphics, race_args, 0, scale)
        env = StateObservation(SkipFrame(STKReward(STKEnv(agent), max_steps=max_steps), 2))
        return CollectFrames(env, agent)

    return _init


def record_laps(tracks, race_args: dict, encoder, model, num_frames: int, device, out_dir: Path, tag: str,
                scale: int = 3, max_steps: int = 4000) -> list:
    """Save one lap per track as `<tag>_<track>.mp4` at game speed; returns the lap records."""
    import imageio.v2 as imageio

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for track in tracks:
        venv = SubprocVecEnv([make_colour_env({**race_args, "track": [track]}, scale, max_steps)], start_method="spawn")
        try:
            with imageio.get_writer(out_dir / f"{tag}_{track}.mp4", fps=FPS, macro_block_size=8) as video:
                def write(infos):
                    for frame in infos[0]["frames"]:
                        video.append_data(frame)

                records += evaluate(venv, encoder, model, num_frames, device, 1, on_step=write)
        finally:
            venv.close()
    return records
