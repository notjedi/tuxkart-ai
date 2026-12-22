"""Throughput benchmark: env decisions/s per graphics preset, VAE and policy speed per device.

Usage: .venv/bin/python bench.py [--num_envs 8] [--decisions 200] [--frames_dir DIR]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.features import ACCELERATE, ACTION_SPACE, STATE_DIM
from src.model import ActorCritic
from src.utils import make_env
from src.vae.model import SmallVAE, preprocess

RACE_ARGS = {"track": "lighthouse", "kart": "tux", "reverse": False}


def bench_env(quality: str, num_envs: int, decisions: int, frames_dir: Path = None) -> float:
    venv = SubprocVecEnv(
        [make_env(i, quality, RACE_ARGS) for i in range(num_envs)], start_method="spawn"
    )
    try:
        obs = venv.reset()
        if frames_dir is not None:
            from PIL import Image

            Image.fromarray(obs["image"][0]).save(frames_dir / f"frame_{quality}.png")
        rng = np.random.default_rng(0)
        start = time.perf_counter()
        for _ in range(decisions):
            actions = rng.integers(0, ACTION_SPACE, size=(num_envs, len(ACTION_SPACE)))
            actions[:, 0] = ACCELERATE  # mostly drive forward, like a learning agent
            venv.step(actions)
        return decisions * num_envs / (time.perf_counter() - start)
    finally:
        venv.close()


def _sync(device: torch.device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def bench_nets(device: torch.device, batch: int, repeats: int = 50):
    vae = SmallVAE(64).to(device).eval()
    policy = ActorCritic(5 * 64 + STATE_DIM).to(device)
    frames = np.random.randint(0, 256, (batch, 96, 144), dtype=np.uint8)
    obs = np.random.randn(batch, 5 * 64 + STATE_DIM).astype(np.float32)

    def vae_step():
        with torch.no_grad():
            return vae.encode(preprocess(torch.from_numpy(frames).to(device)))[0].cpu().numpy()

    def policy_step():
        a, lp, v = policy.act(torch.from_numpy(obs).to(device))
        return a.cpu().numpy(), lp.cpu().numpy(), v.cpu().numpy()

    results = {}
    for name, fn in (("vae_encode", vae_step), ("policy_act", policy_step)):
        for _ in range(5):
            fn()
        _sync(device)
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        _sync(device)
        results[name] = (time.perf_counter() - start) / repeats * 1000
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=8)
    parser.add_argument("--decisions", type=int, default=200)
    parser.add_argument("--qualities", nargs="+", default=["hd", "sd", "ld"])
    parser.add_argument("--frames_dir", type=Path, default=None)
    args = parser.parse_args()

    devices = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else [])
    devices += [torch.device("cuda")] if torch.cuda.is_available() else []
    print(f"{'network':<12}{'device':<8}{'ms / batch of ' + str(args.num_envs):>20}")
    for device in devices:
        for name, ms in bench_nets(device, args.num_envs).items():
            print(f"{name:<12}{device.type:<8}{ms:>20.2f}")

    if args.frames_dir is not None:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'quality':<10}{'decisions/s (' + str(args.num_envs) + ' envs)':>26}")
    for quality in args.qualities:
        dps = bench_env(quality, args.num_envs, args.decisions, args.frames_dir)
        print(f"{quality:<10}{dps:>26.1f}")


if __name__ == "__main__":
    main()
