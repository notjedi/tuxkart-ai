"""Run a trained V1 agent for a few episodes and print how it did.

Usage: .venv/bin/python eval.py [--model_path models/ppo-best.pth] [--render]
"""
import argparse
from pathlib import Path

import torch
from stable_baselines3.common.vec_env import SubprocVecEnv

from src.device import load_checkpoint, resolve_device
from src.features import STATE_DIM
from src.model import ActorCritic
from src.rollout import ObsEncoder, run_episode
from src.utils import STK, make_env
from train import _reverse, check_vae_match, load_vae

ROOT = Path(__file__).absolute().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model_path", type=Path, default=ROOT / "models" / "ppo-best.pth")
    p.add_argument("--vae_path", type=Path, default=ROOT / "models" / "vae-best.pth")
    p.add_argument("--track", type=str, choices=STK.TRACKS + ["random"], default="lighthouse")
    p.add_argument("--kart", type=str, choices=STK.KARTS, default="tux")
    p.add_argument("--reverse", type=_reverse, default=False, help="true, false or random")
    p.add_argument("--num_karts", type=int, default=5)
    p.add_argument("--quality", type=str, choices=list(STK.GRAPHICS), default=STK.DEFAULT_QUALITY)
    p.add_argument("--max_steps", type=int, default=4000, help="sim steps per episode (2 per decision)")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of the mode")
    p.add_argument("--render", action="store_true", help="show the agent's frames in a window")
    p.add_argument("--fps", type=float, default=0, help="with --render, show at most this many frames/s (0: as fast as possible)")
    p.add_argument("--device", type=str, default="auto", help="VAE device; the policy runs on cpu")
    return p.parse_args(argv)


def main(args):
    vae_device = resolve_device(args.device)
    policy_device = torch.device("cpu")
    encoder = ObsEncoder(load_vae(args.vae_path, vae_device), vae_device)
    ckpt = load_checkpoint(args.model_path, policy_device)
    check_vae_match(ckpt, args.vae_path)
    num_frames = ckpt["config"]["num_frames"]
    model = ActorCritic(num_frames * encoder.zdim + STATE_DIM)
    model.load_state_dict(ckpt["model"])

    on_frame = None
    if args.render:
        import matplotlib.pyplot as plt

        plt.ion()
        view = plt.imshow(torch.zeros(96, 144), cmap="gray", vmin=0, vmax=255)
        plt.axis("off")

        import time

        frame_time, last = (1 / args.fps if args.fps > 0 else 0), [time.perf_counter()]

        def on_frame(image):
            view.set_data(image)
            plt.pause(max(0.001, frame_time - (time.perf_counter() - last[0])))
            last[0] = time.perf_counter()

    race_args = {"track": args.track, "kart": args.kart, "reverse": args.reverse, "num_karts": args.num_karts}
    venv = SubprocVecEnv([make_env(0, args.quality, race_args, args.max_steps)], start_method="spawn")
    try:
        for i in range(args.episodes):
            ep = run_episode(venv, encoder, model, num_frames, policy_device, not args.stochastic, on_frame)
            print(
                f"episode {i}: return {ep['return']:.2f}  progress {ep['progress']:.2f}  "
                f"finished {ep['finished']}  finish_time {ep['finish_time']:.1f}  "
                f"length {ep['length']}  end: {ep['reason']}"
            )
    finally:
        venv.close()


if __name__ == "__main__":
    main(parse_args())
