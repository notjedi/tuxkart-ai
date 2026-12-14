"""Train the V1 PPO agent on SuperTuxKart with a frozen SmallVAE image encoder.

Usage: .venv/bin/python train.py [--track lighthouse] [--total_steps 10000000] [--resume]
"""
import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch.utils.tensorboard import SummaryWriter

from src.device import load_checkpoint, resolve_device
from src.features import STATE_DIM
from src.model import ActorCritic
from src.ppo import PPOConfig, RolloutBuffer, ppo_update
from src.rollout import ObsEncoder, RolloutCollector, run_episode
from src.utils import STK, Logger, make_env
from src.vae.model import SmallVAE

ROOT = Path(__file__).absolute().parent
NUM_FRAMES = 5


def _reverse(value: str):
    value = value.lower()
    if value not in ("true", "false", "random"):
        raise argparse.ArgumentTypeError("use true, false or random")
    return None if value == "random" else value == "true"


def parse_args(argv=None):
    defaults = PPOConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # environment
    p.add_argument("--track", type=str, nargs="+", choices=STK.TRACKS + ["random"], default=["lighthouse"],
                   help="one or more tracks to draw from each episode, or random")
    p.add_argument("--kart", type=str, choices=STK.KARTS + ["random"], default="tux")
    p.add_argument("--reverse", type=_reverse, default=False, help="true, false or random")
    p.add_argument("--num_karts", type=int, default=5)
    p.add_argument("--difficulty", type=int, default=1)
    p.add_argument("--quality", type=str, choices=list(STK.GRAPHICS), default=STK.DEFAULT_QUALITY)
    p.add_argument("--max_steps", type=int, default=4000, help="sim steps per episode (2 per decision)")
    # rollout / PPO
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--pin_tracks", action="store_true",
                   help="give env i the track list[i %% n] for good, so resets are fast restarts")
    p.add_argument("--stick_episodes", type=int, default=1,
                   help="with several tracks, race each drawn track this many episodes before drawing again")
    p.add_argument("--num_steps", type=int, default=defaults.num_steps)
    p.add_argument("--total_steps", type=int, default=10_000_000, help="agent decisions, all envs")
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--ent_coef", type=float, default=defaults.ent_coef)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--minibatch_size", type=int, default=defaults.minibatch_size)
    # models and devices
    p.add_argument("--vae_path", type=Path, default=ROOT / "models" / "vae-best.pth")
    p.add_argument("--vae_device", type=str, default="auto", help="locked by bench.py: mps on Apple")
    p.add_argument("--policy_device", type=str, default="cpu", help="locked by bench.py: tiny MLP")
    # bookkeeping
    p.add_argument("--eval_interval", type=int, default=10, help="updates between eval episodes")
    p.add_argument("--save_dir", type=Path, default=ROOT / "models")
    p.add_argument("--log_dir", type=Path, default=ROOT / "tensorboard")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init_from", type=Path, default=None,
                   help="start a new run from another run's policy weights (same VAE required)")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


def env_race_args(race_args: dict, env_id: int, pin_tracks: bool) -> dict:
    """Race args for one env. Pinned, env i always races tracks[i % n]: one track per env lets
    every reset be a ~3 ms restart instead of a ~600 ms rebuild, while the batch still mixes tracks."""
    if not pin_tracks:
        return race_args
    tracks = race_args["track"]
    if "random" in tracks:
        raise ValueError("--pin_tracks needs a list of named tracks, not random")
    return {**race_args, "track": [tracks[env_id % len(tracks)]]}


def vae_fingerprint(path: Path) -> str:
    """sha256 of the VAE checkpoint file, stored with the policy it was trained against."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_vae_match(ckpt: dict, vae_path: Path):
    """Refuse to pair a policy with a VAE other than the one it was trained on."""
    expected = ckpt.get("config", {}).get("vae_sha256")
    if expected is not None and expected != vae_fingerprint(vae_path):
        raise ValueError(
            f"{vae_path} is a different VAE from the one this policy was trained with; "
            "its latents would not mean what the policy expects"
        )


def init_model_from(model, ckpt_path: Path, vae_path: Path, device):
    """Copy policy weights from another run's checkpoint (curriculum warm start)."""
    ckpt = load_checkpoint(ckpt_path, device)
    check_vae_match(ckpt, vae_path)
    model.load_state_dict(ckpt["model"])


def load_vae(path: Path, device) -> SmallVAE:
    ckpt = load_checkpoint(path, device)
    vae = SmallVAE(ckpt["zdim"])
    vae.load_state_dict(ckpt["model"])
    return vae


def main(args):
    latest_path, best_path = args.save_dir / "ppo-latest.pth", args.save_dir / "ppo-best.pth"
    if latest_path.exists() and not args.resume:
        raise FileExistsError(
            f"{latest_path} exists; pass --resume to continue it or --save_dir for a new run"
        )
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    vae_device = resolve_device(args.vae_device)
    policy_device = resolve_device(args.policy_device)
    race_args = {
        "track": args.track,
        "kart": None if args.kart == "random" else args.kart,
        "reverse": args.reverse,
        "num_karts": args.num_karts,
        "difficulty": args.difficulty,
    }
    cfg = PPOConfig(
        num_steps=args.num_steps, lr=args.lr, ent_coef=args.ent_coef, gamma=args.gamma,
        epochs=args.epochs, minibatch_size=args.minibatch_size,
    )

    encoder = ObsEncoder(load_vae(args.vae_path, vae_device), vae_device)
    obs_dim = NUM_FRAMES * encoder.zdim + STATE_DIM
    model = ActorCritic(obs_dim).to(policy_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    vae_sha256 = vae_fingerprint(args.vae_path)
    update, global_step, best_return = 0, 0, -float("inf")
    if args.resume and latest_path.exists():
        ckpt = load_checkpoint(latest_path, policy_device)
        check_vae_match(ckpt, args.vae_path)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        update, global_step, best_return = ckpt["update"], ckpt["global_step"], ckpt["best_return"]
        print(f"resumed from update {update}, step {global_step}")
    elif args.init_from is not None:
        init_model_from(model, args.init_from, args.vae_path, policy_device)
        print(f"initialised policy from {args.init_from}")

    def save(path: Path):
        config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": update,
                "global_step": global_step, "best_return": best_return,
                "config": {**config, "zdim": encoder.zdim, "num_frames": NUM_FRAMES, "vae_sha256": vae_sha256},
            },
            path,
        )

    logger = Logger(SummaryWriter(args.log_dir / "ppo"))
    venv = SubprocVecEnv(
        [
            make_env(i, args.quality, env_race_args(race_args, i, args.pin_tracks), args.max_steps,
                     args.stick_episodes)
            for i in range(args.num_envs)
        ],
        start_method="spawn",
    )
    eval_venv = None
    try:
        collector = RolloutCollector(venv, encoder, model, NUM_FRAMES, policy_device)
        collector.reset()
        buffer = RolloutBuffer(cfg.num_steps, args.num_envs, obs_dim)
        while global_step < args.total_steps:
            start = time.perf_counter()
            episodes = collector.collect(buffer)
            global_step += cfg.num_steps * args.num_envs
            sps = cfg.num_steps * args.num_envs / (time.perf_counter() - start)
            stats = ppo_update(model, optimizer, buffer, cfg, policy_device, np_rng)
            update += 1
            logger.log_episodes(episodes, global_step)
            logger.log_update(stats, sps, global_step)
            mean_return = np.mean([e["return"] for e in episodes]) if episodes else float("nan")
            print(
                f"update {update:5d}  step {global_step:9d}  sps {sps:6.0f}  episodes {len(episodes):3d}  "
                f"return {mean_return:8.2f}  kl {stats['approx_kl']:.4f}  ev {stats['explained_variance']:.2f}",
                flush=True,
            )

            if update % args.eval_interval == 0:
                if eval_venv is None:
                    eval_venv = SubprocVecEnv(
                        [make_env(args.num_envs, args.quality, race_args, args.max_steps)],
                        start_method="spawn",
                    )
                episode = run_episode(eval_venv, encoder, model, NUM_FRAMES, policy_device)
                logger.log_eval(episode, global_step)
                print(f"eval  return {episode['return']:.2f}  progress {episode['progress']:.2f}  {episode['reason']}")
                if episode["return"] > best_return:
                    best_return = episode["return"]
                    save(best_path)
            save(latest_path)
    finally:
        venv.close()
        if eval_venv is not None:
            eval_venv.close()
        logger.writer.close()


if __name__ == "__main__":
    main(parse_args())
