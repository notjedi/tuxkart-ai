"""Train the PPO agent on SuperTuxKart with a frozen image encoder (RoadEncoder, or the older SmallVAE).

Usage: .venv/bin/python train.py --run_name my-run --pin_tracks --num_envs 18 [--total_steps 8000000] [--resume]
Everything the run produces goes in runs/<run_name>/ (see src/runlog.py).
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
from src.evaluate import check_layout, evaluate, make_eval_venv, record_laps
from src.features import ACTION_SPACE, STATE_DIM
from src.model import build_policy
from src.ppo import PPOConfig, RolloutBuffer, ppo_update
from src.road import RoadEncoder
from src.rollout import ObsEncoder, RolloutCollector
from src.runlog import RunLog
from src.utils import STK, make_env
from src.vae.model import SmallVAE

ROOT = Path(__file__).absolute().parent
# training tracks, easy to hard, that pick the best checkpoint; held-out tracks are only reported
EVAL_TRAIN_TRACKS = ["lighthouse", "hacienda", "abyss", "black_forest", "snowtuxpeak", "zengarden"]


def _reverse(value: str):
    value = value.lower()
    if value not in ("true", "false", "random"):
        raise argparse.ArgumentTypeError("use true, false or random")
    return None if value == "random" else value == "true"


def parse_args(argv=None):
    defaults = PPOConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # environment
    p.add_argument("--track", type=str, nargs="+", choices=STK.TRAIN_TRACKS, default=STK.TRAIN_TRACKS,
                   help="tracks to train on (default: all but the held-out ones, which are refused)")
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
                   help="race each drawn track (and direction, with --reverse random) this many episodes "
                        "before drawing again; a new draw takes ~0.6 s")
    p.add_argument("--item_starts", type=float, default=0.0,
                   help="share of episodes that start just before an item box, with rivals around")
    p.add_argument("--num_steps", type=int, default=defaults.num_steps)
    p.add_argument("--total_steps", type=int, default=10_000_000, help="agent decisions, all envs")
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--ent_coef", type=float, default=defaults.ent_coef)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--minibatch_size", type=int, default=defaults.minibatch_size)
    # models and devices
    p.add_argument("--encoder_path", "--vae_path", dest="vae_path", type=Path, default=ROOT / "models" / "road.pth",
                   help="image encoder checkpoint: road encoder (train_road.py) or VAE (train_vae.py)")
    p.add_argument("--policy", choices=["gru", "mlp"], default="gru", help="gru has a short memory")
    p.add_argument("--num_frames", type=int, default=2, help="encoded frames the policy sees at once")
    p.add_argument("--chunk", type=int, default=16, help="gru: decisions per training sequence")
    p.add_argument("--vae_device", type=str, default="auto", help="locked by bench.py: mps on Apple")
    p.add_argument("--policy_device", type=str, default="cpu", help="locked by bench.py: tiny MLP")
    # bookkeeping
    p.add_argument("--run_name", type=str, default=None, help="folder under --runs_dir (default: date and time)")
    p.add_argument("--runs_dir", type=Path, default=ROOT / "runs")
    p.add_argument("--eval_every", type=int, default=500_000, help="decisions between evaluations; 0 turns them off")
    p.add_argument("--eval_laps", type=int, default=2, help="laps per eval env (held-out tracks get 2 envs each)")
    p.add_argument("--no_video", action="store_true", help="do not record held-out laps at each evaluation")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--init_from", type=Path, default=None,
                   help="start a new run from another run's policy weights (same encoder required)")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


def env_race_args(race_args: dict, env_id: int, pin_tracks: bool) -> dict:
    """Race args for one env. Pinned, env i always races tracks[i % n]: one track per env lets
    every reset be a ~3 ms restart instead of a ~600 ms rebuild, while the batch still mixes tracks."""
    if not pin_tracks:
        return race_args
    tracks = race_args["track"]
    return {**race_args, "track": [tracks[env_id % len(tracks)]]}


def eval_race_args(race_args: dict) -> dict:
    """Evaluation always races forward, so runs trained with reversed tracks stay comparable."""
    return {**race_args, "reverse": False}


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
    check_layout(ckpt)
    model.load_state_dict(ckpt["model"])


def load_encoder(path: Path, device):
    """Road encoder or VAE, whichever the checkpoint holds."""
    ckpt = load_checkpoint(path, device)
    if ckpt.get("kind") == "road":
        model = RoadEncoder(ckpt.get("inputs", 1))  # encoders from before depth read grey only
        model.load_state_dict(ckpt["model"])
        return model
    vae = SmallVAE(ckpt["zdim"])
    vae.load_state_dict(ckpt["model"])
    return vae


def load_policy(ckpt: dict, zdim: int):
    """Policy from a training checkpoint, on the cpu."""
    config = ckpt["config"]
    model = build_policy(config.get("policy", "mlp"), config["num_frames"] * zdim + STATE_DIM)
    model.load_state_dict(ckpt["model"])
    return model


def checkpoint_score(laps: list) -> float:
    """Finish rate + mean progress on the training tracks. Held-out laps must not pick the model."""
    train_laps = [lap for lap in laps if lap["split"] == "train"]
    return float(np.mean([lap["finished"] + lap["progress"] for lap in train_laps]))


def main(args):
    run_dir = args.runs_dir / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))
    latest_path, best_path = run_dir / "ppo-latest.pth", run_dir / "ppo-best.pth"
    if latest_path.exists() and not args.resume:
        raise FileExistsError(f"{latest_path} exists; pass --resume to continue it or another --run_name")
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
        epochs=args.epochs, minibatch_size=args.minibatch_size, chunk=args.chunk if args.policy == "gru" else 1,
    )

    encoder = ObsEncoder(load_encoder(args.vae_path, vae_device), vae_device)
    obs_dim = args.num_frames * encoder.zdim + STATE_DIM
    model = build_policy(args.policy, obs_dim).to(policy_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    vae_sha256 = vae_fingerprint(args.vae_path)
    update, global_step, best_score = 0, 0, -float("inf")
    if args.resume and latest_path.exists():
        ckpt = load_checkpoint(latest_path, policy_device)
        check_vae_match(ckpt, args.vae_path)
        check_layout(ckpt)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        update, global_step, best_score = ckpt["update"], ckpt["global_step"], ckpt["best_score"]
        print(f"resumed from update {update}, step {global_step}")
    elif args.init_from is not None:
        init_model_from(model, args.init_from, args.vae_path, policy_device)
        print(f"initialised policy from {args.init_from}")

    log = RunLog(run_dir, SummaryWriter(run_dir / "tb"))
    log.write_config(vars(args), ppo=cfg.to_dict(), vae_sha256=vae_sha256, eval_train_tracks=EVAL_TRAIN_TRACKS)

    def save(path: Path):
        config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": update,
                "global_step": global_step, "best_score": best_score,
                "config": {**config, "zdim": encoder.zdim, "vae_sha256": vae_sha256,
                           "state_dim": STATE_DIM, "action_space": list(ACTION_SPACE)},
            },
            path,
        )

    def run_eval() -> float:
        nonlocal eval_venv
        if eval_venv is None:
            eval_venv = make_eval_venv(list(STK.HELD_OUT) * 2 + EVAL_TRAIN_TRACKS, eval_race_args(race_args), args.quality, args.max_steps)
        laps = evaluate(eval_venv, encoder, model, args.num_frames, policy_device, args.eval_laps)
        log.evals(laps, global_step)
        if not args.no_video:
            record_laps(STK.HELD_OUT, eval_race_args(race_args), encoder, model, args.num_frames, policy_device,
                        run_dir / "videos", f"step{global_step:09d}", max_steps=args.max_steps)
        for split in ("held_out", "train"):
            rows = [lap for lap in laps if lap["split"] == split]
            print(f"eval {split:9s} finished {sum(r['finished'] for r in rows)}/{len(rows)}  "
                  f"progress {np.mean([r['progress'] for r in rows]):.2f}", flush=True)
        return checkpoint_score(laps)

    venv = SubprocVecEnv(
        [
            make_env(i, args.quality, env_race_args(race_args, i, args.pin_tracks), args.max_steps,
                     args.stick_episodes, args.item_starts)
            for i in range(args.num_envs)
        ],
        start_method="spawn",
    )
    eval_venv = None
    try:
        collector = RolloutCollector(venv, encoder, model, args.num_frames, policy_device)
        collector.reset()
        buffer = RolloutBuffer(cfg.num_steps, args.num_envs, obs_dim, state_size=model.state_size)
        while global_step < args.total_steps:
            start = time.perf_counter()
            episodes = collector.collect(buffer)
            collect_time = time.perf_counter() - start
            stats = ppo_update(model, optimizer, buffer, cfg, policy_device, np_rng)
            total_time = time.perf_counter() - start
            batch = cfg.num_steps * args.num_envs
            previous_step, global_step = global_step, global_step + batch
            update += 1
            log.episodes(episodes, global_step)
            log.update(stats, {"sps": batch / total_time, "collect_sps": batch / collect_time}, global_step)
            races = [e["return"] for e in episodes if e.get("start") != "item"]
            mean_return = np.mean(races) if races else float("nan")
            print(
                f"update {update:5d}  step {global_step:9d}  sps {batch / total_time:6.0f}  episodes {len(episodes):3d}  "
                f"return {mean_return:8.2f}  kl {stats['approx_kl']:.4f}  ev {stats['explained_variance']:.2f}",
                flush=True,
            )

            last = global_step >= args.total_steps
            if args.eval_every and (last or global_step // args.eval_every > previous_step // args.eval_every):
                score = run_eval()
                if score > best_score:
                    best_score = score
                    save(best_path)
            save(latest_path)
    finally:
        venv.close()
        if eval_venv is not None:
            eval_venv.close()
        log.close()


if __name__ == "__main__":
    main(parse_args())
