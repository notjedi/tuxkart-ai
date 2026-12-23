"""Train the PPO agent on SuperTuxKart with a frozen road encoder.

Usage: .venv/bin/python train.py --run_name my-run --pin_tracks --num_envs 18 [--total_steps 8000000] [--resume]
Everything the run produces goes in runs/<run_name>/ (see src/runlog.py).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.vec_env import SubprocVecEnv
from torch.utils.tensorboard import SummaryWriter

from src.checkpoint import check_encoder_match, check_layout, fingerprint, load_checkpoint, load_encoder
from src.device import resolve_device
from src.evaluate import evaluate, make_eval_venv, record_laps
from src.features import ACTION_SPACE, STATE_DIM
from src.model import ActorCritic
from src.ppo import PPOConfig, RolloutBuffer, ppo_update
from src.rollout import ObsEncoder, RolloutCollector
from src.runlog import RunLog
from src.starts import STARTS, difficulty_shares
from src.utils import STK, make_env, parse_reverse

ROOT = Path(__file__).absolute().parent
# training tracks, easy to hard, that pick the best checkpoint; held-out tracks are only reported
EVAL_TRAIN_TRACKS = ["lighthouse", "hacienda", "abyss", "black_forest", "snowtuxpeak", "zengarden"]


def parse_args(argv=None):
    defaults = PPOConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # environment
    p.add_argument("--track", type=str, nargs="+", choices=STK.TRAIN_TRACKS, default=STK.TRAIN_TRACKS,
                   help="tracks to train on (default: all but the held-out ones, which are refused)")
    p.add_argument("--kart", type=str, choices=STK.KARTS + ["random"], default="tux")
    p.add_argument("--reverse", type=parse_reverse, default=False, help="true, false or random")
    p.add_argument("--num_karts", type=int, default=5)
    p.add_argument("--difficulty", choices=["ramp", "0", "1", "2"], default="ramp",
                   help="ramp: harder races as the training goes on, in the shares of src/starts.py")
    p.add_argument("--quality", type=str, choices=list(STK.GRAPHICS), default=STK.DEFAULT_QUALITY)
    p.add_argument("--max_steps", type=int, default=4000, help="sim steps per episode (2 per decision)")
    # rollout / PPO
    p.add_argument("--num_envs", type=int, default=8)
    p.add_argument("--games_at_once", type=int, default=None,
                   help="how many envs step at the same time (default: all); a bit more than the CPU has threads")
    p.add_argument("--pin_tracks", action="store_true",
                   help="give env i the track list[i %% n] for good, so resets are fast restarts")
    p.add_argument("--stick_episodes", type=int, default=1,
                   help="race each drawn track (and direction, with --reverse random) this many episodes "
                        "before drawing again; a new draw takes ~0.6 s")
    p.add_argument("--starts", choices=["mix", "grid"], default="mix",
                   help="mix: short practice drives and full races in the shares of src/starts.py; grid: only races")
    p.add_argument("--num_steps", type=int, default=defaults.num_steps)
    p.add_argument("--total_steps", type=int, default=10_000_000, help="agent decisions, all envs")
    p.add_argument("--lr", type=float, default=defaults.lr)
    p.add_argument("--ent_coef", type=float, default=defaults.ent_coef)
    p.add_argument("--gamma", type=float, default=defaults.gamma)
    p.add_argument("--epochs", type=int, default=defaults.epochs)
    p.add_argument("--minibatch_size", type=int, default=defaults.minibatch_size)
    # models and devices
    p.add_argument("--encoder_path", type=Path, default=ROOT / "models" / "road-items.pth",
                   help="road encoder from train_road.py")
    p.add_argument("--num_frames", type=int, default=2, help="encoded frames the policy sees at once")
    p.add_argument("--chunk", type=int, default=16, help="decisions per training sequence")
    p.add_argument("--encoder_device", type=str, default="auto", help="locked by bench.py: mps on Apple")
    p.add_argument("--update_threads", type=int, default=None,
                   help="CPU threads for the learning step, when the games stand still (default: as torch likes)")
    p.add_argument("--policy_device", type=str, default="cpu", help="locked by bench.py: tiny network")
    # bookkeeping
    p.add_argument("--run_name", type=str, default=None, help="folder under --runs_dir (default: date and time)")
    p.add_argument("--runs_dir", type=Path, default=ROOT / "runs")
    p.add_argument("--eval_every", type=int, default=500_000, help="decisions between evaluations; 0 turns them off")
    p.add_argument("--eval_laps", type=int, default=2, help="laps per eval env (held-out tracks get 2 envs each)")
    p.add_argument("--save_minutes", type=float, default=5.0,
                   help="minutes between saves of ppo-latest.pth; evaluations and the end of the run always save")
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


def init_model_from(model, ckpt_path: Path, encoder_path: Path, device):
    """Copy policy weights from another run's checkpoint (curriculum warm start)."""
    ckpt = load_checkpoint(ckpt_path, device)
    check_encoder_match(ckpt, encoder_path)
    check_layout(ckpt)
    model.load_state_dict(ckpt["model"])


def checkpoint_score(laps: list) -> float:
    """Finish rate + mean progress + half a point for winning, on the training tracks. Places keep the score
    from topping out once every lap is finished. Held-out laps must not pick the model."""
    train_laps = [lap for lap in laps if lap["split"] == "train"]
    return float(np.mean([lap["finished"] * (1 + 0.125 * (5 - lap["place"])) + lap["progress"] for lap in train_laps]))


def main(args):
    run_dir = args.runs_dir / (args.run_name or time.strftime("%Y%m%d-%H%M%S"))
    latest_path, best_path = run_dir / "ppo-latest.pth", run_dir / "ppo-best.pth"
    if latest_path.exists() and not args.resume:
        raise FileExistsError(f"{latest_path} exists; pass --resume to continue it or another --run_name")
    torch.manual_seed(args.seed)
    np_rng = np.random.default_rng(args.seed)
    encoder_device = resolve_device(args.encoder_device)
    policy_device = resolve_device(args.policy_device)
    race_args = {
        "track": args.track,
        "kart": None if args.kart == "random" else args.kart,
        "reverse": args.reverse,
        "num_karts": args.num_karts,
        "difficulty": 1 if args.difficulty == "ramp" else int(args.difficulty),
    }
    cfg = PPOConfig(
        num_steps=args.num_steps, lr=args.lr, ent_coef=args.ent_coef, gamma=args.gamma,
        epochs=args.epochs, minibatch_size=args.minibatch_size, chunk=args.chunk,
    )

    encoder = ObsEncoder(load_encoder(args.encoder_path, encoder_device), encoder_device)
    obs_dim = args.num_frames * encoder.zdim + STATE_DIM
    model = ActorCritic(obs_dim).to(policy_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=cfg.adam_eps)

    encoder_sha256 = fingerprint(args.encoder_path)
    update, global_step, best_score = 0, 0, -float("inf")
    if args.resume and latest_path.exists():
        ckpt = load_checkpoint(latest_path, policy_device)
        check_encoder_match(ckpt, args.encoder_path)
        check_layout(ckpt)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        update, global_step, best_score = ckpt["update"], ckpt["global_step"], ckpt["best_score"]
        print(f"resumed from update {update}, step {global_step}")
    elif args.init_from is not None:
        init_model_from(model, args.init_from, args.encoder_path, policy_device)
        print(f"initialised policy from {args.init_from}")

    log = RunLog(run_dir, SummaryWriter(run_dir / "tb"))
    log.write_config(vars(args), ppo=cfg.to_dict(), encoder_sha256=encoder_sha256, eval_train_tracks=EVAL_TRAIN_TRACKS)

    def save(path: Path):
        config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
        torch.save(
            {
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "update": update,
                "global_step": global_step, "best_score": best_score,
                "config": {**config, "zdim": encoder.zdim, "encoder_sha256": encoder_sha256,
                           "state_dim": STATE_DIM, "action_space": list(ACTION_SPACE)},
            },
            path.with_suffix(".tmp"),
        )
        path.with_suffix(".tmp").replace(path)  # a crash while saving must not cost the last good file

    def run_eval() -> float:
        nonlocal eval_venv
        if eval_venv is None:
            levels = (1, 2) if args.difficulty == "ramp" else (race_args["difficulty"],)
            tracks = list(STK.HELD_OUT) * (2 // len(levels)) + EVAL_TRAIN_TRACKS
            eval_venv = make_eval_venv([(t, d) for d in levels for t in tracks], eval_race_args(race_args), args.quality,
                                       args.max_steps, encoder.detail)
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
                     args.stick_episodes, STARTS if args.starts == "mix" else None, encoder.detail)
            for i in range(args.num_envs)
        ],
        start_method="spawn",
    )
    eval_venv = None
    try:
        collector = RolloutCollector(venv, encoder, model, args.num_frames, policy_device, args.games_at_once)
        shares = None
        buffer = RolloutBuffer(cfg.num_steps, args.num_envs, obs_dim, state_size=model.state_size)
        saved_at = time.monotonic()
        while global_step < args.total_steps:
            if args.difficulty == "ramp" and difficulty_shares(global_step / args.total_steps) != shares:
                shares = difficulty_shares(global_step / args.total_steps)
                venv.env_method("set_difficulties", shares)
                print(f"step {global_step}: share of races on difficulty 0, 1, 2: {shares}", flush=True)
            if collector.state is None:
                collector.reset()
            start = time.perf_counter()
            episodes = collector.collect(buffer)
            collect_time = time.perf_counter() - start
            driving_threads = torch.get_num_threads()
            torch.set_num_threads(args.update_threads or driving_threads)
            stats = ppo_update(model, optimizer, buffer, cfg, policy_device, np_rng)
            torch.set_num_threads(driving_threads)
            total_time = time.perf_counter() - start
            batch = cfg.num_steps * args.num_envs
            previous_step, global_step = global_step, global_step + batch
            update += 1
            log.episodes(episodes, global_step)
            log.update(stats, {"sps": batch / total_time, "collect_sps": batch / collect_time}, global_step)
            races = [e["return"] for e in episodes if e.get("start") in (None, "grid")]
            mean_return = np.mean(races) if races else float("nan")
            print(
                f"update {update:5d}  step {global_step:9d}  sps {batch / total_time:6.0f}  episodes {len(episodes):3d}  "
                f"return {mean_return:8.2f}  kl {stats['approx_kl']:.4f}  ev {stats['explained_variance']:.2f}",
                flush=True,
            )

            last = global_step >= args.total_steps
            evaluated = args.eval_every and (last or global_step // args.eval_every > previous_step // args.eval_every)
            if evaluated:
                score = run_eval()
                if score >= best_score:  # of equals, the one that trained longer
                    best_score = score
                    save(best_path)
                save(run_dir / f"ppo-step{global_step:09d}.pth")
            if last or evaluated or time.monotonic() - saved_at >= 60 * args.save_minutes:
                save(latest_path)
                saved_at = time.monotonic()
    finally:
        venv.close()
        if eval_venv is not None:
            eval_venv.close()
        log.close()


if __name__ == "__main__":
    main(parse_args())
