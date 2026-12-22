"""Evaluate a trained agent: several laps on each track, saved so runs can be compared.

Usage: .venv/bin/python eval.py --model_path runs/<run>/ppo-best.pth [--track xr591] [--laps 10] [--video]
Writes final.jsonl (and videos/) next to the model. To watch it live, use demo.py.
"""
import argparse
from pathlib import Path

import torch

from compare import table
from src.device import load_checkpoint, resolve_device
from src.evaluate import check_layout, evaluate, make_eval_venv, record_laps
from src.rollout import ObsEncoder
from src.runlog import append_rows
from src.utils import STK
from train import _reverse, check_vae_match, load_encoder, load_policy

ROOT = Path(__file__).absolute().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model_path", type=Path, required=True)
    p.add_argument("--encoder_path", "--vae_path", dest="vae_path", type=Path, default=None,
                   help="default: the encoder the policy was trained with")
    p.add_argument("--track", type=str, nargs="+", choices=STK.TRACKS, default=STK.TRACKS)
    p.add_argument("--kart", type=str, choices=STK.KARTS, default="tux")
    p.add_argument("--reverse", type=_reverse, default=False, help="true, false or random")
    p.add_argument("--num_karts", type=int, default=5)
    p.add_argument("--quality", type=str, choices=list(STK.GRAPHICS), default=STK.DEFAULT_QUALITY)
    p.add_argument("--max_steps", type=int, default=4000, help="sim steps per lap (2 per decision)")
    p.add_argument("--laps", type=int, default=5, help="laps per training track")
    p.add_argument("--held_out_laps", type=int, default=None, help="laps per held-out track (default: --laps)")
    p.add_argument("--envs", type=int, default=10, help="tracks raced at the same time")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of the mode")
    p.add_argument("--video", action="store_true", help="also record one lap of each held-out track asked for")
    p.add_argument("--out_dir", type=Path, default=None, help="default: the model's folder")
    p.add_argument("--device", type=str, default="auto", help="VAE device; the policy runs on cpu")
    return p.parse_args(argv)


def main(args):
    vae_device, cpu = resolve_device(args.device), torch.device("cpu")
    ckpt = load_checkpoint(args.model_path, cpu)
    encoder_path = args.vae_path or Path(ckpt["config"]["vae_path"])
    check_vae_match(ckpt, encoder_path)
    encoder = ObsEncoder(load_encoder(encoder_path, vae_device), vae_device)
    check_layout(ckpt)
    num_frames = ckpt["config"]["num_frames"]
    model = load_policy(ckpt, encoder.zdim)
    out_dir = args.out_dir or args.model_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "final.jsonl"
    out_path.unlink(missing_ok=True)  # one final evaluation per folder

    race_args = {"kart": args.kart, "reverse": args.reverse, "num_karts": args.num_karts}
    groups = [
        ([t for t in args.track if t in STK.HELD_OUT], args.held_out_laps or args.laps),
        ([t for t in args.track if t not in STK.HELD_OUT], args.laps),
    ]
    for tracks, laps in groups:
        for start in range(0, len(tracks), args.envs):
            venv = make_eval_venv(tracks[start : start + args.envs], race_args, args.quality, args.max_steps)
            try:
                rows = evaluate(venv, encoder, model, num_frames, cpu, laps, not args.stochastic)
            finally:
                venv.close()
            append_rows(out_path, [{"step": ckpt["global_step"], **r} for r in rows])
    if args.video:
        record_laps(groups[0][0], race_args, encoder, model, num_frames, cpu, out_dir / "videos", "final",
                    max_steps=args.max_steps)
    print(table([out_dir]))


if __name__ == "__main__":
    main(parse_args())
