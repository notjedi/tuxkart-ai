"""Save a PNG of VAE reconstructions: top row originals, bottom row reconstructions.

Usage: .venv/bin/python inspect_vae.py [--vae_path models/vae-best.pth] [--out recon.png]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import make_grid, save_image

from src.device import load_checkpoint, resolve_device
from src.vae.model import SmallVAE, preprocess

ROOT = Path(__file__).absolute().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--vae_path", type=Path, default=ROOT / "models" / "vae-best.pth")
    p.add_argument("--data", type=Path, default=ROOT / "data" / "vae" / "frames.npy")
    p.add_argument("--n", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("recon.png"))
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(args):
    device = resolve_device(args.device)
    ckpt = load_checkpoint(args.vae_path, device)
    vae = SmallVAE(ckpt["zdim"])
    vae.load_state_dict(ckpt["model"])
    vae.to(device).eval()

    frames = np.load(args.data, mmap_mode="r")
    idx = np.sort(np.random.default_rng(args.seed).choice(len(frames), args.n, replace=False))
    x = preprocess(torch.from_numpy(np.array(frames[idx])).to(device))
    with torch.no_grad():
        recon = vae.reconstruct(x)
    save_image(make_grid(torch.cat([x, recon]).cpu(), nrow=args.n), args.out)
    print(f"saved {args.out} (epoch {ckpt.get('epoch')}, val loss {ckpt.get('val_loss')})")


if __name__ == "__main__":
    main(parse_args())
