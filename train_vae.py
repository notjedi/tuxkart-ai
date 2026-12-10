"""Train the V1 SmallVAE on grayscale 96x144 frames from random tracks.

Collects `data_dir/frames.npy` first when it is missing, then trains with a linear
beta warm-up and saves the best checkpoint by validation loss.

Usage: .venv/bin/python train_vae.py [--frames 100000] [--epochs 30] [--device auto]
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid

from src.device import resolve_device
from src.utils import STK
from src.vae.data import FrameDataset, collect_dataset, evaluate, train_epoch
from src.vae.model import SmallVAE, preprocess

ROOT = Path(__file__).absolute().parent


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data_dir", type=Path, default=ROOT / "data" / "vae")
    p.add_argument("--frames", type=int, default=100_000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--quality", type=str, choices=list(STK.GRAPHICS), default=STK.DEFAULT_QUALITY)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--zdim", type=int, default=64)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--beta_warmup_epochs", type=int, default=5)
    p.add_argument("--loss", type=str, choices=["bce", "mse"], default="bce")
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--save_dir", type=Path, default=ROOT / "models")
    p.add_argument("--log_dir", type=Path, default=ROOT / "tensorboard")
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args(argv)


def recon_grid(model, frames: torch.Tensor, device) -> torch.Tensor:
    """Top row: originals; bottom row: reconstructions."""
    model.eval()
    with torch.no_grad():
        x = preprocess(frames.to(device))
        recon = model.reconstruct(x)
    return make_grid(torch.cat([x, recon]).cpu(), nrow=len(frames))


def main(args):
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    data_path = args.data_dir / "frames.npy"
    if not data_path.exists():
        print(f"collecting {args.frames} frames with {args.workers} workers into {data_path}")
        collect_dataset(args.data_dir, args.frames, args.workers, args.quality)

    n = len(np.load(data_path, mmap_mode="r"))
    order = np.random.default_rng(args.seed).permutation(n)
    n_val = max(1, int(n * args.val_frac))
    train_ds = FrameDataset(data_path, order[n_val:])
    val_ds = FrameDataset(data_path, order[:n_val])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    grid_frames = torch.stack([val_ds[i] for i in range(min(8, len(val_ds)))])
    print(f"device {device}; {len(train_ds)} train / {len(val_ds)} val frames")

    model = SmallVAE(args.zdim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    writer = SummaryWriter(args.log_dir / "vae")
    args.save_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(args.epochs):
        beta = args.beta * min(1.0, epoch / max(args.beta_warmup_epochs, 1))
        train_stats, val_stats = {}, {}
        train_epoch(model, train_loader, optimizer, beta, device, args.loss, train_stats)
        val_loss = evaluate(model, val_loader, args.beta, device, args.loss, val_stats)

        for name, stats in (("train", train_stats), ("val", val_stats)):
            for key, value in stats.items():
                writer.add_scalar(f"vae_{name}/{key}", value, epoch)
        writer.add_scalar("vae_train/beta", beta, epoch)
        writer.add_image("vae_val/original_vs_recon", recon_grid(model, grid_frames, device), epoch)

        ckpt = {"model": model.state_dict(), "zdim": args.zdim, "epoch": epoch, "val_loss": val_loss}
        torch.save(ckpt, args.save_dir / "vae-latest.pth")
        if val_loss < best:
            best = val_loss
            torch.save(ckpt, args.save_dir / "vae-best.pth")
        print(
            f"epoch {epoch:3d}  beta {beta:.2f}  train {train_stats['loss']:.1f}  "
            f"val {val_loss:.1f} (recon {val_stats['recon']:.1f}, kl {val_stats['kl']:.1f})"
            f"{'  *best' if val_loss == best else ''}",
            flush=True,
        )
    writer.close()


if __name__ == "__main__":
    main(parse_args())
