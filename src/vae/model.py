"""Small convolutional VAE for 96x144 grayscale SuperTuxKart frames.

The encoder's `mu` is the frozen image representation fed to the PPO policy.
"""
from typing import Tuple

import torch
import torch.nn.functional as F
from torch import nn

FRAME_HEIGHT, FRAME_WIDTH = 96, 144
_CHANNELS = (32, 64, 128, 256)
_LATENT_GRID = (_CHANNELS[-1], FRAME_HEIGHT // 16, FRAME_WIDTH // 16)  # 256 x 6 x 9


def preprocess(frames: torch.Tensor) -> torch.Tensor:
    """uint8 (B, H, W) or (B, 1, H, W) frames -> float32 (B, 1, H, W) in [0, 1].

    The only pixel-scaling path: the VAE trainer and the RL code both call this.
    """
    if frames.dim() == 3:
        frames = frames.unsqueeze(1)
    return frames.to(torch.float32) / 255.0


class SmallVAE(nn.Module):
    """https://worldmodels.github.io style VAE: 4 stride-2 convs down, 4 transposed convs up."""

    def __init__(self, zdim: int = 64):
        super().__init__()
        self.zdim = zdim
        layers, in_ch = [], 1
        for out_ch in _CHANNELS:
            layers += [nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1), nn.ReLU()]
            in_ch = out_ch
        self.encoder = nn.Sequential(*layers, nn.Flatten())
        flat = _LATENT_GRID[0] * _LATENT_GRID[1] * _LATENT_GRID[2]
        self.fc_mu = nn.Linear(flat, zdim)
        self.fc_logvar = nn.Linear(flat, zdim)

        self.fc_dec = nn.Linear(zdim, flat)
        layers, in_ch = [], _CHANNELS[-1]
        for out_ch in reversed(_CHANNELS[:-1]):
            layers += [nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1), nn.ReLU()]
            in_ch = out_ch
        layers += [nn.ConvTranspose2d(in_ch, 1, 4, stride=2, padding=1)]
        self.decoder = nn.Sequential(*layers)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, *_LATENT_GRID)
        return torch.sigmoid(self.decoder(h))

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        return self.decode(self.reparameterize(mu, logvar)), mu, logvar

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x)[0])


def vae_loss(recon, x, mu, logvar, beta: float, kind: str = "bce"):
    """Return (total, recon_loss, kl); each summed per image, averaged over the batch."""
    batch = x.shape[0]
    if kind == "bce":
        recon_loss = F.binary_cross_entropy(recon, x, reduction="sum") / batch
    elif kind == "mse":
        recon_loss = F.mse_loss(recon, x, reduction="sum") / batch
    else:
        raise ValueError(f"unknown loss kind {kind!r}")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch
    return recon_loss + beta * kl, recon_loss, kl
