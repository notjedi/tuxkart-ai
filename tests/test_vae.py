import math

import pytest
import torch

from src.vae.model import SmallVAE, preprocess, vae_loss


def test_shapes(device):
    vae = SmallVAE(64).to(device)
    x = torch.rand(4, 1, 96, 144, device=device)
    recon, mu, logvar = vae(x)
    assert recon.shape == x.shape and mu.shape == (4, 64) and logvar.shape == (4, 64)


def test_preprocess_is_the_only_scaling():  # bug 3
    u8 = torch.randint(0, 256, (3, 96, 144), dtype=torch.uint8)
    x = preprocess(u8)
    assert x.shape == (3, 1, 96, 144) and x.dtype == torch.float32 and x.max() <= 1.0
    assert preprocess(u8.unsqueeze(1)).shape == (3, 1, 96, 144)
    vae = SmallVAE(64).eval()
    torch.testing.assert_close(vae.encode(preprocess(u8))[0], vae.encode(u8.float().unsqueeze(1) / 255)[0])


def test_reparameterize_uses_std():  # bug 7
    torch.manual_seed(0)
    mu, logvar = torch.zeros(20000, 1), torch.full((20000, 1), math.log(4.0))
    z = SmallVAE(64).reparameterize(mu, logvar)
    assert z.std().item() == pytest.approx(2.0, rel=0.05)


def test_loss_drops_on_fixed_batch():
    torch.manual_seed(0)
    vae = SmallVAE(64)
    opt = torch.optim.Adam(vae.parameters(), 1e-3)
    x = torch.zeros(8, 1, 96, 144)  # learnable structure: one white box per frame
    for i in range(8):
        x[i, :, 8 * i : 8 * i + 24, 20 + 10 * i : 60 + 10 * i] = 1.0
    first = None
    for _ in range(30):
        recon, mu, logvar = vae(x)
        loss, *_ = vae_loss(recon, x, mu, logvar, beta=1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < 0.8 * first
