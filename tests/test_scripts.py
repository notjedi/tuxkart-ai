import numpy as np
import pytest
import torch
from PIL import Image

from src.model import ActorCritic
from src.vae.model import SmallVAE


def _save_vae(path):
    torch.save({"model": SmallVAE(64).state_dict(), "zdim": 64, "epoch": 0, "val_loss": 0.0}, path)


def test_inspect_vae_writes_two_row_png(tmp_path):
    import inspect_vae

    np.save(tmp_path / "frames.npy", np.random.default_rng(0).integers(0, 256, (20, 96, 144), dtype=np.uint8))
    _save_vae(tmp_path / "vae.pth")
    out = tmp_path / "recon.png"
    inspect_vae.main(inspect_vae.parse_args(
        ["--vae_path", str(tmp_path / "vae.pth"), "--data", str(tmp_path / "frames.npy"),
         "--n", "4", "--out", str(out), "--device", "cpu"]
    ))
    width, height = Image.open(out).size
    assert height > 2 * 96 and width > 4 * 144


@pytest.mark.slow
def test_eval_runs_an_episode(tmp_path, capsys):
    import eval as eval_script

    _save_vae(tmp_path / "vae.pth")
    torch.save({"model": ActorCritic(5 * 64 + 31).state_dict(), "config": {"zdim": 64, "num_frames": 5}},
               tmp_path / "ppo.pth")
    eval_script.main(eval_script.parse_args(
        ["--model_path", str(tmp_path / "ppo.pth"), "--vae_path", str(tmp_path / "vae.pth"),
         "--quality", "ld", "--max_steps", "40", "--device", "cpu"]
    ))
    assert "return" in capsys.readouterr().out
