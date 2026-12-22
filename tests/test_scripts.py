import numpy as np
import pytest
import torch
from PIL import Image

from src.features import ACTION_SPACE, STATE_DIM
from src.model import build_policy
from src.road import RoadEncoder
from src.runlog import read_rows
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
@pytest.mark.parametrize("policy", ["mlp", "gru"])
def test_eval_runs_an_episode(tmp_path, capsys, policy):
    import eval as eval_script

    if policy == "mlp":
        _save_vae(tmp_path / "vae.pth")
        zdim = 64
    else:
        torch.save({"kind": "road", "model": RoadEncoder().state_dict()}, tmp_path / "vae.pth")
        zdim = RoadEncoder().zdim
    torch.save({"model": build_policy(policy, 2 * zdim + STATE_DIM).state_dict(), "global_step": 7,
                "config": {"policy": policy, "num_frames": 2, "state_dim": STATE_DIM, "action_space": list(ACTION_SPACE)}},
               tmp_path / "ppo.pth")
    eval_script.main(eval_script.parse_args(
        ["--model_path", str(tmp_path / "ppo.pth"), "--vae_path", str(tmp_path / "vae.pth"),
         "--quality", "ld", "--max_steps", "40", "--device", "cpu", "--track", "xr591", "lighthouse",
         "--laps", "2", "--envs", "2", "--video", "--out_dir", str(tmp_path / "out")]
    ))
    assert "xr591" in capsys.readouterr().out
    laps = read_rows(tmp_path / "out" / "final.jsonl")
    assert sorted((r["track"], r["split"]) for r in laps) == [("lighthouse", "train")] * 2 + [("xr591", "held_out")] * 2
    assert laps[0]["step"] == 7 and (tmp_path / "out" / "videos" / "final_xr591.mp4").stat().st_size > 1000


def test_v1_checkpoints_are_refused_with_a_clear_message():
    from src.evaluate import check_layout

    with pytest.raises(ValueError, match="8f4fb5f"):
        check_layout({"config": {"zdim": 64, "num_frames": 5}})
