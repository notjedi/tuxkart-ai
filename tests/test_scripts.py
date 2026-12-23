import pytest
import torch
from conftest import save_encoder

from src.features import ACTION_SPACE, STATE_DIM
from src.model import ActorCritic
from src.runlog import read_rows


@pytest.mark.slow
def test_eval_runs_an_episode(tmp_path, capsys):
    import eval as eval_script

    zdim = save_encoder(tmp_path / "road.pth").zdim
    torch.save({"model": ActorCritic(2 * zdim + STATE_DIM).state_dict(), "global_step": 7,
                "config": {"num_frames": 2, "state_dim": STATE_DIM, "action_space": list(ACTION_SPACE)}},
               tmp_path / "ppo.pth")
    eval_script.main(eval_script.parse_args(
        ["--model_path", str(tmp_path / "ppo.pth"), "--encoder_path", str(tmp_path / "road.pth"),
         "--quality", "ld", "--max_steps", "40", "--device", "cpu", "--track", "xr591", "lighthouse",
         "--laps", "2", "--envs", "2", "--video", "--out_dir", str(tmp_path / "out")]
    ))
    assert "xr591" in capsys.readouterr().out
    laps = read_rows(tmp_path / "out" / "final.jsonl")
    assert sorted((r["track"], r["split"]) for r in laps) == [("lighthouse", "train")] * 2 + [("xr591", "held_out")] * 2
    assert laps[0]["step"] == 7 and (tmp_path / "out" / "videos" / "final_xr591.mp4").stat().st_size > 1000


def test_the_best_model_is_picked_by_places_once_all_laps_are_finished():
    from train import checkpoint_score

    lap = lambda place, finished=True, split="train": dict(split=split, finished=finished, progress=1.0 if finished else 0.5, place=place)
    assert checkpoint_score([lap(1)]) > checkpoint_score([lap(3)]) > checkpoint_score([lap(5)]) > checkpoint_score([lap(1, False)])
    assert checkpoint_score([lap(3), lap(1, split="held_out")]) == checkpoint_score([lap(3)])
