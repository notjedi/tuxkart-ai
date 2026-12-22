"""Loading encoders and policies, and refusing the wrong ones."""
import pytest
import torch
from conftest import save_encoder

from src.checkpoint import check_encoder_match, check_layout, fingerprint, load_agent, load_checkpoint, load_encoder
from src.features import ACTION_SPACE, STATE_DIM
from src.model import ActorCritic

CPU = torch.device("cpu")


def test_load_checkpoint_maps_to_device(tmp_path):
    torch.save({"w": torch.ones(2), "step": 3}, tmp_path / "c.pth")
    ckpt = load_checkpoint(tmp_path / "c.pth", CPU)
    assert ckpt["w"].device.type == "cpu" and ckpt["step"] == 3


@pytest.mark.parametrize("prefix", ["vae", "encoder"])  # V1.2 and V1.3 saved the encoder as "vae"
def test_load_agent_finds_the_encoder_it_was_trained_with(tmp_path, prefix):
    encoder = save_encoder(tmp_path / "road.pth", inputs=1)
    config = {"num_frames": 2, "state_dim": STATE_DIM, "action_space": list(ACTION_SPACE),
              f"{prefix}_path": str(tmp_path / "road.pth"), f"{prefix}_sha256": fingerprint(tmp_path / "road.pth")}
    torch.save({"model": ActorCritic(2 * encoder.zdim + STATE_DIM).state_dict(), "config": config}, tmp_path / "ppo.pth")
    _, loaded, policy = load_agent(tmp_path / "ppo.pth", None, CPU)
    assert loaded.inputs == 1 and not policy.training
    save_encoder(tmp_path / "other.pth", inputs=1)
    with pytest.raises(ValueError, match="different encoder"):
        load_agent(tmp_path / "ppo.pth", tmp_path / "other.pth", CPU)


def test_a_policy_is_tied_to_its_encoder(tmp_path):
    save_encoder(tmp_path / "a.pth"), save_encoder(tmp_path / "b.pth")
    ckpt = {"config": {"encoder_sha256": fingerprint(tmp_path / "a.pth")}}
    check_encoder_match(ckpt, tmp_path / "a.pth")
    with pytest.raises(ValueError, match="different encoder"):
        check_encoder_match(ckpt, tmp_path / "b.pth")


def test_encoders_from_before_depth_read_grey_only(tmp_path):
    encoder = save_encoder(tmp_path / "new.pth", inputs=1)
    road_only = {k: v for k, v in encoder.state_dict().items() if not k.startswith("items.")}
    torch.save({"kind": "road", "model": road_only}, tmp_path / "old.pth")
    old = load_encoder(tmp_path / "old.pth", CPU)
    assert old.inputs == 1 and old.items is None and old.zdim == encoder.zdim - 12


def test_old_versions_are_refused_with_the_tag_to_use(tmp_path):
    with pytest.raises(ValueError, match="each version is a tag"):
        check_layout({"config": {"zdim": 64, "num_frames": 5}})
    torch.save({"model": {}, "zdim": 64}, tmp_path / "vae.pth")
    with pytest.raises(ValueError, match="v1.1.0"):
        load_encoder(tmp_path / "vae.pth", CPU)
