# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from motrix_env_core.renderer import RecordConfig, RenderConfig
from motrix_rl import runs
from motrix_rl.commands import play
from motrix_rl.config import PlayConfig


def _metadata_run(tmp_path: Path, env_name: str = "go2", sim: str | None = None, sim_device: str | None = None) -> Path:
    run_dir = tmp_path / "run"
    policy_path = run_dir / "checkpoints" / "best.pt"
    policy_path.parent.mkdir(parents=True)
    policy_path.write_text("checkpoint", encoding="utf-8")
    runs.write_metadata(
        run_dir,
        runs.make_metadata(env_name, "rslrl", "torch", "ppo", 1, "pt", sim=sim, sim_device=sim_device),
    )
    return policy_path


def test_policy_target_uses_metadata_when_optional_overrides_are_unset(tmp_path):
    policy_path = _metadata_run(tmp_path)

    target = play._policy_play_target(policy_path, None)

    assert target.run.metadata.env_name == "go2"
    assert target.run.metadata.sim is None


def test_policy_target_validates_explicit_env_and_overrides_sim(tmp_path):
    policy_path = _metadata_run(tmp_path, sim="motrixsim-warp", sim_device="cuda:1")

    with pytest.raises(ValueError, match="does not match policy metadata"):
        play._policy_play_target(policy_path, "cartpole")

    target = play._policy_play_target(policy_path, "go2", sim="motrixsim")
    assert target.run.metadata.sim == "motrixsim"
    assert target.run.metadata.sim_device is None


def test_default_play_target_uses_cartpole(monkeypatch, tmp_path):
    policy_path = _metadata_run(tmp_path, env_name="cartpole")
    expected = play._policy_play_target(policy_path, None)
    requested = []

    def latest_target(env_name: str, rllib: str | None = None):
        requested.append((env_name, rllib))
        return expected

    monkeypatch.setattr(play, "_latest_play_target", latest_target)

    assert play._resolve_play_target(PlayConfig()) == expected
    assert requested == [("cartpole", None)]


def test_play_recording_config_preserves_render_dimensions_and_duration(tmp_path):
    policy_path = _metadata_run(tmp_path)
    target = play._policy_play_target(policy_path, None)
    cfg = PlayConfig(record_video=True, record_seconds=2.5, record_width=640, record_height=480)

    render = play._play_render_config(target, cfg)

    assert isinstance(render, RenderConfig)
    assert render.headless
    recording = render.record
    assert isinstance(recording, RecordConfig)
    assert (recording.width, recording.height) == (640, 480)
    assert recording.path == target.run.run_dir / "play_video.mp4"
    assert recording.fps == play.PLAY_RECORDING_FPS
    assert recording.num_frames == round(cfg.record_seconds * recording.fps)


def test_play_without_recording_uses_interactive_render_config(tmp_path):
    policy_path = _metadata_run(tmp_path)
    target = play._policy_play_target(policy_path, None)

    render = play._play_render_config(target, PlayConfig())

    assert isinstance(render, RenderConfig)
    assert not render.headless


@pytest.mark.parametrize(
    ("sim", "sim_device", "expected_device"),
    [
        (None, None, "cuda:1"),
        ("motrixsim-warp", None, "cuda:1"),
        ("motrixsim-warp", "cuda:0", "cuda:0"),
        ("motrixsim", None, None),
        ("motrixsim", "cpu", "cpu"),
    ],
)
def test_play_device_follows_simulator_selection(monkeypatch, tmp_path, sim, sim_device, expected_device):
    policy = _metadata_run(tmp_path, sim="motrixsim-warp", sim_device="cuda:1")
    saved = play._policy_play_target(policy, None)
    monkeypatch.setattr(play, "_latest_play_target", lambda *_args, **_kwargs: saved)

    for policy_path in (str(policy), None):
        cfg = PlayConfig(env="go2", policy=policy_path, sim=sim, sim_device=sim_device)
        metadata = play._resolve_play_target(cfg).run.metadata
        assert metadata.sim == (sim or "motrixsim-warp")
        assert metadata.sim_device == expected_device


@pytest.mark.parametrize("saved_sim", ["motrixsim-warp", None])
def test_play_device_override_preserves_saved_simulator(monkeypatch, tmp_path, saved_sim):
    policy = _metadata_run(tmp_path, sim=saved_sim, sim_device="cuda:1")
    saved = play._policy_play_target(policy, None)
    monkeypatch.setattr(play, "_latest_play_target", lambda *_args, **_kwargs: saved)

    for cfg in (PlayConfig(policy=str(policy), sim_device="cpu"), PlayConfig(env="go2", sim_device="cpu")):
        target = play._resolve_play_target(cfg)
        assert target.run.metadata.sim == saved_sim
        assert target.run.metadata.sim_device == "cpu"

    explicit = play._resolve_play_target(PlayConfig(policy=str(policy), sim="motrixsim-warp", sim_device="cpu"))
    assert explicit.run.metadata.sim == "motrixsim-warp"
    assert explicit.run.metadata.sim_device == "cpu"
