import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from mario_rl.env import MarioEnv
from mario_rl.evaluate import summarize_jev_logs


def run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "mario_rl.evaluate", *args], capture_output=True, text=True
    )


def test_bad_model(tmp_path):
    not_zip = tmp_path / "bad.zip"
    not_zip.write_text("nope")
    for path in (tmp_path / "missing.zip", not_zip):
        result = run_cli("--model", str(path))
        assert result.returncode == 1
        lines = result.stderr.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith("error:")


def test_jev_logs(tmp_path):
    ends = [
        {"cleared": True, "died": False, "x": 3000, "frames": 1000, "steps": 250, "tokens": 10,
         "frames_to_next_stage": 1600},
        {"cleared": True, "died": False, "x": 3000, "frames": 1200, "steps": 300, "tokens": 20,
         "frames_to_next_stage": 1800},
        {"cleared": False, "died": True, "x": 500, "frames": 300, "steps": 75, "tokens": 5,
         "frames_to_next_stage": None},
        {"cleared": False, "died": False, "x": 100, "frames": 900, "steps": 225, "tokens": 5,
         "frames_to_next_stage": None},
    ]  # fmt: skip
    lines = [{"seed": 0, "frame": 0, "vector": [0.0], "action": 1}]
    lines += [{"end": e} for e in ends]
    (tmp_path / "jev-1.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    out = summarize_jev_logs(tmp_path)
    assert out["clear_rate"] == 0.5
    assert out["death_rate"] == 0.25
    assert out["stall_rate"] == 0.25
    assert out["median_frames_to_flag"] == 1100
    assert out["median_frames_to_next_stage"] == 1700
    assert out["total_tokens"] == 40


def test_next_stage_none_when_stage_never_changes():
    env = MarioEnv()
    env.reset(options={"noop": 0})
    assert env.frames_to_next_stage(cap=5) is None


def test_wrong_shape_model(tmp_path):
    import gymnasium
    import pytest
    from stable_baselines3 import PPO

    from mario_rl.env import MarioEnv
    from mario_rl.evaluate import load_model
    from mario_rl.train import build_model, load_actor

    other = tmp_path / "cartpole.zip"
    PPO("MlpPolicy", gymnasium.make("CartPole-v1"), device="cpu").save(other)
    with pytest.raises(ValueError, match="observation shape"):
        load_model(other)  # eval and play load through this
    with pytest.raises(ValueError, match="does not fit"):
        load_actor(build_model(MarioEnv()), other)


@pytest.mark.parametrize("stage", ["9-1", "abc"])
@pytest.mark.parametrize(
    ("module", "args"),
    [
        ("mario_rl.train", ["--steps", "1"]),
        ("mario_rl.evaluate", ["--model", "checkpoints/best.zip"]),
        ("mario_rl.play", []),
        ("mario_rl.collect", []),
    ],
)
def test_bad_stage(module, args, stage):
    env = os.environ | {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    result = subprocess.run(
        [sys.executable, "-m", module, "--stage", stage, *args],
        capture_output=True, text=True, env=env, timeout=60,
    )  # fmt: skip
    assert result.returncode == 1
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error:")


def test_train_stage(monkeypatch, tmp_path):
    """The in-training eval runs on the stage the run trains on."""
    from mario_rl import evaluate as evaluate_module
    from mario_rl.train import Progress

    seen = {}

    def fake(model, episodes, seed, stage="1-1"):
        seen["stage"] = stage
        return {
            "clear_rate": 0.0,
            "death_rate": 0.0,
            "stall_rate": 1.0,
            "median_frames_to_flag": None,
        }

    monkeypatch.setattr(evaluate_module, "evaluate", fake)
    progress = Progress(tmp_path, 1, 1, stage="1-2")
    progress.model = SimpleNamespace(save=lambda path: None, logger=MagicMock())
    progress.evaluate()
    assert seen["stage"] == "1-2"


@pytest.mark.parametrize(
    "args",
    [
        ["--resume", "missing.zip", "--steps", "10"],
        ["--resume", "checkpoints/best.zip", "--start", "checkpoints/best.zip", "--steps", "10"],
        ["--resume", "checkpoints/best.zip", "--steps", "1"],
        ["--steps", "10", "--lr", "0", "1e-5"],
        ["--steps", "10", "--ent-coef", "0.01", "-0.1"],
    ],
)
def test_resume_args(args):
    env = os.environ | {"SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    result = subprocess.run(
        [sys.executable, "-m", "mario_rl.train", *args],
        capture_output=True, text=True, env=env, timeout=60,
    )  # fmt: skip
    assert result.returncode == 1
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith("error:")
