import json
from collections import deque

import numpy as np
import pytest
import torch

from mario_rl.bc import train_bc
from mario_rl.env import MarioEnv
from mario_rl.train import (
    Progress,
    Ramp,
    build_model,
    format_line,
    load_actor,
    resume,
    summary,
)


@pytest.fixture(scope="module")
def env():
    env = MarioEnv()
    yield env
    env.close()


def params(module):
    return [p.detach().clone() for p in module.parameters()]


def test_start_from_bc_copies_actor_only(env, tmp_path):
    bc = build_model(env)
    bc.save(tmp_path / "bc.zip")
    model = build_model(env)
    load_actor(model, tmp_path / "bc.zip")
    for net in ("mlp_extractor.policy_net", "action_net", "mlp_extractor.value_net", "value_net"):
        same = all(
            torch.equal(a, b)
            for a, b in zip(
                params(model.policy.get_submodule(net)),
                params(bc.policy.get_submodule(net)),
                strict=True,
            )
        )
        assert same == (net in ("mlp_extractor.policy_net", "action_net")), net


def test_bad_start_is_one_line_error(env, tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_actor(build_model(env), tmp_path / "missing.zip")


def test_bc_learns_action_from_one_vector_value(env, tmp_path):
    rng = np.random.default_rng(0)
    with (tmp_path / "jev.jsonl").open("w") as log:
        for seed in range(20):
            for frame in range(40):
                vector = np.zeros(172, np.float32)
                vector[0] = rng.uniform(-1, 1)
                action = 1 if vector[0] > 0 else 2
                log.write(
                    json.dumps(
                        {"seed": seed, "frame": frame, "vector": vector.tolist(), "action": action}
                    )
                    + "\n"
                )
            log.write(json.dumps({"end": {"seed": seed}}) + "\n")
    accuracy = train_bc(build_model(env), tmp_path, epochs=15)
    assert accuracy > 0.8


def fake_infos(clears):
    """10 episodes: 3 cleared (frames 1000/1100/1200), 5 died, 2 stalled."""
    kinds = ["cleared"] * 3 + ["died"] * 5 + ["stalled"] * 2
    frames = [1000, 1100, 1200] + [300] * 7
    return [
        {
            kind: i < clears if kind == "cleared" else True,
            "frames": f,
            "x": 1000 + 100 * i,
            "episode": {"r": 100.0 + i},
        }
        for i, (kind, f) in enumerate(zip(kinds, frames, strict=True))
    ]


def test_summary():
    line = format_line(245_760, 812, summary(deque(fake_infos(3))), 4.1, 1020)
    assert "clear 30.0%  death 50.0%  stall 20.0%" in line
    assert "x mean 1450.0  max 1900" in line
    assert "rew mean 104.5" in line
    assert "flag frames 1100.0" in line
    assert line.startswith("[step   245,760] eps   812 | ")
    assert line.endswith("| 4.1 min  1,020 sps")
    no_clear = [dict(i, cleared=False) for i in fake_infos(3)]
    assert "flag frames -" in format_line(1, 10, summary(deque(no_clear)), 0.0, 1)


def test_summary_empty():
    assert summary(deque())["episodes"] == 0


def test_resume(env, tmp_path):
    saved = build_model(env)
    saved.num_timesteps = 4096
    saved.save(tmp_path / "ppo.zip")
    model = resume(tmp_path / "ppo.zip", env)
    assert model.num_timesteps == 4096
    for key, value in saved.policy.state_dict().items():  # actor and critic
        assert torch.equal(model.policy.state_dict()[key], value), key
    assert Progress(tmp_path, 100_000, 100_000, start=4096).next_save == 100_000
    progress = Progress(tmp_path, 100_000, 50_000, start=1_500_000)
    assert (progress.next_save, progress.next_eval) == (1_600_000, 1_550_000)


def test_resume_best(monkeypatch, tmp_path):
    """A worse eval after resume leaves the better best.zip alone."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from mario_rl import evaluate as evaluate_module

    (tmp_path / "best.zip").write_text("old")
    (tmp_path / "best.json").write_text(json.dumps({"clear": 0.9, "median_frames": 500}))
    monkeypatch.setattr(
        evaluate_module,
        "evaluate",
        lambda *a, **k: {
            "clear_rate": 0.5,
            "death_rate": 0.5,
            "stall_rate": 0.0,
            "median_frames_to_flag": 400,
        },
    )
    progress = Progress(tmp_path, 1, 1, start=4096)
    progress.model = SimpleNamespace(
        save=lambda path: path.write_text("new"), logger=MagicMock(), num_timesteps=5000
    )
    progress.evaluate()
    assert (tmp_path / "best.zip").read_text() == "old"


def test_ramp():
    fresh = Ramp(0.01, 0.001, 0, 1000)
    assert (fresh(1.0), fresh(0.5), fresh(0.0)) == pytest.approx((0.01, 0.0055, 0.001))
    resumed = Ramp(1e-4, 1e-5, 600, 1000)  # sb3 progress: whole run; ramp: 600..1000
    assert resumed(0.4) == pytest.approx(1e-4)
    assert resumed(0.2) == pytest.approx(5.5e-5)
    assert resumed(0.0) == pytest.approx(1e-5)


def test_ent_coef_follows_ramp(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    progress = Progress(tmp_path, 100_000, 100_000, ent=Ramp(0.01, 0.001, 0, 1000))
    progress.model = SimpleNamespace(ent_coef=0.01, logger=MagicMock())
    progress.num_timesteps = 500
    progress._on_rollout_end()  # no episodes yet: the coefficient still moves
    assert progress.model.ent_coef == pytest.approx(0.0055)
