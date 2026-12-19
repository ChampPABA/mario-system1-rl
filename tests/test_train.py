import json

import numpy as np
import pytest
import torch

from mario_rl.bc import train_bc
from mario_rl.env import MarioEnv
from mario_rl.train import build_model, load_actor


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
