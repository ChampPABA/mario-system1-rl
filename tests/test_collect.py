import io
import json
from types import SimpleNamespace

import pytest

from mario_rl.collect import default_out, play_episode
from mario_rl.env import ACTIONS, MarioEnv
from mario_rl.jev import Decision, JevPolicy
from mario_rl.lookahead import Lookahead


class FakeClient:
    def __init__(self, choice: str) -> None:
        self.choice = choice

    def system_one(self, **_):
        answer = SimpleNamespace(choice=self.choice, probabilities={self.choice: 1.0})
        usage = SimpleNamespace(input_tokens=10, output_tokens=1)
        return SimpleNamespace(answers={"next_action": answer}, usage=usage, model="fake")


def test_unknown_action():
    with pytest.raises(ValueError, match="'down'"):
        JevPolicy(client=FakeClient("down")).choose({})


def test_stage_instructions():
    seen = {}

    class Spy(FakeClient):
        def system_one(self, **kw):
            seen["instructions"] = kw["questions"]["next_action"].instructions
            return super().system_one(**kw)

    JevPolicy(client=Spy("right"), stage="1-2").choose({})
    assert "World 1-2" in seen["instructions"] and "1-1" not in seen["instructions"]


@pytest.mark.parametrize(("stage", "out"), [("1-1", "artifacts/jev"), ("1-2", "artifacts/jev-1-2")])
def test_default_out(stage, out):
    assert str(default_out(stage)) == out


def test_stage():
    env, log = MarioEnv("1-2"), io.StringIO()
    end = play_episode(env, NeverJumps(), Lookahead("1-2"), seed=0, log=log)
    steps = [json.loads(line) for line in log.getvalue().splitlines()][:-1]
    assert env.ram[0x075C] == 1
    assert len(steps) == end["steps"]
    assert {len(line["vector"]) for line in steps} == {MarioEnv().observation_space.shape[0]}


class NeverJumps:
    """Alternates run and walk, never jumps: the first Goomba ends a short, real episode."""

    def __init__(self) -> None:
        self.calls = 0

    def choose(self, state):
        self.calls += 1
        action = ACTIONS.index("right+B" if self.calls % 2 else "right")
        return Decision(action, (0.0,) * 7, {"input_tokens": 1, "output_tokens": 1})


def test_collection_log():
    env, log = MarioEnv(), io.StringIO()
    end = play_episode(env, NeverJumps(), Lookahead(), seed=0, log=log)
    lines = [json.loads(line) for line in log.getvalue().splitlines()]
    steps = [line for line in lines if "vector" in line]
    assert lines[-1] == {"end": end} and end["died"]
    assert len(steps) == end["steps"]
    assert {len(line["vector"]) for line in steps} == {env.observation_space.shape[0]}
    # Jev decides every 2 steps: each decision is logged on both of its steps
    assert all(steps[i]["action"] == steps[i + 1]["action"] for i in range(0, len(steps) - 1, 2))
