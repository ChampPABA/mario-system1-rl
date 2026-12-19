"""Student vector on the real 1-1 emulator: layout from the T2 spec, not from to_vector."""

import numpy as np
import pytest

from mario_rl.env import MarioEnv
from mario_rl.lookahead import Lookahead

# spec layout: player 10, previous action 7, 3 enemies x 4, grid 13 rows x 11 cols
ENEMIES = slice(17, 29)
GRID = slice(29, 172)
RUN = 3  # right+B


@pytest.fixture
def env():
    e = MarioEnv()
    yield e
    e.close()


def test_reset_frame_has_no_enemies_and_fixed_length(env):
    obs, _ = env.reset(options={"noop": 0})
    assert obs.shape == (172,)
    assert obs.dtype == np.float32
    assert not obs[ENEMIES].any()
    obs, *_ = env.step(RUN)
    assert obs.shape == (172,)
    assert obs.min() >= -1.0 and obs.max() <= 1.0


def grid(obs):
    return obs[GRID].reshape(13, 11)  # column 2 = Mario's tile column


def test_first_goomba_seen_ahead_on_solid_ground(env):
    obs, _ = env.reset(options={"noop": 0})
    while not env.state["enemies"]:
        obs, *_ = env.step(RUN)
    assert obs[17] == 1.0 and obs[18] > 0  # slot 0: present, ahead
    feet_row = env.state["player"]["y"] // 16  # first row below Mario's feet
    assert grid(obs)[feet_row, 2] == 1.0

    # 4 tiles out: close enough that running into it dies within the 32-frame horizon, far
    # enough that a jump still clears it (measured: at ~1 tile even the jump is too late)
    while env.state["enemies"][0]["dx"] >= 64:
        env.step(RUN)
    probe = Lookahead().probe(env.snapshot())
    assert not probe["run"]["safe"]
    assert probe["jump"]["safe"]


def test_grid_reads_across_the_tile_buffer_page_wrap(env):
    obs, _ = env.reset(options={"noop": 0})
    # hold right+B, jumping any enemy within 4 tiles (right+B alone dies to the first Goomba)
    for _ in range(200):
        if 26 <= env.state["player"]["x"] // 16 <= 30:
            break
        close = any(0 < e["dx"] < 64 for e in env.state["enemies"])
        obs, _, terminated, *_ = env.step(4 if close else RUN)
        assert not terminated
    else:
        pytest.fail("never reached tile column 26")
    # 1-1 ground is unbroken through level column 47 (checked on the emulator)
    assert grid(obs)[12].tolist() == [1.0] * 11
