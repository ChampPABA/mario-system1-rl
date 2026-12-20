import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import subprocess
import sys
from pathlib import Path

import numpy as np
import pygame
import pytest

from mario_rl import play
from mario_rl.env import MarioEnv
from mario_rl.jev import Decision
from mario_rl.play import (
    Dashboard,
    JevPlayer,
    PpoPlayer,
    Quit,
    Sound,
    Switch,
    list_models,
    load_player,
    play_episode,
)

BEST, BC = "checkpoints/best.zip", "checkpoints/bc.zip"


def test_sampled():
    env, player = MarioEnv(), load_player(BEST)
    obs, _ = env.reset(seed=0)
    off_argmax = 0
    for step in range(200):
        action, probs = player.act(env, obs, step, None)
        assert abs(probs.sum() - 1) < 1e-4
        off_argmax += action != int(np.argmax(probs))
        obs, _, done, _, _ = env.step(action)
        if done:
            obs, _ = env.reset(seed=step)
    assert off_argmax > 0  # argmax would never pick a non-top action


class FakeJev:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def choose(self, state):
        if self.fail:
            raise ConnectionError("api down")
        return Decision(action=1, probabilities=(0.5, 0.5, 0, 0, 0, 0, 0), usage={})


def test_jev_sampled(monkeypatch):
    monkeypatch.setattr(play, "JevPolicy", FakeJev)
    env, player = MarioEnv(), JevPlayer()
    obs, _ = env.reset(seed=0)
    picks = {player.act(env, obs, step, lambda: None)[0] for step in range(0, 80, 2)}
    player.close()
    assert picks == {0, 1}  # Jev's own pick is 1; sampling also plays 0


def test_jev_api_error(monkeypatch):
    monkeypatch.setattr(play, "JevPolicy", lambda: FakeJev(fail=True))
    dash, env, player = Dashboard([BEST, "jev"], "jev"), MarioEnv(), JevPlayer()
    shown = []

    def show(frame, view, fps=60):
        shown.append(view["status"][0])
        if view["status"][0].startswith("Policy error"):
            raise Quit  # the window stayed up on the error screen

    dash.show = show
    with pytest.raises(Quit):
        play_episode(dash, env, player, seed=0, max_steps=None)
    player.close()
    assert "api down" in dash.error


def test_smoke(tmp_path):
    shot = tmp_path / "dash.png"
    result = subprocess.run(
        [sys.executable, "-m", "mario_rl.play", "--max-steps", "30", "--screenshot", str(shot)],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert result.returncode == 0, result.stderr
    assert pygame.image.load(str(shot)).get_size() == (768 + 480, 720)


def test_switch():
    dash = Dashboard([BEST, BC, "jev"], BEST)
    with pytest.raises(Switch) as picked:
        dash.pick(1)
    assert isinstance(picked.value.player, PpoPlayer) and dash.current == BC


def test_bad_zip(tmp_path, monkeypatch):
    bad = tmp_path / "broken.zip"
    bad.write_text("not a zip")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    dash = Dashboard([BEST, str(bad), "jev"], BEST)
    for index in (1, 2):  # broken zip, Jev without an API key
        dash.pick(index)  # no Switch raised
        assert dash.error and dash.current == BEST


def test_no_zips(tmp_path):
    assert list_models(tmp_path) == ["jev"]
    (tmp_path / "champ").mkdir()
    for name in ("ppo-1000k.zip", "ppo-100k.zip", "champ/best.zip"):
        (tmp_path / name).touch()
    assert [Path(p).name for p in list_models(tmp_path)] == [
        "jev", "best.zip", "ppo-100k.zip", "ppo-1000k.zip"
    ]  # fmt: skip
    (tmp_path / "bc.zip").touch()
    (tmp_path / "best.zip").touch()
    names = [Path(p).name for p in list_models(tmp_path)]
    assert names[:3] == ["best.zip", "bc.zip", "jev"]  # pinned on top


def test_mute():
    sound = Sound()
    assert sound.available and sound.play("jump") is not None
    sound.toggle()
    assert sound.label == "Unmute" and sound.play("jump") is None


def test_no_audio(monkeypatch):
    pygame.mixer.quit()
    monkeypatch.setenv("SDL_AUDIODRIVER", "no-such-driver")
    sound = Sound()
    assert not sound.available and sound.label == "no audio" and sound.play("death") is None
    sound.toggle()  # must not raise
    pygame.mixer.quit()
