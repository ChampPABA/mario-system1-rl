import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import sys

import numpy as np
import pygame
import pytest

from mario_rl.audio import MAX_QUEUED, RomAudio
from mario_rl.env import MarioEnv
from mario_rl.evaluate import load_model


@pytest.fixture(scope="module")
def model():
    return load_model("checkpoints/best.zip")


@pytest.fixture
def mirrored():
    pygame.init()
    audio, env = RomAudio(), MarioEnv()
    audio.attach(env)
    frames: list[tuple[int, int]] = []  # (nes-py x, mirror x) after every frame
    step = env._env.step

    def spy(press):
        out = step(press)
        if audio.available:
            mine, theirs = env.ram, audio.ram()
            frames.append((x_of(mine), x_of(theirs)))
        return out

    env._env.step = spy
    yield audio, env, frames
    audio.close()
    env.close()
    pygame.mixer.quit()


def x_of(ram) -> int:
    return int(ram[0x6D]) * 256 + int(ram[0x86])


def in_step(frames) -> bool:
    """Same trajectory; the mirror's RAM reads one frame ahead of nes-py's."""
    return all(frames[i][0] == frames[i - 1][1] for i in range(1, len(frames)))


def run(env, model, obs, steps):
    for _ in range(steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, _ = env.step(int(action))
        if done:
            break
    return obs


def test_mirror_follows_every_frame(mirrored, model):
    audio, env, frames = mirrored
    assert audio.available
    obs, _ = env.reset(seed=3)  # 25 NOOP start frames go through the mirror too
    run(env, model, obs, 400)  # jumps back to back: the A release frame is mirrored
    assert len(frames) > 1000 and in_step(frames)
    assert max(int(np.abs(c).max()) for c in audio.due) > 1000  # music, not silence


def test_restart_resyncs(mirrored, model):
    audio, env, frames = mirrored
    obs, _ = env.reset(seed=0)
    run(env, model, obs, 60)
    audio.pump()
    obs, _ = env.reset(seed=5)  # R or a model pick resets the env
    assert len(audio.due) == env.noop  # old sound dropped, only the new NOOP start is in
    assert audio.out == []
    frames.clear()
    run(env, model, obs, 80)
    assert in_step(frames)


def test_mute(mirrored, model):
    audio, env, frames = mirrored
    obs, _ = env.reset(seed=1)
    run(env, model, obs, 5)
    audio.pump()
    audio.toggle()
    assert not audio.channel.get_busy()  # silent at once, not after the queue drains
    obs = run(env, model, obs, 40)
    assert audio.label == "Unmute" and not audio.due and audio.frames > 100
    audio.pump()
    assert audio.out == []
    audio.toggle()
    run(env, model, obs, 40)
    assert len(audio.due) > 0 and in_step(frames)  # still with the picture after unmute


def test_sound_waits_for_its_frame(mirrored, model):
    audio, env, _ = mirrored
    obs, _ = env.reset(seed=0, options={"noop": 0})
    env.step(1)  # one decision = 4 emulated frames, not yet on screen
    assert len(audio.due) == 4 and len(audio.out) == 0
    audio.pump()  # the first of them is shown
    assert len(audio.due) == 3 and audio.out == [] and audio.channel.get_busy()  # heard now
    for _ in range(50):  # shown faster than heard: the mixer queue stays bounded
        if env.step(1)[2]:
            env.reset(seed=0)
        while audio.due:
            audio.pump()
    assert len(audio.out) <= MAX_QUEUED


def test_no_audio_device(monkeypatch, model):
    pygame.mixer.quit()
    monkeypatch.setenv("SDL_AUDIODRIVER", "no-such-driver")
    no_device(model)


def test_no_stable_retro(monkeypatch, model):
    monkeypatch.setitem(sys.modules, "stable_retro", None)  # import fails
    no_device(model)


def no_device(model):
    audio, env = RomAudio(), MarioEnv()
    assert not audio.available and audio.label == "no audio"
    audio.attach(env)
    obs, _ = env.reset(seed=0)
    run(env, model, obs, 20)
    audio.toggle()
    audio.pump()
    audio.close()
    env.close()
