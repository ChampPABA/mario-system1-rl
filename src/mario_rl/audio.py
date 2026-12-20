"""Real game sound for play: a stable-retro emulator mirrors every nes-py frame, its APU streamed.

nes-py has no audio. The mirror runs the same ROM (the one gym_super_mario_bros ships), takes a
copy of nes-py's RAM at every reset and then the same button byte every frame, so its music and
sound effects follow the picture. Nothing here touches MarioEnv.step: the env is only observed.
"""

import hashlib
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pygame
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

GAME = "SuperMarioBros-Nes-v0"
CACHE = Path.home() / ".cache" / "mario_rl" / "retro"
NES_FPS = 60.0988  # the APU's frame rate; display runs at play.FPS
START_FRAMES = 3  # buffered before playback starts, so the stream does not underrun at once
SYNC_RAM = [a for a in range(0x800) if not 0x100 <= a < 0x200]  # all RAM except the CPU stack


def rom_path() -> Path:
    import gym_super_mario_bros

    return Path(gym_super_mario_bros.__file__).parent / "_roms" / "super-mario-bros.nes"


def integration(root: Path = CACHE) -> Path:
    """A stable-retro integration for gym_super_mario_bros's ROM, built once under `root`."""
    import stable_retro.data

    rom = rom_path().read_bytes()
    game = root / GAME
    if not (game / "rom.nes").exists() or (game / "rom.nes").read_bytes() != rom:
        shutil.copytree(Path(stable_retro.data.__file__).parent / "stable" / GAME, game,
                        dirs_exist_ok=True)  # fmt: skip
        (game / "rom.nes").write_bytes(rom)
        (game / "rom.sha").write_text(hashlib.sha1(rom).hexdigest())
    return root


class RomAudio:
    def __init__(self, display_fps: int = 60) -> None:
        self.muted, self.frames, self.pending = False, 0, []
        self.retro: Any = None
        self.channel: Any = None
        try:
            import stable_retro
            import stable_retro.data as data

            data.Integrations.add_custom_path(str(integration()))
            retro = stable_retro.make(
                GAME,
                inttype=data.Integrations.ALL,
                use_restricted_actions=stable_retro.Actions.ALL,
                render_mode=None,  # sound only: no second window
            )
            retro.reset()  # step() works even before the first attached reset
        except Exception:  # stable-retro missing or the ROM will not load: play stays silent
            return
        try:
            # played a hair slower so the APU's 60.0988 frames last as long as display frames
            rate = round(retro.em.get_audio_rate() * display_fps / NES_FPS)
            pygame.mixer.quit()  # pygame.init() may have opened it at 44.1 kHz already
            pygame.mixer.init(rate, -16, 2, 512, allowedchanges=0)  # SDL converts to the device
            self.channel = pygame.mixer.Channel(0)
        except Exception:  # no audio device
            retro.close()
            return
        self.retro = retro
        self.buttons = [self._press(names, retro.buttons) for names in SIMPLE_MOVEMENT]

    @staticmethod
    def _press(names: list[str], buttons: list[str | None]) -> np.ndarray:
        out = np.zeros(len(buttons), np.int8)
        for name in names:
            if name != "NOOP":
                out[buttons.index(name.upper())] = 1
        return out

    @property
    def available(self) -> bool:
        return self.retro is not None

    @property
    def label(self) -> str:
        return "no audio" if not self.available else "Unmute" if self.muted else "Mute"

    def attach(self, env: Any) -> None:
        """Mirror `env`'s emulator: every reset copies its RAM, every frame its button byte."""
        inner_reset, inner_step = env._env.reset, env._env.step

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = inner_reset(*args, **kwargs)
            self.reset(env.ram)
            return out

        def step(press: int) -> Any:
            self.step(press)
            return inner_step(press)

        env._env.reset, env._env.step = reset, step

    def reset(self, ram: np.ndarray) -> None:
        self.flush()
        if not self.available:
            return
        self.retro.reset()
        for address in SYNC_RAM:
            self.retro.data.memory.assign(address, "|u1", int(ram[address]))
        self.frames = 0

    def step(self, press: int) -> None:
        """Advance the mirror one frame and buffer its sound unless muted; show() pumps it."""
        if not self.available:
            return
        self.retro.step(self.buttons[press])
        self.frames += 1
        if not self.muted:
            self.pending.append(self.retro.em.get_audio().copy())

    def pump(self) -> None:
        """Hand buffered frames to the mixer: start once START_FRAMES are in, then keep a queue."""
        if not self.pending or self.muted:
            return
        if self.channel.get_busy():
            if self.channel.get_queue() is not None:
                return
            self.channel.queue(self._sound())
        elif len(self.pending) >= START_FRAMES:
            self.channel.play(self._sound())

    def _sound(self) -> Any:
        chunk = np.ascontiguousarray(np.concatenate(self.pending))
        self.pending = []
        return pygame.sndarray.make_sound(chunk)

    def flush(self) -> None:
        """Drop everything buffered or playing (restart, model switch, mute)."""
        self.pending = []
        if self.channel is not None:
            self.channel.stop()

    def toggle(self) -> None:
        self.muted = not self.muted
        if self.muted:
            self.flush()

    def ram(self) -> np.ndarray:
        return self.retro.get_ram()

    def close(self) -> None:
        self.flush()
        if self.retro is not None:
            self.retro.close()
