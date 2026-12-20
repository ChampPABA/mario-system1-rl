"""Real game sound for play: a stable-retro emulator mirrors every nes-py frame, its APU streamed.

nes-py has no audio. The mirror runs the same ROM (the one gym_super_mario_bros ships), takes a
copy of nes-py's RAM at every reset and then the same button byte every frame, so its music and
sound effects follow the picture. Nothing here touches MarioEnv.step: the env is only observed.
"""

import hashlib
import shutil
import time
from collections import deque
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

GAME = "SuperMarioBros-Nes-v0"
CACHE = Path.home() / ".cache" / "mario_rl" / "retro"
NES_FPS = 60.0988  # the APU's frame rate; display runs at play.FPS
MAX_QUEUED = 3  # shown frames waiting for the mixer; older ones are dropped so delay cannot grow
CHUNK = 256  # mixer buffer in samples (~8 ms)
SYNC_RAM = [a for a in range(0x800) if not 0x100 <= a < 0x200]  # all RAM except the CPU stack

AREA = (0x760, 0x74E, 0x750)  # area number, area type, area pointer: change together at pipes


def player_x(ram: Any) -> int:
    return int(ram[0x6D]) * 256 + int(ram[0x86])


def rom_path() -> Path:
    import gym_super_mario_bros

    return Path(gym_super_mario_bros.__file__).parent / "_roms" / "super-mario-bros.nes"


def integration(root: Path = CACHE) -> Path:
    """A stable-retro integration for gym_super_mario_bros's ROM, built once under `root`."""
    import stable_retro.data

    rom = rom_path().read_bytes()
    game = root / GAME
    stamp = f"{hashlib.sha1(rom).hexdigest()} {version('stable-retro')}"
    if not (game / "built").exists() or (game / "built").read_text() != stamp:
        shutil.copytree(Path(stable_retro.data.__file__).parent / "stable" / GAME, game,
                        dirs_exist_ok=True)  # fmt: skip
        (game / "rom.nes").write_bytes(rom)
        (game / "rom.sha").write_text(hashlib.sha1(rom).hexdigest())
        (game / "built").write_text(stamp)  # rebuilt when the ROM or stable-retro changes
    return root


class RomAudio:
    live: RomAudio | None = None  # stable-retro allows one emulator per process

    def __init__(self, display_fps: int = 60) -> None:
        if RomAudio.live is not None:
            RomAudio.live.close()
        self.muted, self.frames, self.resyncs, self.apart = False, 0, 0, 0
        self.due: deque[np.ndarray] = deque()  # emulated, waiting for their frame to be shown
        self.out: list[np.ndarray] = []  # shown, waiting for the mixer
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
            import pygame

            # played a hair slower so the APU's 60.0988 frames last as long as display frames
            rate = round(retro.em.get_audio_rate() * display_fps / NES_FPS)
            pygame.mixer.quit()  # pygame.init() may have opened it at 44.1 kHz already
            pygame.mixer.init(rate, -16, 2, CHUNK, allowedchanges=0)  # SDL converts for the device
            self.channel = pygame.mixer.Channel(0)
        except Exception:  # no audio device
            retro.close()
            return
        self.retro = retro
        RomAudio.live = self
        self.buttons = [self._press(names, retro.buttons) for names in SIMPLE_MOVEMENT]

    @staticmethod
    def _press(names: list[str], buttons: list[str | None]) -> np.ndarray:
        out = np.zeros(len(buttons), np.uint8)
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
        """Mirror `env`'s emulator: every reset copies its RAM, every frame its button byte.

        nes-py runs some frames inside its own step (smb_env._did_step: pipe and area-change
        skips) that the mirror never sees, so it would stay in the old area (1-2's exit pipe:
        underground music above ground). After each frame the area bytes (AREA) are compared;
        when they differ for more than 2 frames in a row (the mirror reads one frame ahead, so
        1 is normal) nes-py's RAM is copied again, as at reset but without touching the sound."""
        inner_reset, inner_step = env._env.reset, env._env.step

        def reset(*args: Any, **kwargs: Any) -> Any:
            out = inner_reset(*args, **kwargs)
            self.reset(env.ram)
            return out

        def step(press: int) -> Any:
            self.step(press)
            out = inner_step(press)
            self.check_area(env.ram)
            return out

        env._env.reset, env._env.step = reset, step

    def reset(self, ram: np.ndarray) -> None:
        self.flush()
        if not self.available:
            return
        self.retro.reset()
        self.copy(ram)
        self.frames = self.apart = 0

    def copy(self, ram: np.ndarray) -> None:
        for address in SYNC_RAM:
            self.retro.data.memory.assign(address, "|u1", int(ram[address]))

    def check_area(self, ram: np.ndarray) -> None:
        """Copy nes-py's RAM again once the mirror is in another area or >8 px off for 3 frames."""
        if not self.available:
            return
        mirror = self.ram()
        # x too: after the 1-2 exit pipe the mirror can stall at a wall nes-py walks past
        off = any(mirror[a] != ram[a] for a in AREA) or abs(player_x(mirror) - player_x(ram)) > 8
        self.apart = self.apart + 1 if off else 0
        if self.apart > 2:
            self.copy(ram)
            self.apart, self.resyncs = 0, self.resyncs + 1

    def step(self, press: int) -> None:
        """Advance the mirror one frame; its sound waits until show() puts that frame on screen."""
        if not self.available:
            return
        # the emulator itself, not the gym env: no done check (Mario may die), no picture
        self.retro.em.set_button_mask(self.buttons[press], 0)
        self.retro.em.step()
        self.frames += 1
        if not self.muted:
            self.due.append(self.retro.em.get_audio().copy())

    def drop_unshown(self) -> None:
        """Forget sound of frames that never reach the screen (the NOOP start after a reset);
        left in, they would put every later frame's sound that many frames behind."""
        self.due.clear()

    def pump(self) -> None:
        """Called once per shown frame: release that frame's sound and keep the mixer fed."""
        if self.due:
            self.out.append(self.due.popleft())
            del self.out[:-MAX_QUEUED]
        if not self.out:
            return
        if not self.channel.get_busy():
            self.channel.play(self._sound())
        elif self.channel.get_queue() is None:
            self.channel.queue(self._sound())

    def pace(self, cap: float = 0.05) -> bool:
        """The audio clock paces the picture: wait until the frame before this one has been heard.

        False when nothing is playing (muted, no audio, Jev thinking): show() falls back to its
        clock. Display and sound then share one clock, so the stream neither runs dry nor queues up.
        """
        if not self.available or self.muted or not self.channel.get_busy():
            return False
        end = time.perf_counter() + cap
        while self.channel.get_queue() is not None and time.perf_counter() < end:
            time.sleep(0.001)
        return True

    def _sound(self) -> Any:
        import pygame

        chunk = np.ascontiguousarray(np.concatenate(self.out))
        self.out = []
        return pygame.sndarray.make_sound(chunk)

    def flush(self) -> None:
        """Drop everything not yet heard (restart, model switch, mute)."""
        self.due.clear()
        self.out = []
        if self.channel is not None:
            self.channel.stop()

    def toggle(self) -> None:
        self.muted = not self.muted
        if self.muted:
            self.flush()

    def ram(self) -> np.ndarray:
        self.retro.data.update_ram()
        return self.retro.get_ram()

    def close(self) -> None:
        self.flush()
        if self.retro is not None:
            self.retro.close()
        self.channel = self.retro = None
        if RomAudio.live is self:
            RomAudio.live = None
