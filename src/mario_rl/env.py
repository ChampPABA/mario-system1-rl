"""Wait-mode 1-1 env: one step = one 4-frame decision; the game waits for every decision."""

import sys
from collections.abc import Callable
from typing import Any

import gym_super_mario_bros
import gymnasium
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium import spaces
from nes_py.wrappers import JoypadSpace

from mario_rl.parser import parse, to_vector
from mario_rl.reward import reward

STAGES = tuple(f"{w}-{s}" for w in range(1, 9) for s in range(1, 5))
ACTIONS: tuple[str, ...] = tuple("+".join(buttons) for buttons in SIMPLE_MOVEMENT)
FRAMES_PER_STEP = 4
STALL_FRAMES = 600  # no new best x for this long ends the episode as failed
MAX_START_NOOP = 30
STAGE_BYTE = 0x075C
PLAYER_STATE = 0x1D  # 0 = on the ground
WITHOUT_A = {2: 1, 4: 3, 5: 0}  # NES needs A released between jumps


def check_stage(stage: str) -> str:
    """CLI trust boundary: the stage, or a one-line error and exit 1."""
    if stage not in STAGES:
        sys.exit(f"error: unknown stage {stage!r}, use 1-1 .. 8-4")
    return stage


def make_env(stage: str = "1-1") -> JoypadSpace:
    """A fresh emulator on `stage` (e.g. "1-2"); RAM via `env.unwrapped.ram`."""
    return JoypadSpace(gym_super_mario_bros.make(f"SuperMarioBros-{stage}-v0"), SIMPLE_MOVEMENT)


class MarioEnv(gymnasium.Env):
    def __init__(self, stage: str = "1-1") -> None:
        self.stage = stage
        self._env = make_env(stage)
        self.action_space = spaces.Discrete(len(ACTIONS))
        size = len(to_vector(self._reset_state(), self.ram))
        self.observation_space = spaces.Box(-1.0, 1.0, (size,), np.float32)

    def _reset_state(self, noop: int = 0) -> dict[str, Any]:
        screen, self.info = self._env.reset()
        self.noop = noop
        for _ in range(noop):
            screen, _, _, _, self.info = self._env.step(0)
        self.screens = [screen.copy()]  # nes_py reuses its screen buffer
        self.frames = 0
        self.best_x, self.last_progress = int(self.info["x_pos"]), 0
        self.state = parse(self.ram, self.info) | {"previous_action": 0}
        return self.state

    @property
    def ram(self) -> np.ndarray:
        return self._env.unwrapped.ram

    def snapshot(self) -> Any:
        """Emulator state for the lookahead (Jev only)."""
        return self._env.unwrapped.dump_state()

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        noop = (options or {}).get("noop")
        if noop is None:
            noop = int(self.np_random.integers(0, MAX_START_NOOP + 1))
        return to_vector(self._reset_state(noop), self.ram), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        best_before = self.best_x
        release = (
            action in WITHOUT_A
            and self.state["previous_action"] in WITHOUT_A
            and (self.ram[PLAYER_STATE] == 0)
        )
        self.screens = []
        for i in range(FRAMES_PER_STEP):
            press = WITHOUT_A[action] if release and i == 0 else action
            screen, _, terminated, truncated, self.info = self._env.step(press)
            self.screens.append(screen.copy())
            self.frames += 1
            if self.info["x_pos"] > self.best_x:
                self.best_x, self.last_progress = int(self.info["x_pos"]), self.frames
            if terminated or truncated or self.frames - self.last_progress >= STALL_FRAMES:
                break
        self.state = parse(self.ram, self.info) | {"previous_action": action}
        cleared = bool(self.info["flag_get"])
        died = bool(self.info["death"]) or (terminated and not cleared)
        stalled = not (died or cleared) and self.frames - self.last_progress >= STALL_FRAMES
        r = reward(self.best_x - best_before, died or stalled, cleared)
        out = {
            "cleared": cleared,
            "died": died,
            "stalled": stalled,
            "frames": self.frames,
            "x": self.state["player"]["x"],
        }
        return to_vector(self.state, self.ram), r, terminated or cleared or stalled, truncated, out

    def frames_to_next_stage(
        self, cap: int = 2000, on_frame: Callable[[np.ndarray], None] | None = None
    ) -> int | None:
        """After a clear: NOOP frames until the stage byte changes (1-2 loads); None at cap.

        `on_frame(screen)` sees every frame (play draws the stage ending with it)."""
        raw = self._env.unwrapped
        start = int(raw.ram[STAGE_BYTE])
        for n in range(1, cap + 1):
            raw._frame_advance(0)
            if on_frame is not None:
                on_frame(raw.screen)
            if int(raw.ram[STAGE_BYTE]) != start:
                return n
        return None

    def close(self) -> None:
        self._env.close()
