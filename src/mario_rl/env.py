"""Wait-mode 1-1 env: one step = one 4-frame decision; the game waits for every decision."""

from typing import Any

import gym_super_mario_bros
import gymnasium
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium import spaces
from nes_py.wrappers import JoypadSpace

from mario_rl.parser import parse, to_vector

ACTIONS: tuple[str, ...] = tuple("+".join(buttons) for buttons in SIMPLE_MOVEMENT)
FRAMES_PER_STEP = 4


def make_env() -> JoypadSpace:
    """A fresh 1-1 emulator; RAM via `env.unwrapped.ram`."""
    return JoypadSpace(gym_super_mario_bros.make("SuperMarioBros-1-1-v0"), SIMPLE_MOVEMENT)


class MarioEnv(gymnasium.Env):
    def __init__(self) -> None:
        self._env = make_env()
        self.action_space = spaces.Discrete(len(ACTIONS))
        size = len(to_vector(self._reset_state(), self.ram))
        self.observation_space = spaces.Box(-1.0, 1.0, (size,), np.float32)

    def _reset_state(self) -> dict[str, Any]:
        _, self.info = self._env.reset()
        self.frames = 0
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
        return to_vector(self._reset_state(), self.ram), {}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        x_before = self.state["player"]["x"]
        for _ in range(FRAMES_PER_STEP):
            _, _, terminated, truncated, self.info = self._env.step(action)
            self.frames += 1
            if terminated or truncated:
                break
        self.state = parse(self.ram, self.info) | {"previous_action": action}
        cleared = bool(self.info["flag_get"])
        died = bool(self.info["death"]) or (terminated and not cleared)
        reward = (self.state["player"]["x"] - x_before) / 10  # placeholder until the reward task
        x = self.state["player"]["x"]
        out = {"cleared": cleared, "died": died, "frames": self.frames, "x": x}
        return to_vector(self.state, self.ram), reward, terminated or cleared, truncated, out

    def close(self) -> None:
        self._env.close()
