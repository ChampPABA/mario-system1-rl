"""Watch a policy (PPO zip or `jev`) play 1-1 in a window; the game advances only per decision."""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pygame

from mario_rl.env import ACTIONS, MarioEnv
from mario_rl.evaluate import load_model
from mario_rl.jev import JevPolicy
from mario_rl.lookahead import Lookahead

SCALE = 3
FPS = 60
STEPS_PER_DECISION = 2  # same cadence as collect.py


class Restart(Exception):
    pass


class Quit(Exception):
    pass


class Window:
    def __init__(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((256 * SCALE, 240 * SCALE))
        pygame.display.set_caption("mario_rl play  (R restart, Q quit)")
        self.font = pygame.font.SysFont("monospace", 22, bold=True)
        self.clock = pygame.time.Clock()

    def show(self, frame: np.ndarray, lines: list[str], fps: int = FPS) -> None:
        """Draw one frame with overlay, pace to `fps`, raise Restart/Quit on keys."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_q
            ):
                raise Quit
            if event.type == pygame.KEYDOWN and event.key == pygame.K_r:
                raise Restart
        image = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        self.screen.blit(pygame.transform.scale(image, self.screen.get_size()), (0, 0))
        for i, line in enumerate(lines):
            for color, off in (((0, 0, 0), 2), ((255, 255, 255), 0)):
                self.screen.blit(self.font.render(line, True, color), (8 + off, 6 + 26 * i + off))
        pygame.display.flip()
        self.clock.tick(fps)


class PpoPlayer:
    def __init__(self, model: Any) -> None:
        self.model = model

    def act(self, env: MarioEnv, obs: np.ndarray, steps: int, idle: Any) -> tuple[int, float]:
        action, _ = self.model.predict(obs, deterministic=False)
        tensor, _ = self.model.policy.obs_to_tensor(obs)
        probs = self.model.policy.get_distribution(tensor).distribution.probs[0]
        return int(action), float(probs[int(action)].detach())


class JevPlayer:
    def __init__(self) -> None:
        self.jev, self.lookahead = JevPolicy(), Lookahead()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.decision: Any = None

    def _decide(self, state: dict, snapshot: Any) -> Any:
        return self.jev.choose({**state, "lookahead": self.lookahead.probe(snapshot)})

    def act(self, env: MarioEnv, obs: np.ndarray, steps: int, idle: Any) -> tuple[int, float]:
        if steps % STEPS_PER_DECISION == 0:
            future = self.pool.submit(self._decide, env.state, env.snapshot())
            while not future.done():
                idle()  # keep the window alive on the held frame
            self.decision = future.result()
        d = self.decision
        return d.action, d.probabilities[d.action]

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.lookahead.close()


def play_episode(win: Window, env: MarioEnv, player: Any, seed: int, max_steps: int | None) -> None:
    obs, _ = env.reset(seed=seed)
    steps, info, done = 0, {}, False
    label = f"seed {seed}"

    def lines(extra: list[str]) -> list[str]:
        x = env.state["player"]["x"]
        return [f"x {x}  frames {env.frames}  {label}", *extra]

    def idle() -> None:
        win.show(env.screens[-1], lines(["thinking..."]), fps=30)

    while not done:
        if max_steps is not None and steps >= max_steps:
            raise Quit
        action, p = player.act(env, obs, steps, idle)
        obs, _, done, truncated, info = env.step(action)
        done = done or truncated
        steps += 1
        for frame in env.screens:
            win.show(frame, lines([f"{ACTIONS[action]}  p={p:.2f}"]))
    result = "CLEAR" if info["cleared"] else "DEATH" if info["died"] else "STALL"
    while True:  # R / Q raise out of show()
        win.show(
            env.screens[-1],
            lines([f"{result} in {info['frames']} frames", "R restart, Q quit"]),
            30,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, help="PPO .zip path, or 'jev'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, help=argparse.SUPPRESS)  # smoke tests
    args = parser.parse_args()
    try:
        player = JevPlayer() if args.policy == "jev" else PpoPlayer(load_model(Path(args.policy)))
    except Exception as e:  # trust boundary: bad path, bad zip, wrong shape, no API key
        print(f"error: {e}".splitlines()[0], file=sys.stderr)
        sys.exit(1)
    win, env, seed = Window(), MarioEnv(), args.seed
    try:
        while True:
            try:
                play_episode(win, env, player, seed, args.max_steps)
            except Restart:
                seed += 1
    except Quit:
        pass
    finally:
        if hasattr(player, "close"):
            player.close()
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
