"""Dashboard: watch a PPO zip or Jev play a stage, one decision at a time, always sampled."""

import argparse
import re
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import numpy as np
import pygame

from mario_rl.audio import RomAudio
from mario_rl.env import ACTIONS, FRAMES_PER_STEP, MarioEnv, check_stage
from mario_rl.evaluate import load_model
from mario_rl.jev import JevPolicy
from mario_rl.lookahead import Lookahead

SCALE = 3
GAME_W, GAME_H = 256 * SCALE, 240 * SCALE
PANEL_W = 480
FPS = 60
STEPS_PER_DECISION = 2  # Jev: same cadence as collect.py
FLAG_X = 3160  # x_pos where Mario grabs the flagpole
GRID_ROWS, GRID_COLS, GRID_MARIO_COL = 13, 11, 2  # the student's tile grid, see parser.to_vector
LIST_ROWS = 6

BG, SURFACE, LINE = (15, 17, 21), (24, 27, 33), (50, 56, 66)
TEXT, MUTED, ACCENT = (236, 239, 243), (141, 150, 163), (120, 170, 220)
GOOD, WARN, BAD = (108, 191, 132), (220, 175, 95), (210, 110, 100)


class Restart(Exception):
    pass


class Quit(Exception):
    pass


class Switch(Exception):
    def __init__(self, player: Any, name: str) -> None:
        self.player, self.name = player, name


def list_models(root: Path = Path("checkpoints")) -> list[str]:
    """Pinned first (best, bc, jev), then every other zip under `root`, ppo-100k before 1000k."""
    paths = sorted(
        root.rglob("*.zip"),
        key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(p))],
    )
    pinned = [str(root / n) for n in ("best.zip", "bc.zip") if (root / n).exists()]
    return [*pinned, "jev", *(str(p) for p in paths if str(p) not in pinned)]


def label(name: str) -> str:
    """List text: path under checkpoints/ without .zip; `jev` names its source."""
    if name == "jev":
        return "jev  (TypeSafe API)"
    path = Path(name)
    with suppress(ValueError):
        path = path.relative_to("checkpoints")
    return str(path.with_suffix(""))


def load_player(name: str, stage: str = "1-1") -> Any:
    return JevPlayer(stage) if name == "jev" else PpoPlayer(load_model(Path(name)))


class PpoPlayer:
    def __init__(self, model: Any) -> None:
        self.model = model

    def act(self, env: MarioEnv, obs: np.ndarray, steps: int, idle: Any) -> tuple[int, np.ndarray]:
        tensor, _ = self.model.policy.obs_to_tensor(obs)
        dist = self.model.policy.get_distribution(tensor).distribution
        probs = dist.probs[0].detach().numpy()
        return int(dist.sample()[0]), probs  # sampled, never argmax

    def close(self) -> None:
        pass


def sample(probs: np.ndarray) -> int:
    """Draw an action from `probs` (never argmax); uniform if they are all zero."""
    total = probs.sum()
    return int(np.random.choice(len(probs), p=probs / total if total > 0 else None))


class JevPlayer:
    def __init__(self, stage: str = "1-1") -> None:
        self.jev = JevPolicy(stage=stage)  # raises without TYPESAFE_API_KEY
        self.lookahead = Lookahead(stage)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.decision: Any = None

    def _decide(self, state: dict, snapshot: Any) -> Any:
        return self.jev.choose({**state, "lookahead": self.lookahead.probe(snapshot)})

    def act(self, env: MarioEnv, obs: np.ndarray, steps: int, idle: Any) -> tuple[int, np.ndarray]:
        if steps % STEPS_PER_DECISION == 0:
            future = self.pool.submit(self._decide, env.state, env.snapshot())
            while not future.done():
                idle()  # keep the window alive on the held frame
            probs = np.array(future.result().probabilities)
            self.decision = sample(probs), probs  # held for STEPS_PER_DECISION steps
        return self.decision

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.lookahead.close()


class Dashboard:
    def __init__(self, models: list[str], current: str, stage: str = "1-1") -> None:
        pygame.init()
        pygame.display.set_caption("mario_rl  (R restart, M mute, Up/Down + Enter model, Q quit)")
        self.screen = pygame.display.set_mode((GAME_W + PANEL_W, GAME_H))
        self.clock = pygame.time.Clock()
        mono = pygame.font.match_font("dejavusansmono,liberationmono,monospace")
        sans = pygame.font.match_font("dejavusans,liberationsans,arial")
        self.font = pygame.font.Font(sans, 16)
        self.small = pygame.font.Font(sans, 13)
        self.big = pygame.font.Font(sans, 22)
        self.mono = pygame.font.Font(mono, 14)
        self.mono_bold = pygame.font.Font(
            pygame.font.match_font("dejavusansmono,liberationmono,monospace", bold=True), 14
        )
        self.audio = RomAudio(FPS)
        self.models, self.current, self.stage = models, current, stage
        self.cursor = models.index(current) if current in models else 0
        self.error = ""
        self.history: deque[tuple[str, int]] = deque(maxlen=10)
        self.buttons: dict[str, pygame.Rect] = {}
        self.rows: list[tuple[pygame.Rect, int]] = []

    # input -----------------------------------------------------------------
    def pick(self, index: int) -> None:
        """Load models[index]; on success raise Switch, else keep the current model."""
        name = self.models[index]
        self.cursor = index
        pygame.draw.rect(self.screen, BG, (GAME_W, 0, PANEL_W, 42))
        self._text(f"Loading {label(name)}...", self.big, WARN, GAME_W + 20, 14)
        pygame.display.flip()
        try:
            player = load_player(name, self.stage)
        except Exception as e:  # trust boundary: bad zip, wrong shape, no API key
            self.error = f"{label(name)}: {str(e).splitlines()[0] if str(e) else type(e)}"
            return
        self.current, self.error = name, ""
        raise Switch(player, name)

    def handle(self, event: Any) -> None:
        if event.type == pygame.QUIT:
            raise Quit
        if event.type == pygame.KEYDOWN:
            key = event.key
            if key in (pygame.K_q, pygame.K_ESCAPE):
                raise Quit
            if key == pygame.K_r:
                raise Restart
            if key == pygame.K_m:
                self.audio.toggle()
            if key in (pygame.K_UP, pygame.K_DOWN):
                step = -1 if key == pygame.K_UP else 1
                self.cursor = (self.cursor + step) % len(self.models)
            if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.pick(self.cursor)
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.buttons.get("restart", pygame.Rect(0, 0, 0, 0)).collidepoint(event.pos):
                raise Restart
            if self.buttons.get("mute", pygame.Rect(0, 0, 0, 0)).collidepoint(event.pos):
                self.audio.toggle()
            for rect, index in self.rows:
                if rect.collidepoint(event.pos):
                    self.pick(index)
        if event.type == pygame.MOUSEWHEEL:
            self.cursor = (self.cursor - event.y) % len(self.models)

    # drawing ---------------------------------------------------------------
    def _text(self, value: str, font: Any, color: tuple, x: int, y: int) -> int:
        surface = font.render(value, True, color)
        self.screen.blit(surface, (x, y))
        return surface.get_width()

    def _label(self, value: str, x: int, y: int) -> None:
        self._text(value.upper(), self.small, MUTED, x, y)

    def show(self, frame: np.ndarray, view: dict[str, Any], fps: int = FPS) -> None:
        """Draw one frame and the panel, pace to `fps`; input may raise Restart/Quit/Switch."""
        for event in pygame.event.get():
            self.handle(event)
        self.audio.pump()
        image = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        self.screen.blit(pygame.transform.scale(image, (GAME_W, GAME_H)), (0, 0))
        self._panel(view)
        pygame.display.flip()
        if not self.audio.pace():
            self.clock.tick(fps)

    def _panel(self, v: dict[str, Any]) -> None:
        x0, w = GAME_W + 20, PANEL_W - 40
        pygame.draw.rect(self.screen, BG, (GAME_W, 0, PANEL_W, GAME_H))
        status, color = v["status"]
        self._text(status, self.big, color, x0, 14)
        self._text(f"{self.stage} · seed {v['seed']}", self.font, MUTED, x0 + w - 110, 20)
        self._text(Path(self.current).name, self.font, TEXT, x0, 44)

        y = 74  # stats
        stats = [
            ("x", f"{v['x']}"),
            ("frames", f"{v['frames']}"),
            ("decision", f"{v['latency_ms']:.1f} ms"),
            ("reward", f"{v['reward']:+.1f} / {v['total']:.0f}"),
        ]
        for i, (name, value) in enumerate(stats):
            cx = x0 + i * (w // 4)
            self._label(name, cx, y)
            self._text(value, self.font, TEXT, cx, y + 16)
        y += 46
        if self.stage == "1-1":  # FLAG_X is 1-1's flag; other stages have no known one
            pygame.draw.rect(self.screen, SURFACE, (x0, y, w, 8), border_radius=4)
            done = int(w * min(1.0, v["x"] / FLAG_X))
            pygame.draw.rect(self.screen, GOOD, (x0, y, done, 8), border_radius=4)
            self._text("flag", self.small, MUTED, x0 + w - 24, y + 10)

        y += 30  # action probabilities
        self._label("action probabilities (sampled)", x0, y)
        y += 20
        probs = v["probs"]
        for i, name in enumerate(ACTIONS):
            chosen = i == v["action"]
            self._text(name, self.mono, TEXT if chosen else MUTED, x0, y + 1)
            bar_x, bar_w = x0 + 120, w - 170
            pygame.draw.rect(self.screen, SURFACE, (bar_x, y + 3, bar_w, 12), border_radius=3)
            fill = int(bar_w * float(probs[i])) if probs is not None else 0
            pygame.draw.rect(
                self.screen, ACCENT if chosen else LINE, (bar_x, y + 3, fill, 12), border_radius=3
            )
            if probs is not None:
                self._text(f"{probs[i]:4.0%}", self.mono, TEXT if chosen else MUTED, x0 + w - 42, y)
            y += 20

        y += 12  # student grid + recent results
        self._label("student sees", x0, y)
        self._label("last 10", x0 + 190, y)
        y += 20
        self._grid(v["obs"], v["state"], x0, y, 13)
        ry = y
        for result, frames in reversed(self.history):
            c = GOOD if result == "CLEAR" else BAD if result == "DEATH" else WARN
            pygame.draw.circle(self.screen, c, (x0 + 196, ry + 8), 5)
            self._text(f"{result.lower():6} {frames} f", self.mono, TEXT, x0 + 208, ry)
            ry += 17
        y += GRID_ROWS * 13 + 14

        n = len(self.models)
        self._label("model  (click, or Up/Down + Enter)", x0, y)
        self._text(f"{self.cursor + 1}/{n}", self.small, MUTED, x0 + w - 40, y)
        y += 20
        shown = LIST_ROWS - bool(self.error)  # the error line takes the last row's place
        top = min(max(0, self.cursor - shown // 2), max(0, n - shown))
        divider = self.models.index("jev") + 1 if "jev" in self.models else 0
        list_y, self.rows = y, []
        for index in range(top, min(top + shown, n)):
            rect = pygame.Rect(x0, y, w - 10, 19)
            if index == self.cursor:
                pygame.draw.rect(self.screen, SURFACE, rect, border_radius=3)
            playing = self.models[index] == self.current
            text = ("● " if playing else "  ") + label(self.models[index])
            font, color = (self.mono_bold, TEXT) if playing else (self.mono, MUTED)
            self._text(text, font, color, x0 + 4, y + 1)
            if index == divider - 1 and index + 1 < n:  # pinned above, other checkpoints below
                pygame.draw.line(self.screen, LINE, (x0, y + 19), (x0 + w - 10, y + 19))
            self.rows.append((rect, index))
            y += 19
        if n > shown:  # scrollbar
            track = shown * 19
            pygame.draw.rect(self.screen, SURFACE, (x0 + w - 4, list_y, 4, track), border_radius=2)
            thumb = max(12, track * shown // n)
            ty = list_y + (track - thumb) * top // max(1, n - shown)
            pygame.draw.rect(self.screen, MUTED, (x0 + w - 4, ty, 4, thumb), border_radius=2)
        y = GAME_H - 64
        if self.error:
            self._text(self.error[:60], self.small, BAD, x0, y - 4)
        y += 16
        self.buttons = {}
        for i, (key, caption) in enumerate((("restart", "Restart  R"), ("mute", self.audio.label))):
            rect = pygame.Rect(x0 + i * 130, y, 120, 32)
            pygame.draw.rect(self.screen, SURFACE, rect, border_radius=6)
            pygame.draw.rect(self.screen, LINE, rect, 1, border_radius=6)
            off = (120 - self.font.size(caption)[0]) // 2
            self._text(caption, self.font, TEXT, rect.x + off, rect.y + 7)
            self.buttons[key] = rect
        self._text("Q quit", self.small, MUTED, x0 + w - 44, y + 9)

    def _grid(self, obs: np.ndarray, state: dict, x: int, y: int, cell: int) -> None:
        tiles = obs[-GRID_ROWS * GRID_COLS :].reshape(GRID_ROWS, GRID_COLS)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                color = (150, 110, 80) if tiles[r, c] > 0 else SURFACE
                pygame.draw.rect(
                    self.screen, color, (x + c * cell, y + r * cell, cell - 1, cell - 1)
                )
        p = state["player"]
        here = p["x"] // 16

        def mark(px: int, py: int, color: tuple) -> None:
            c, r = px // 16 - here + GRID_MARIO_COL, (py - 16) // 16  # grid row 0 = screen y 32
            if 0 <= c < GRID_COLS and 0 <= r < GRID_ROWS:
                pygame.draw.rect(
                    self.screen, color, (x + c * cell, y + r * cell, cell - 1, cell - 1)
                )

        for e in state["enemies"]:
            mark(p["x"] + e["dx"], p["y"] + e["dy"], BAD)
        mark(p["x"], p["y"], ACCENT)

    def save(self, path: Path) -> None:
        pygame.image.save(self.screen, str(path))


def play_episode(
    dash: Dashboard, env: MarioEnv, player: Any, seed: int, max_steps: int | None
) -> None:
    obs, _ = env.reset(seed=seed)
    dash.audio.drop_unshown()  # the NOOP start is not drawn, so its sound must not queue either
    view: dict[str, Any] = {
        "status": ("Playing", ACCENT), "seed": seed, "x": env.state["player"]["x"], "frames": 0,
        "latency_ms": 0.0, "reward": 0.0, "total": 0.0, "probs": None, "action": -1,
        "obs": obs, "state": env.state,
    }  # fmt: skip

    def idle() -> None:
        dash.show(env.screens[-1], view | {"status": ("Jev thinking...", WARN)}, fps=30)

    steps, info, done = 0, {}, False
    while not done:
        if max_steps is not None and steps >= max_steps:
            raise Quit
        started = time.perf_counter()
        try:
            action, probs = player.act(env, obs, steps, idle)
        except Restart, Quit, Switch:
            raise
        except Exception as e:  # Jev API or network failure: keep the window up
            dash.error = f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
            info = {"cleared": False, "died": False, "frames": env.frames, "error": True}
            break
        latency = (time.perf_counter() - started) * 1000
        obs, r, done, truncated, info = env.step(action)
        done = done or truncated
        steps += 1
        view |= {
            "x": info["x"], "frames": info["frames"], "latency_ms": latency, "reward": r,
            "total": view["total"] + r, "probs": probs, "action": action, "obs": obs,
            "state": env.state,
        }  # fmt: skip
        for frame in env.screens:
            dash.show(frame, view)
    if info.get("error"):
        view["status"] = ("Policy error  (R: retry, or pick a model)", BAD)
        while True:
            dash.show(env.screens[-1], view, 30)
    result = "CLEAR" if info["cleared"] else "DEATH" if info["died"] else "STALL"
    dash.history.append((result, info["frames"]))
    last = env.screens[-1]
    view["status"] = (f"{result} in {info['frames']} frames  (R: next seed)", BAD)
    if info["cleared"]:
        last, after = finish_stage(dash, env, view)
        loads = f"next stage at {info['frames'] + after}" if after else "next stage did not load"
        view["status"] = (f"CLEAR {info['frames']} f, {loads}  (R: next seed)", GOOD)
    while True:  # R / Q / M / a model pick raise out of show()
        dash.show(last, view, 30)


def finish_stage(dash: Dashboard, env: MarioEnv, view: dict) -> tuple[np.ndarray, int | None]:
    """Play on after the flag (slide, castle, timer tally, fireworks) until 1-2 loads, with sound.

    Frames go out in groups of FRAMES_PER_STEP, the rhythm of play itself, so the audio stream
    gets the same chunk sizes. MarioEnv.step is not used: training and eval stop at the flag."""
    view["status"] = ("Clear! finishing the stage", GOOD)
    batch: list[np.ndarray] = []
    shown = [env.screens[-1]]

    def frame(screen: np.ndarray) -> None:
        batch.append(screen.copy())
        dash.audio.step(0)
        if len(batch) == FRAMES_PER_STEP:
            for s in batch:
                dash.show(s, view)
            shown[0] = batch[-1]
            batch.clear()

    after = env.frames_to_next_stage(on_frame=frame)
    for s in batch:
        dash.show(s, view)
    return (batch[-1] if batch else shown[0]), after


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default="checkpoints/best.zip", help="PPO .zip path, or 'jev'")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", default="1-1", metavar="W-S", help="1-1 .. 8-4")
    parser.add_argument("--max-steps", type=int, help=argparse.SUPPRESS)  # smoke tests
    parser.add_argument("--screenshot", type=Path, help=argparse.SUPPRESS)  # smoke tests
    args = parser.parse_args()
    check_stage(args.stage)
    try:
        player = load_player(args.policy, args.stage)
    except Exception as e:  # trust boundary: bad path, bad zip, wrong shape, no API key
        print(f"error: {e}".splitlines()[0], file=sys.stderr)
        sys.exit(1)
    models = list_models()
    if args.policy not in models:
        models.insert(0, args.policy)
    dash, env, seed = Dashboard(models, args.policy, args.stage), MarioEnv(args.stage), args.seed
    dash.audio.attach(env)
    try:
        while True:
            try:
                play_episode(dash, env, player, seed, args.max_steps)
            except Restart:
                seed += 1
            except Switch as s:
                player.close()
                player = s.player
    except Quit:
        if args.screenshot:
            dash.save(args.screenshot)
    finally:
        player.close()
        dash.audio.close()
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
