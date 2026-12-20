"""PPO on wait-mode Mario (any stage, 1-1 by default), optionally starting from the BC actor."""

import argparse
import contextlib
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.utils import LinearSchedule
from stable_baselines3.common.vec_env import SubprocVecEnv

from mario_rl.env import MarioEnv, check_stage

ACTOR = ("mlp_extractor.policy_net", "action_net")


def build_model(env: Any, **ppo_kwargs: Any) -> PPO:
    """The one model both BC and PPO train; net_arch [256, 256] = separate actor and critic MLPs."""
    return PPO(
        "MlpPolicy",
        env,
        policy_kwargs={"net_arch": [256, 256]},
        learning_rate=LinearSchedule(3e-4, 3e-5, 1.0),
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        device="cpu",
        **ppo_kwargs,
    )


def load_actor(model: PPO, path: Path) -> None:
    """Copy only the actor from a saved zip; the critic stays fresh (BC never fit the reward)."""
    if not Path(path).is_file():
        raise ValueError(f"start checkpoint not found: {path}")
    _, saved, _ = load_from_zip_file(path, load_data=False, device="cpu")
    state = saved["policy"]
    for name in ACTOR:
        part = {k[len(name) + 1 :]: v for k, v in state.items() if k.startswith(name + ".")}
        try:
            model.policy.get_submodule(name).load_state_dict(part)
        except RuntimeError as e:
            raise ValueError(f"{path} does not fit this model ({name}): {e}".splitlines()[0]) from e


def checkpoint(model: PPO, out: Path) -> Path:
    path = out / f"ppo-{model.num_timesteps // 1000}k.zip"
    model.save(path)
    return path


def summary(episodes: Any) -> dict:
    """Rates and means over the finished episodes (info dicts incl. Monitor's `episode`)."""
    n = len(episodes)
    if n == 0:
        return {"episodes": 0}
    rate = lambda key: sum(bool(e.get(key)) for e in episodes) / n  # noqa: E731
    xs = [e["x"] for e in episodes]
    frames = [e["frames"] for e in episodes if e.get("cleared")]
    return {
        "episodes": n,
        "cleared": rate("cleared"),
        "died": rate("died"),
        "stalled": rate("stalled"),
        "x_mean": float(np.mean(xs)),
        "x_max": max(xs),
        "reward_mean": float(np.mean([e["episode"]["r"] for e in episodes])),
        "flag_frames": float(np.mean(frames)) if frames else None,
    }


def format_line(step: int, total_episodes: int, s: dict, minutes: float, sps: float) -> str:
    flag = "-" if s["flag_frames"] is None else f"{s['flag_frames']:.1f}"
    return (
        f"[step {step:>9,}] eps {total_episodes:>5} | "
        f"clear {s['cleared']:.1%}  death {s['died']:.1%}  stall {s['stalled']:.1%} | "
        f"x mean {s['x_mean']:.1f}  max {s['x_max']:.0f} | rew mean {s['reward_mean']:.1f} | "
        f"flag frames {flag} | {minutes:.1f} min  {sps:,.0f} sps"
    )


class Progress(BaseCallback):
    """Checkpoints, rolling episode stats and periodic eval with best.zip."""

    def __init__(self, out: Path, save_every: int, eval_every: int, stage: str = "1-1") -> None:
        super().__init__()
        self.stage = stage
        self.out, self.save_every, self.eval_every = out, save_every, eval_every
        self.next_save, self.next_eval = save_every, eval_every
        self.episodes: deque[dict] = deque(maxlen=100)
        self.total_episodes = 0
        self.best: tuple[float, float] | None = None
        self.start = time.monotonic()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                self.episodes.append(info)
                self.total_episodes += 1
        if any(self.locals["dones"]):
            s = summary(self.episodes)
            for key in ("cleared", "died", "stalled"):
                self.logger.record(f"episodes/{key}_rate", s[key])
            self.logger.record("episodes/x_mean", s["x_mean"])
            self.logger.record("episodes/reward_mean", s["reward_mean"])
            if s["flag_frames"] is not None:
                self.logger.record("episodes/cleared_frames", s["flag_frames"])
        if self.num_timesteps >= self.next_save:
            self.next_save += self.save_every
            checkpoint(self.model, self.out)
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self.evaluate()
        return True

    def _on_rollout_end(self) -> None:
        if not self.episodes:
            return
        elapsed = max(time.monotonic() - self.start, 1e-9)
        line = format_line(
            self.num_timesteps,
            self.total_episodes,
            summary(self.episodes),
            elapsed / 60,
            self.num_timesteps / elapsed,
        )
        print(line, flush=True)

    def evaluate(self) -> None:
        from mario_rl.evaluate import evaluate  # lazy: written by another module owner

        result = evaluate(self.model, 20, 1000, stage=self.stage)
        clear, median = result["clear_rate"], result["median_frames_to_flag"]
        minutes = (time.monotonic() - self.start) / 60
        self.logger.record("eval/clear_rate", clear)
        if median is not None:
            self.logger.record("eval/median_frames_to_flag", median)
        self.logger.record("eval/minutes", minutes)
        score = (clear, -(median if median is not None else float("inf")))
        best = self.best is None or score > self.best
        if best:
            self.best = score
            self.model.save(self.out / "best.zip")
        shown = "-" if median is None else f"{median:.0f} f"
        print(
            f"eval {self.num_timesteps:,}  clear {clear:.1%}  death {result['death_rate']:.1%}  "
            f"stall {result['stall_rate']:.1%}  median flag {shown}{'  best' if best else ''}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=100_000)
    parser.add_argument("--stage", default="1-1", metavar="W-S", help="1-1 .. 8-4")
    parser.add_argument("--out", type=Path, default=Path("checkpoints"))
    parser.add_argument("--logdir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    check_stage(args.stage)
    if args.start and not args.start.is_file():
        sys.exit(f"error: start checkpoint not found: {args.start}")
    args.out.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(
        MarioEnv,
        n_envs=args.envs,
        seed=0,
        vec_env_cls=SubprocVecEnv,
        env_kwargs={"stage": args.stage},
    )
    model = build_model(env, tensorboard_log=str(args.logdir))
    if args.start:
        try:
            load_actor(model, args.start)
        except ValueError as e:
            env.close()
            sys.exit(f"error: {e}")
    callback = Progress(args.out, args.save_every, args.eval_every, args.stage)
    try:
        model.learn(args.steps, callback=callback)
    except KeyboardInterrupt:
        print(f"interrupted, saved {checkpoint(model, args.out)}", flush=True)
    finally:
        with contextlib.suppress(Exception):  # subprocesses may already be gone after Ctrl+C
            env.close()


if __name__ == "__main__":
    main()
