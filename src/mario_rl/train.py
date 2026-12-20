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


class Progress(BaseCallback):
    """Checkpoints, rolling episode stats and periodic eval with best.zip."""

    def __init__(self, out: Path, save_every: int, eval_every: int, stage: str = "1-1") -> None:
        super().__init__()
        self.stage = stage
        self.out, self.save_every, self.eval_every = out, save_every, eval_every
        self.next_save, self.next_eval = save_every, eval_every
        self.episodes: deque[dict] = deque(maxlen=100)
        self.best: tuple[float, float] | None = None
        self.start = time.monotonic()

    def _on_step(self) -> bool:
        for done, info in zip(self.locals["dones"], self.locals["infos"], strict=True):
            if done:
                self.episodes.append(info)
        if any(self.locals["dones"]):
            for key in ("cleared", "died", "stalled"):
                rate = np.mean([bool(e.get(key)) for e in self.episodes])
                self.logger.record(f"episodes/{key}_rate", rate)
            frames = [e["frames"] for e in self.episodes if e.get("cleared")]
            if frames:
                self.logger.record("episodes/cleared_frames", np.mean(frames))
        if self.num_timesteps >= self.next_save:
            self.next_save += self.save_every
            checkpoint(self.model, self.out)
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.eval_every
            self.evaluate()
        return True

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
        print(
            f"eval {self.num_timesteps}  clear {clear:.2f}  median frames {median}  "
            f"{minutes:.1f} min{'  best' if best else ''}",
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
