"""Jev plays in wait mode; every step logs the student's vector next to Jev's action, for BC."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mario_rl.env import MarioEnv, check_stage
from mario_rl.jev import JevPolicy
from mario_rl.lookahead import Lookahead

STEPS_PER_DECISION = 2  # Jev decides every 8 frames = 2 env steps


def play_episode(env: MarioEnv, jev: Any, lookahead: Lookahead, seed: int, log: Any) -> dict:
    vector, _ = env.reset(seed=seed)
    tokens = steps = 0
    while True:
        state = {**env.state, "lookahead": lookahead.probe(env.snapshot())}
        decision = jev.choose(state)
        tokens += decision.usage["input_tokens"] + decision.usage["output_tokens"]
        for _ in range(STEPS_PER_DECISION):
            line = {"seed": seed, "frame": env.frames, "vector": vector.tolist()}
            log.write(json.dumps({**line, "action": decision.action}) + "\n")
            vector, _, terminated, truncated, info = env.step(decision.action)
            steps += 1
            if terminated or truncated:
                end = {"seed": seed, "cleared": info["cleared"], "died": info["died"]}
                end |= {"x": info["x"], "frames": info["frames"], "steps": steps, "tokens": tokens}
                after = env.frames_to_next_stage() if info["cleared"] else None
                end["frames_to_next_stage"] = None if after is None else info["frames"] + after
                log.write(json.dumps({"end": end}) + "\n")
                return end


def default_out(stage: str) -> Path:
    return Path("artifacts/jev" if stage == "1-1" else f"artifacts/jev-{stage}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", default="1-1", help="1-1 .. 8-4")
    parser.add_argument("--out", type=Path, default=None, help="default artifacts/jev[-<stage>]")
    args = parser.parse_args()
    check_stage(args.stage)
    args.out = args.out or default_out(args.stage)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"jev-{datetime.now(UTC):%Y%m%dT%H%M%S}.jsonl"
    env, jev, lookahead = MarioEnv(args.stage), JevPolicy(stage=args.stage), Lookahead(args.stage)
    with path.open("w") as log:
        for i in range(args.episodes):
            end = play_episode(env, jev, lookahead, args.seed + i, log)
            print(f"episode {i + 1}/{args.episodes}  {end}", flush=True)
    print(path)


if __name__ == "__main__":
    main()
