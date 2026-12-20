"""Evaluate a trained PPO/BC model (sampled actions) or summarize Jev's collected logs."""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from mario_rl.env import MarioEnv, check_stage


def _summary(ends: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(ends)
    cleared = [e for e in ends if e["cleared"]]
    died = sum(bool(e["died"]) for e in ends)
    flag = [e["frames"] for e in cleared]
    nxt = [e["frames_to_next_stage"] for e in cleared if e.get("frames_to_next_stage") is not None]
    return {
        "episodes": n,
        "clear_rate": len(cleared) / n,
        "death_rate": died / n,
        "stall_rate": (n - len(cleared) - died) / n,
        "mean_x": statistics.fmean(e["x"] for e in ends),
        "median_frames_to_flag": statistics.median(flag) if flag else None,
        "mean_frames_to_flag": statistics.fmean(flag) if flag else None,
        "median_frames_to_next_stage": statistics.median(nxt) if nxt else None,
    }


def evaluate(model: Any, episodes: int, seed: int, stage: str = "1-1") -> dict[str, Any]:
    env = MarioEnv(stage)
    ends = []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=False)
            obs, _, done, truncated, info = env.step(int(action))
            done = done or truncated
        after = env.frames_to_next_stage() if info["cleared"] else None
        info["frames_to_next_stage"] = None if after is None else info["frames"] + after
        ends.append(info)
    env.close()
    return _summary(ends)


def summarize_jev_logs(directory: Path) -> dict[str, Any]:
    ends = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip() and "end" in (row := json.loads(line)):
                ends.append(row["end"])
    if not ends:
        raise ValueError(f"no episodes in {directory}")
    return _summary(ends) | {"total_tokens": sum(e["tokens"] for e in ends)}


def _report(result: dict[str, Any]) -> str:
    return "\n".join(f"{k:28} {v:.3f}" if isinstance(v, float) else f"{k:28} {v}"
                     for k, v in result.items())  # fmt: skip


def load_model(path: Path) -> Any:
    from stable_baselines3 import PPO

    model = PPO.load(path, device="cpu")
    size = MarioEnv().observation_space.shape
    if model.observation_space.shape != size:
        raise ValueError(f"model observation shape {model.observation_space.shape} != env {size}")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--jev-logs", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stage", default="1-1", metavar="W-S", help="1-1 .. 8-4")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    check_stage(args.stage)
    try:
        if args.jev_logs:
            result = summarize_jev_logs(args.jev_logs)
        elif args.model:
            result = evaluate(load_model(args.model), args.episodes, args.seed, args.stage)
        else:
            parser.error("give --model or --jev-logs")
    except Exception as e:  # trust boundary: bad path, bad zip, wrong shape -> one line
        print(f"error: {e}".splitlines()[0], file=sys.stderr)
        sys.exit(1)
    print(_report(result))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
