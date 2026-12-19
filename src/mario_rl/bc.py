"""Behaviour cloning: train the PPO actor on Jev's logged (vector, action) pairs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from mario_rl.env import MarioEnv
from mario_rl.train import ACTOR, build_model


def load_logs(logs: Path) -> dict[tuple[str, int], list[dict]]:
    """Step lines grouped by episode (file, seed); end lines skipped."""
    episodes: dict[tuple[str, int], list[dict]] = {}
    for path in sorted(Path(logs).glob("*.jsonl")):
        text = path.read_text()
        for line in text[: text.rfind("\n") + 1].splitlines():  # a live log may end mid-line
            row = json.loads(line)
            if "end" not in row:
                episodes.setdefault((path.name, row["seed"]), []).append(row)
    return episodes


def tensors(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    obs = torch.tensor(np.array([r["vector"] for r in rows], dtype=np.float32))
    return obs, torch.tensor([r["action"] for r in rows])


def train_bc(model: PPO, logs: Path, epochs: int = 30, batch: int = 256) -> float:
    """Maximize the actor's log-prob of Jev's actions; returns held-out accuracy."""
    episodes = load_logs(logs)
    if not episodes:
        raise ValueError(f"no Jev logs in {logs}")
    keys = sorted(episodes)
    held = set(keys[9::10]) or {keys[-1]}  # 90/10 by episode, never by line
    train_obs, train_act = tensors([r for k in keys if k not in held for r in episodes[k]])
    held_obs, held_act = tensors([r for k in held for r in episodes[k]])
    policy = model.policy
    actor = [p for name in ACTOR for p in policy.get_submodule(name).parameters()]
    optimizer = torch.optim.Adam(actor, lr=1e-3)
    accuracy = 0.0
    for epoch in range(1, epochs + 1):
        policy.set_training_mode(True)
        order = torch.randperm(len(train_act))
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            _, log_prob, _ = policy.evaluate_actions(train_obs[idx], train_act[idx])
            loss = -log_prob.mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        policy.set_training_mode(False)
        with torch.no_grad():
            predicted = policy.get_distribution(held_obs).get_actions(deterministic=True)
        accuracy = (predicted == held_act).float().mean().item()
        if epoch % 5 == 0 or epoch == epochs:
            print(f"epoch {epoch}  loss {np.mean(losses):.4f}  held-out acc {accuracy:.3f}")
    return accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, default=Path("artifacts/jev"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/bc.zip"))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if not load_logs(args.logs):
        sys.exit(f"error: no Jev logs in {args.logs}")
    env = MarioEnv()  # only for the spaces
    model = build_model(env)
    train_bc(model, args.logs, args.epochs)
    env.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
