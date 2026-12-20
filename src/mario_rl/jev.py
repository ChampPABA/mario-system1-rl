"""Teacher: TypeSafe System 1 (Jev) reads the JSON state and picks the next button combo."""

from dataclasses import dataclass
from typing import Any

import typesafe_sdk

from mario_rl.env import ACTIONS

INSTRUCTIONS = (
    "You control Mario in Super Mario Bros World {stage}. Goal: reach the end of the stage at the "
    "far right (the flag, or the exit pipe Mario walks into, as at the end of 1-2) without dying. "
    "Pick the button combo to hold next; it is held for 8 frames.\n"
    "State fields: player.x is the level position in px; player.x_speed is in 1/16 px per frame "
    "(48 = full run, negative = moving left); player.y_speed < 0 means rising; player.airborne "
    "is true while jumping or falling. enemies are the nearest ones, dx/dy in px relative to Mario "
    "(positive dx = ahead, positive dy = below Mario). terrain distances are in tiles ahead: "
    "obstacle_distance (a wall or pipe, obstacle_height tiles tall) and gap_distance (a pit, "
    "gap_width tiles wide); null = none within 8 tiles. episode.time is the level timer.\n"
    "lookahead.run / lookahead.jump: simulated in the real game engine from this exact moment, "
    "holding that button combo for the next 32 frames: safe = Mario survives, progress_px = "
    "distance gained. Prefer an action whose simulation is safe; when run is unsafe and jump is "
    "safe, jump now. When both are safe, prefer the one with more progress_px. run progress_px "
    "near 0 means Mario is blocked by a wall or pipe: jump (right+A+B).\n"
    "A new jump needs A released first: holding A while landing does not jump again."
)  # format with stage=
MODEL = "jev-latest"
CRITERIA = {
    "NOOP": "Press nothing: stand still or coast, falling straight down if airborne.",
    "right": "Walk right.",
    "right+A": "Walk right and jump, or keep holding jump for a higher arc.",
    "right+B": "Run right at full speed (B held).",
    "right+A+B": "Run right and jump: the long, fast jump for gaps, pipes and enemies.",
    "A": "Jump straight up, or keep holding jump, without moving sideways.",
    "left": "Walk left, or brake while moving right.",
}
assert CRITERIA.keys() == set(ACTIONS)


@dataclass(frozen=True, slots=True)
class Decision:
    action: int
    probabilities: tuple[float, ...]
    usage: dict[str, Any]


class JevPolicy:
    def __init__(self, client: Any = None, stage: str = "1-1") -> None:
        self._client = client or typesafe_sdk.TypeSafeClient()
        self._question = typesafe_sdk.Choice(
            instructions=INSTRUCTIONS.format(stage=stage), criteria=CRITERIA
        )

    def choose(self, state: dict[str, Any]) -> Decision:
        response = self._client.system_one(
            state=state, questions={"next_action": self._question}, model=MODEL
        )
        answer = response.answers["next_action"]
        if answer.choice not in ACTIONS:
            raise ValueError(f"Jev chose unknown action {answer.choice!r}")
        return Decision(
            action=ACTIONS.index(answer.choice),
            probabilities=tuple(answer.probabilities.get(name, 0.0) for name in ACTIONS),
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "model": response.model,
            },
        )
