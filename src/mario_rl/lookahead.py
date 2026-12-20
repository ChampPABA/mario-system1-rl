"""Simulate run vs jump from an emulator snapshot: facts for the decision-maker, not timing math."""

from typing import Any

from mario_rl.env import ACTIONS, make_env

HORIZON = 32  # frames per rollout
X_PAGE, X_ON_PAGE = 0x6D, 0x86
Y_PAGE, Y_ON_PAGE = 0xB5, 0xCE  # Mario's vertical page (1 = on screen, 2 = below) and y
# measured at the first pit: Mario stands at y 176 and passes 192 ~15 frames before the death
# flag; at 192 a jump can still climb out, past it none does
PIT_Y = 192
PROBES = {"run": ACTIONS.index("right+B"), "jump": ACTIONS.index("right+A+B")}


class Lookahead:
    """Owns a separate simulator, so the real env's wrapper bookkeeping is never touched."""

    def __init__(self, stage: str = "1-1") -> None:
        self._sim = make_env(stage)
        self._sim.reset()

    def probe(self, snapshot: Any) -> dict[str, dict[str, Any]]:
        """`snapshot` = real `env.unwrapped.dump_state()`; returns plain JSON types."""
        return {name: self._rollout(snapshot, action) for name, action in PROBES.items()}

    def _rollout(self, snapshot: Any, action: int) -> dict[str, Any]:
        self._sim.unwrapped.load_state(snapshot)  # also clears done, so a prior death is fine
        ram = self._sim.unwrapped.ram
        start = int(ram[X_PAGE]) * 256 + int(ram[X_ON_PAGE])  # same formula as info["x_pos"]
        x, safe = start, True
        for _ in range(HORIZON):
            _, _, terminated, truncated, info = self._sim.step(action)
            x = int(info["x_pos"])
            # measured: death, is_dying and terminated fire on the same frame; is_dead and life lag
            if info["death"] or (int(ram[Y_PAGE]) - 1) * 256 + int(ram[Y_ON_PAGE]) > PIT_Y:
                safe = False
                break
            if terminated or truncated:
                break
        return {"safe": safe, "progress_px": x - start}

    def close(self) -> None:
        self._sim.close()
