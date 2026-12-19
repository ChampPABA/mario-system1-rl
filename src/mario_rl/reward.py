"""Speedrun reward per 4-frame decision, ~1 per step so PPO needs no reward normalizing."""

GAMMA = 0.99
MAX_PROGRESS = 6.4  # one decision at full run is ~12 px = 1.2; anything above is a glitched x jump
TIME = -0.1
END_PENALTY = -100.0  # death or stall
FLAG_BONUS = 500.0  # at +100 a death near the flag outscored a slow clear under discount


def reward(new_ground_px: int, failed: bool, cleared: bool) -> float:
    """new_ground_px: how far the best x moved this decision (never negative in the env)."""
    progress = min(max(new_ground_px, 0) / 10, MAX_PROGRESS)
    return progress + TIME + (END_PENALTY if failed else 0.0) + (FLAG_BONUS if cleared else 0.0)
