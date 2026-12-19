from mario_rl.reward import GAMMA, reward


def discounted(decisions: int, end_x: int, failed: bool, cleared: bool, start_x: int = 40) -> float:
    """Return from the first decision of a run that gains ground evenly, then ends."""
    per_step = (end_x - start_x) / decisions
    rewards = [reward(round(per_step), False, False) for _ in range(decisions - 1)]
    rewards.append(reward(round(per_step), failed, cleared))
    return sum(r * GAMMA**t for t, r in enumerate(rewards))


def test_outcome_table():
    clear_fast = discounted(280, 3161, failed=False, cleared=True)
    clear_slow = discounted(330, 3161, failed=False, cleared=True)
    death_late = discounted(260, 3000, failed=True, cleared=False)
    death_early = discounted(60, 700, failed=True, cleared=False)
    assert clear_fast > clear_slow > death_late > death_early


def test_x_glitch():
    assert reward(-300, False, False) == reward(0, False, False)
    assert reward(3000, False, False) - reward(0, False, False) == 6.4
