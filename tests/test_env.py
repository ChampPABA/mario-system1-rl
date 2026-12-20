from mario_rl.env import MarioEnv

RIGHT_B, RIGHT_A_B, NOOP = 3, 4, 0
PLAYER_STATE = 0x1D  # 0 = on the ground


def play(env: MarioEnv, action: int, max_steps: int = 400):
    """Hold one action until the episode ends; return (last reward, last info)."""
    for _ in range(max_steps):
        _, r, done, _, info = env.step(action)
        if done:
            return r, info
    raise AssertionError("episode did not end")


def test_jump_twice():
    env = MarioEnv()
    env.reset(options={"noop": 0})
    takeoffs, was_grounded = 0, True
    for _ in range(60):
        _, _, done, _, _ = env.step(RIGHT_A_B)
        if done:
            break
        grounded = env.ram[PLAYER_STATE] == 0
        takeoffs += was_grounded and not grounded
        was_grounded = grounded
    assert takeoffs >= 2


def test_goomba_death():
    env = MarioEnv()
    env.reset(options={"noop": 0})
    r, info = play(env, RIGHT_B)
    assert info["died"] and not info["stalled"] and not info["cleared"]
    assert r < -90


def test_stall():
    env = MarioEnv()
    env.reset(options={"noop": 0})
    for _ in range(300):
        _, r, done, _, info = env.step(NOOP)
        if done:
            break
    assert done and info["stalled"] and not info["died"]
    assert r < -90
    assert 600 <= info["frames"] <= 604


def test_seeded_start():
    env = MarioEnv()
    noops = []
    for seed in range(20):
        env.reset(seed=seed)
        first = env.noop
        env.reset(seed=seed)
        assert env.noop == first
        noops.append(first)
    assert len(set(noops)) >= 3
    assert all(0 <= n <= 30 for n in noops)


def test_step_keeps_its_frames():
    env = MarioEnv()
    env.reset(options={"noop": 0})
    env.step(NOOP)
    assert len(env.screens) == 4
    assert all(s.shape == (240, 256, 3) for s in env.screens)


def test_stage():
    env = MarioEnv("1-2")
    env.reset(options={"noop": 0})
    assert env.ram[0x075F] == 0 and env.ram[0x075C] == 1
    default = MarioEnv()
    assert env.observation_space.shape == default.observation_space.shape
    default.reset(options={"noop": 0})
    assert default.ram[0x075C] == 0
