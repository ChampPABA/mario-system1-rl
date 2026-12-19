"""One RAM parser, two views: a JSON state for Jev and a numeric vector for the student."""

from typing import Any

import numpy as np

PLAYER_X_SPEED = 0x57  # signed, 1/16 px per frame (48 = full run)
PLAYER_Y_SPEED = 0x9F  # signed, negative = rising
PLAYER_FLOAT = 0x1D  # 0 ground, 1 jump, 2 fall
PLAYER_SCREEN_Y = 0x3B8  # fallback when info lacks y_pixel
ENEMY_ACTIVE = 0x0F  # + slot 0..4
ENEMY_TYPE = 0x16
ENEMY_STATE = 0x1E  # observed: 0 walking, 1 dropping off a ledge, 4 stomped
GOOMBA, STOMPED = 0x06, 0x04  # a stomped Koopa (type 0x00) is a shell: kept, still kickable
ENEMY_X_PAGE = 0x6E
ENEMY_X = 0x87
ENEMY_Y = 0xCF
ENEMY_X_SPEED = 0x58  # signed, 1/16 px per frame
TILE_MAP = 0x0500  # 2 pages of 13 rows x 16 cols, nonzero = solid

ENEMY_SLOTS = 5
MAX_ENEMIES = 3
ENEMY_KINDS = {0x05: "hammer_bro", GOOMBA: "goomba", 0x07: "bloober", 0x0E: "cheep"}
GROUND_ROW = 11  # rows 11-12 are the ground; Mario standing on it is in row 10
LOOKAHEAD = 8  # tiles; the buffer holds little beyond the right screen edge
POWERUPS = ("small", "tall", "fireball")
VECTOR_SIZE = 172


def _signed(byte: int) -> int:
    return int(byte) - 256 if byte > 127 else int(byte)


def _solid(ram: np.ndarray, col: int, row: int) -> bool:
    page = (col // 16) % 2
    return bool(ram[TILE_MAP + page * 13 * 16 + row * 16 + col % 16])


def _terrain(ram: np.ndarray, x: int, y: int, airborne: bool) -> dict[str, int | None]:
    # feet row: y 176 = row 10 on the ground, 144 = row 8 on a pipe; airborne: measure from ground
    feet = GROUND_ROW - 1 if airborne else y // 16 - 1
    here = x // 16
    obstacle = gap = None
    for ahead in range(1, LOOKAHEAD + 1):
        col = here + ahead
        if obstacle is None and _solid(ram, col, feet):
            height = 0
            while height <= feet and _solid(ram, col, feet - height):
                height += 1
            obstacle = (ahead, height)
        is_gap = not any(_solid(ram, col, row) for row in range(feet + 1, 13))
        if gap is None and is_gap:
            gap = (ahead, 1)
        elif gap is not None and is_gap and gap[0] + gap[1] == ahead:
            gap = (gap[0], gap[1] + 1)
    return {
        "obstacle_distance": obstacle and obstacle[0],
        "obstacle_height": obstacle[1] if obstacle else 0,
        "gap_distance": gap and gap[0],
        "gap_width": gap[1] if gap else 0,
    }


def parse(ram: np.ndarray, info: dict[str, Any]) -> dict[str, Any]:
    """Pure snapshot of one frame; every value is a plain JSON type."""
    x = int(info["x_pos"])
    y = int(info.get("y_pixel", ram[PLAYER_SCREEN_Y]))
    airborne = bool(ram[PLAYER_FLOAT])
    enemies = [
        {
            "dx": int(ram[ENEMY_X_PAGE + i]) * 256 + int(ram[ENEMY_X + i]) - x,
            "dy": int(ram[ENEMY_Y + i]) - y,
            "kind": ENEMY_KINDS.get(int(ram[ENEMY_TYPE + i]), "enemy"),
            "x_speed": _signed(ram[ENEMY_X_SPEED + i]),
        }
        for i in range(ENEMY_SLOTS)
        if ram[ENEMY_ACTIVE + i]
        and (ram[ENEMY_TYPE + i], ram[ENEMY_STATE + i]) != (GOOMBA, STOMPED)
    ]
    enemies.sort(key=lambda e: abs(e["dx"]))
    return {
        "player": {
            "x": x,
            "y": y,
            "x_speed": _signed(ram[PLAYER_X_SPEED]),
            "y_speed": _signed(ram[PLAYER_Y_SPEED]),
            "airborne": airborne,
            "powerup": str(info["status"]),
        },
        "enemies": enemies[:MAX_ENEMIES],
        "terrain": _terrain(ram, x, y, airborne),
        "episode": {"time": int(info["time"])},
    }


def to_vector(state: dict[str, Any], ram: np.ndarray) -> np.ndarray:
    """Student input in [-1, 1], no lookahead; the env sets state["previous_action"].

    Layout (172): player 10, previous action one-hot 7, 3 enemies x (present, dx, dy, x_speed),
    solid grid 13 rows x 11 cols (Mario's tile column -2..+8), row-major.
    """
    p = state["player"]
    vec = np.zeros(VECTOR_SIZE, dtype=np.float32)
    vec[:3] = p["x_speed"] / 48, p["y_speed"] / 8, p["y"] / 240
    if ram[PLAYER_FLOAT] < 3:  # 3 = flagpole slide: no one-hot bit
        vec[3 + ram[PLAYER_FLOAT]] = 1.0
    vec[6 + POWERUPS.index(p["powerup"])] = 1.0
    vec[9] = state["episode"]["time"] / 400
    vec[10 + state["previous_action"]] = 1.0
    for i, e in enumerate(state["enemies"]):
        vec[17 + 4 * i : 21 + 4 * i] = 1.0, e["dx"] / 256, e["dy"] / 256, e["x_speed"] / 16
    here = p["x"] // 16
    vec[29:] = [_solid(ram, col, row) for row in range(13) for col in range(here - 2, here + 9)]
    return np.clip(vec, -1.0, 1.0)
