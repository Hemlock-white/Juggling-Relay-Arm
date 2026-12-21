"""Relay v3: the longer box keeps Stage 3's low end, and only the throw and the box differ from Stage 3."""

import mujoco
import numpy as np

from juggling.config import DEFAULT
from juggling.relay3_env import RELAY3
from juggling.scene import build_spec


def box_extents(cfg) -> dict[str, np.ndarray]:
    m = build_spec(cfg, "relay").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = {}
    for g in range(m.ngeom):
        name = m.geom(g).name
        if name.startswith("box_"):
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
            world = d.geom_xpos[g] + corners @ d.geom_xmat[g].reshape(3, 3).T
            out[name] = np.array([world.min(0), world.max(0)])
    return out


def test_low_end_unchanged():
    old, new = box_extents(DEFAULT), box_extents(RELAY3)
    # The low wall is the same wall: same place, same height.
    assert np.allclose(old["box_low"], new["box_low"], atol=1e-4)
    # The ball rests where it did, and the box is 30 cm long with walls on all four sides.
    assert RELAY3.toss.box_centre[1] - RELAY3.toss.box_inner[1] / 2 == DEFAULT.toss.box_centre[1] - DEFAULT.toss.box_inner[1] / 2
    assert abs(new["box_high"][0, 1] - 0.0) < 1e-6
    assert {"box_low", "box_high", "box_left", "box_right", "box_floor"} <= new.keys()
    # The side walls are at least as high as Stage 3's everywhere along the old box.
    assert new["box_left"][1, 2] >= old["box_left"][1, 2] - 1e-4


def test_only_throw_and_box_change():
    assert RELAY3.camera == DEFAULT.camera and RELAY3.ball == DEFAULT.ball and RELAY3.cup == DEFAULT.cup
    assert RELAY3.toss.ball_x == DEFAULT.toss.ball_x and RELAY3.toss.target_centre == DEFAULT.toss.target_centre
    assert RELAY3.relay.gust == DEFAULT.relay.gust and RELAY3.relay.pass_through == DEFAULT.relay.pass_through
    # The pick-up's timing stays Stage 3's: from the ready pose to the ball, lowering, closing, lifting.
    p, q = RELAY3.toss_plan, DEFAULT.toss_plan
    assert abs((RELAY3.relay.approach - p.leave) - DEFAULT.relay.approach / 2) < 1e-9
    assert (p.lower, p.close, p.approach_height, p.lift) == (q.lower, q.close, q.approach_height, q.lift)


def _differences(a, b, prefix="") -> set[str]:
    """Names of the config fields that differ between two configs (dataclasses, recursively)."""
    from dataclasses import fields, is_dataclass

    out = set()
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if is_dataclass(x):
            out |= _differences(x, y, f"{prefix}{f.name}.")
        elif x != y:
            out.add(prefix + f.name)
    return out


def test_rounds_change_one_thing_each():
    from juggling.relay3_env import ROUND1, ROUND2, ROUND3, ROUND3B

    # Round 1: the speed limits (the limiter, the script planning within them, slower tip and leave).
    assert _differences(DEFAULT, ROUND1) == {"relay.speed_limit", "relay.plan_speed", "relay.tip", "relay.approach", "toss_plan.leave"}
    # Round 2: the bigger throw only.
    assert {d.split(".")[0] for d in _differences(ROUND1, ROUND2)} == {"toss_plan", "relay"}
    assert _differences(ROUND1, ROUND2) & {f"relay.{k}" for k in ("speed_limit", "plan_speed", "tip", "tip_point")} == set()
    # Round 3: the longer box and where the cup tips into it.
    assert _differences(ROUND2, ROUND3) == {"toss.box_centre", "toss.box_inner", "toss.box_wall_above_floor", "relay.tip_point"}
    assert _differences(ROUND1, ROUND3B) == {"toss.box_centre", "toss.box_inner", "toss.box_wall_above_floor", "relay.tip_point"}
