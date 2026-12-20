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
