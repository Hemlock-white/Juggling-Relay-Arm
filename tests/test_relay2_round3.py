"""Relay v2 round 3: the continuous pick-up, the joint speed margin and the pick area (kinematics, one reset)."""

import numpy as np
import pytest

pytest.importorskip("mujoco")
from juggling.config import MENAGERIE_DIR

if not MENAGERIE_DIR.is_dir():
    pytest.skip("robot models missing; run juggling/get_assets.sh", allow_module_level=True)

from juggling.config import JOINT_SPEED_LIMIT
from juggling.relay2_env import PICK_CELLS, REST_AREA, RELAY2, RelayEnv2, pick_spot, resting_pose2
from juggling.relay_env import relay_plan_config
from juggling.toss_env import _toss_model
from juggling.toss_plan import TossArm, plan_toss


@pytest.fixture(scope="module")
def planner():
    model, _ = _toss_model(RELAY2, "relay2")
    arm, cfg = TossArm(model), relay_plan_config(RELAY2)
    start, ready, target = resting_pose2(RELAY2), np.array(RELAY2.toss_plan.q_ready), np.array(RELAY2.toss.target_centre)
    return lambda ball, continuous=True: plan_toss(arm, start, ball, target, cfg, via=ready, grasp_from=ready, through_via=True, continuous=continuous)


def corners():
    (x0, x1), (y0, y1) = REST_AREA
    return [pick_spot(RELAY2) + [x, y, 0] for x in (x0, x1) for y in (y0, y1)]


def test_rests_only_while_the_fingers_close(planner):
    for ball in corners():
        motion = planner(ball)
        close = motion.start_of("close"), motion.start_of("lift")
        for t in np.arange(0.02, motion.duration - 0.02, 0.002):
            if close[0] - 0.02 <= t <= close[1] + 0.1:  # the lift starts gently from the ball
                continue
            assert np.abs(motion(t)[1]).max() > 0.01, f"the arm stops at t = {t:.3f} s"


def test_old_pick_up_stops_more(planner):
    motion = planner(corners()[0], continuous=False)
    for name in ("lower", "wind up"):  # it stops above the ball and at the wind-up pose
        assert np.abs(motion(motion.start_of(name) + 1e-4)[1]).max() < 0.01


def test_joint_speeds_within_95_percent(planner):
    limit = np.array(JOINT_SPEED_LIMIT)
    for ball in corners():
        motion = planner(ball)
        share = max(np.abs(motion(t)[1] / limit).max() for t in np.arange(0, motion.duration, 0.002))
        assert share <= 0.95, f"{share:.3f} of the joint speed limit for a ball at {np.round(ball, 3)}"


def test_ball_starts_in_its_cell():
    env = RelayEnv2(render=False)
    (x0, x1), (y0, y1) = REST_AREA
    wx, wy = (x1 - x0) / PICK_CELLS, (y1 - y0) / PICK_CELLS
    for cell in range(PICK_CELLS**2):
        env.reset(100 + cell, ball_cell=cell)
        x, y = env.data.xpos[env.ids.ball_body][:2] - pick_spot(env.cfg)[:2]
        assert x0 + wx * (cell % 3) - 1e-3 <= x <= x0 + wx * (cell % 3 + 1) + 1e-3
        assert y0 + wy * (cell // 3) - 1e-3 <= y <= y0 + wy * (cell // 3 + 1) + 1e-3
        assert env.picks[0]["cycle"] == 0
