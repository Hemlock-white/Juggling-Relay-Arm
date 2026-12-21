"""Stage 2 task: the script picks the ball up and lands it in the cup; opening the fingers early or late hardly matters.

No images, so no GPU needed. Needs the robot models: bash juggling/get_assets.sh
"""

from __future__ import annotations

import re

import numpy as np
import pytest

pytest.importorskip("mujoco")
from juggling.config import DEFAULT, JOINT_SPEED_LIMIT, MENAGERIE_DIR, REPO_ROOT

if not MENAGERIE_DIR.is_dir():
    pytest.skip("robot models missing; run juggling/get_assets.sh", allow_module_level=True)

from juggling.toss_env import TossEnv, failure_type
from juggling.toss_expert import TossExpert


@pytest.fixture(scope="module")
def env() -> TossEnv:
    return TossEnv(render=False)


def play(env: TossEnv, expert: TossExpert, seed: int, release_shift: float = 0.0) -> dict:
    env.reset(seed)
    expert.reset()
    expert.release_at += release_shift
    done, info, fastest = False, {}, 0.0
    while not done:
        _, done, info = env.step(expert.action())
        fastest = max(fastest, float((np.abs(env.data.qvel[env.ids.right_v]) / np.array(JOINT_SPEED_LIMIT)).max()))
    return {**info, "fastest": fastest}


def test_script_lands_the_ball_in_the_cup_within_the_joint_speed_limits(env: TossEnv) -> None:
    expert = TossExpert(env)
    results = [play(env, expert, seed) for seed in range(9900, 9912)]
    assert all(r["success"] and r["in_cup"] for r in results)
    assert max(r["fastest"] for r in results) < 1.0


@pytest.mark.parametrize("shift", (-0.02, 0.02))
def test_release_may_be_one_control_step_early_or_late(env: TossEnv, shift: float) -> None:
    expert = TossExpert(env, practice=0)
    for seed in (9920, 9921, 9922):
        assert play(env, expert, seed, shift)["success"]


def test_ball_always_rests_where_the_script_expects_it(env: TossEnv) -> None:
    for x in DEFAULT.toss.ball_x:
        env.reset(0, ball_x=x)
        start = env.data.xpos[env.ids.ball_body].copy()
        for _ in range(25):
            env.step(np.r_[env.home, 1.0])
        assert np.linalg.norm(env.data.xpos[env.ids.ball_body] - start) < 0.002


def test_doing_nothing_fails(env: TossEnv) -> None:
    env.reset(1)
    done, info = False, {}
    while not done:
        _, done, info = env.step(np.r_[env.home, 1.0])
    assert not info["success"] and failure_type(env) == "failed pick"


def test_group_spec_matches_the_task_ranges() -> None:
    text = (REPO_ROOT / "my_specs" / "juggling_toss" / "object_pose.ttl").read_text()
    numbers = [float(v) for v in re.findall(r"cp:area[XY]M(?:in|ax) (-?[\d.]+)", text)]
    t = DEFAULT.toss
    ball, cup = numbers[:4], numbers[4:]
    assert np.allclose(ball[:2], [t.box_centre[0] + x for x in t.ball_x])
    assert np.allclose(cup, [t.target_centre[0] - t.target_range, t.target_centre[0] + t.target_range, t.target_centre[1] - t.target_range, t.target_centre[1] + t.target_range])
