"""Stage 1 task: throws land where planned, the script catches, a still cup does not. No images, so no GPU needed.

Needs the robot models: bash juggling/get_assets.sh
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
from juggling.config import DEFAULT, DEMO_SEEDS, EVALUATION_SEEDS, FULL_RANGE, JOINT_SPEED_LIMIT, MENAGERIE_DIR, NARROW_RANGE, SELECTION_SEEDS

if not MENAGERIE_DIR.is_dir():
    pytest.skip("robot models missing; run juggling/get_assets.sh", allow_module_level=True)

from juggling.coverage import cell_of
from juggling.env import CatchEnv
from juggling.expert import CatchExpert
from juggling.throws import sample_throw


@pytest.fixture(scope="module")
def env() -> CatchEnv:
    return CatchEnv(render=False)


def play(env: CatchEnv, seed: int, controller: str, throw_range=FULL_RANGE) -> tuple[bool, float]:
    env.reset(seed, throw_range)
    expert = CatchExpert(env)
    expert.reset()
    done, info, fastest = False, {}, 0.0
    while not done:
        _, done, info = env.step(expert.action() if controller == "expert" else env.home)
        speed = np.abs(env.data.qvel[env.ids.left_v]) / np.array(JOINT_SPEED_LIMIT)
        fastest = max(fastest, float(speed.max()))
    return info["success"], fastest


def test_planned_throw_crosses_the_catch_plane_at_the_landing_point() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        throw = sample_throw(rng, FULL_RANGE, DEFAULT.catch)
        assert np.allclose(throw.position(throw.flight_time), throw.landing, atol=1e-9)
        assert throw.landing[2] == DEFAULT.catch.centre[2]


def test_simulated_ball_follows_the_plan(env: CatchEnv) -> None:
    env.reset(3)
    low = env.home + np.array([1.2, 0, 0, 0, 0, 0, 0])  # swing the arm away so that nothing touches the ball
    while env.time < env.throw.wait + 0.9 * env.throw.flight_time:
        env.step(low)
    expected = env.throw.position(env.time - env.throw.wait)
    assert np.linalg.norm(env.data.xpos[env.ids.ball_body] - expected) < 0.01


def test_script_catches_within_the_joint_speed_limits(env: CatchEnv) -> None:
    results = [play(env, seed, "expert") for seed in range(9900, 9930)]
    assert all(success for success, _ in results)
    assert max(speed for _, speed in results) < 1.0


def test_still_cup_misses_most_throws(env: CatchEnv) -> None:
    caught = sum(play(env, seed, "still")[0] for seed in range(9900, 9930))
    assert caught < 15


def test_same_seed_gives_the_same_episode(env: CatchEnv) -> None:
    runs = []
    for _ in range(2):
        env.reset(42)
        for _ in range(30):
            env.step(env.home)
        runs.append((env.throw_vector.copy(), env.light.copy(), env.data.qpos.copy()))
    for a, b in zip(*runs):
        assert np.array_equal(a, b)


def test_narrow_throws_fill_a_single_cell() -> None:
    rng = np.random.default_rng(1)
    centre = np.asarray(DEFAULT.catch.centre)
    cells = set()
    for _ in range(200):
        throw = sample_throw(rng, NARROW_RANGE, DEFAULT.catch)
        cells.add(cell_of([*(throw.landing - centre)[:2], throw.flight_time]))
    assert len(cells) == 1


def test_seed_sets_do_not_overlap() -> None:
    assert not set(DEMO_SEEDS) & set(SELECTION_SEEDS) and not set(DEMO_SEEDS) & set(EVALUATION_SEEDS)
    assert not set(SELECTION_SEEDS) & set(EVALUATION_SEEDS)
