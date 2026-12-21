"""Stage 3 task: the scripted relay keeps going, its catch matters when a gust pushes the ball, and the arms never touch.

No images, so no GPU needed. Needs the robot models: bash juggling/get_assets.sh
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mujoco")
from juggling.config import MENAGERIE_DIR

if not MENAGERIE_DIR.is_dir():
    pytest.skip("robot models missing; run juggling/get_assets.sh", allow_module_level=True)

from juggling.relay_env import RelayEnv
from juggling.relay_expert import RelayExpert


@pytest.fixture(scope="module")
def env() -> RelayEnv:
    return RelayEnv(render=False)


def relay(env: RelayEnv, expert: RelayExpert, seed: int, gust: float, cycles: int = 3) -> tuple[int, int]:
    """(cycles completed, control steps in which the two arms touched)."""
    m = env.model
    side = {b: ("L" if m.body(b).name.startswith("left") or m.body(b).name == "cup" else "R" if m.body(b).name.startswith(("right", "toss")) else "") for b in range(m.nbody)}
    env.reset(seed, gust=gust)
    expert.reset()
    done, touching = False, 0
    while not done and env.cycles < cycles:
        _, done, _ = env.step(expert.action())
        touching += any({side[m.geom_bodyid[c.geom1]], side[m.geom_bodyid[c.geom2]]} == {"L", "R"} for c in env.data.contact[: env.data.ncon])
    return env.cycles, touching


def test_scripted_relay_completes_three_cycles_without_the_arms_touching(env: RelayEnv) -> None:
    expert = RelayExpert(env)
    for seed in (9950, 9951):
        assert relay(env, expert, seed, gust=0.0) == (3, 0)


def test_catch_follows_a_pushed_ball(env: RelayEnv) -> None:
    following, still = RelayExpert(env), RelayExpert(env, catch=False)
    seeds = range(9960, 9966)
    assert all(relay(env, following, s, gust=0.08, cycles=2)[0] == 2 for s in seeds)
    assert sum(relay(env, still, s, gust=0.08, cycles=2)[0] == 2 for s in seeds) < len(seeds)


def test_push_moves_the_landing_point_by_the_requested_amount(env: RelayEnv) -> None:
    expert = RelayExpert(env, catch=False)
    landings = {}
    for push in ((0.0, 0.0), (0.07, -0.07)):  # far enough from the still cup's rim to land without touching it
        env.reset(9970, gust=0.0, first_push=np.array(push))
        expert.reset()
        while env.landing is None and not env.failure:
            env.step(expert.action())
        landings[push] = env.landing[:2]
    assert np.allclose(landings[(0.07, -0.07)] - landings[(0.0, 0.0)], [0.07, -0.07], atol=0.003)
