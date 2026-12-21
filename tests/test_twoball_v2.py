"""The in-place pour must keep the pickup and the throw, and cannot bypass the catch."""

import mujoco
import numpy as np
import pytest

from juggling.relay3_env import TWO_BALL, TWO_BALL_V2, classes


@pytest.fixture(scope="module")
def env():
    return classes("v3twoball2")[0](render=False)


def test_original_pickup_and_throw(env):
    old = classes("v3twoball")[0](render=False)
    old.reset(9940)
    env.reset(9940)
    assert TWO_BALL_V2.toss_plan == TWO_BALL.toss_plan
    assert env.cfg.relay.speed_limit == 1 and env.cfg.relay.plan_speed == 0.95
    assert env.cfg.toss.ball_x == TWO_BALL.toss.ball_x
    np.testing.assert_allclose(env.box_low, old.box_low)
    for b in env.balls:
        np.testing.assert_allclose(env.starts[b.name], old.starts[b.name])
    for name in ("box_low", "box_floor", "box_left", "box_right"):
        np.testing.assert_allclose(env.model.geom(name).size, old.model.geom(name).size)
        np.testing.assert_allclose(env.data.geom(name).xpos, old.data.geom(name).xpos)
        np.testing.assert_allclose(env.data.geom(name).xmat, old.data.geom(name).xmat)


def test_extension_matches_original_plane_and_covers_catches(env):
    env.reset(9941)
    t, m, d = env.cfg.toss, env.model, env.data
    assert t.box_inner[0] == TWO_BALL.toss.box_inner[0]
    assert t.box_slope == TWO_BALL.toss.box_slope
    # Bounds rounded outwards from the pushed v1 entry positions, including the ball radius.
    for y in (0.206, 0.372):
        assert t.box_x(y) - t.box_inner[0] / 2 <= 0.569 - env.cfg.ball.radius
        assert t.box_x(y) + t.box_inner[0] / 2 >= 0.730 + env.cfg.ball.radius
    assert d.geom("box_high").xpos[1] - t.box_wall / 2 >= 0.372 + env.cfg.ball.radius
    slab = d.geom("box_floor")
    normal = slab.xmat.reshape(3, 3)[:, 2]
    for k in (0, 1):
        name = f"box_floor_extension_{k}"
        mesh = m.mesh(m.geom(name).dataid[0])
        verts = m.mesh_vert[mesh.vertadr[0] : mesh.vertadr[0] + mesh.vertnum[0]]
        world = verts @ d.geom(name).xmat.reshape(3, 3).T + d.geom(name).xpos
        heights = (world - slab.xpos) @ normal
        np.testing.assert_allclose(np.sort(heights)[-4:], m.geom("box_floor").size[2], atol=1e-7)


def test_in_place_pour_and_repick(env):
    env.reset(20001, gust=0.08)
    expert = classes("v3twoball2")[1](env)
    expert.reset()
    while env.cycles < 1 or "flight" not in env.log[-1]:
        _, done, _ = env.step(expert.action())
        assert not done, env.failure
    assert [t["ball"] for t in env.log] == ["A", "B", "A"]
    for prev, t in zip(env.log, env.log[1:]):
        assert prev["caught"] < prev["tip"] < prev["exit_time"] < prev["impact_time"]
        assert np.linalg.norm(prev["exit_rim"] - env.target) < 0.001
        assert prev["impact_time"] < t["release"] < prev["wall"] < prev["end"]
        assert t["overlap"] and t["other_phase"] == "returning" and t["overlap_s"] > 0
        assert t["release"] < prev["due"] < t["entered"]
        assert 0.44 <= prev["stop"][0] <= 0.56
        assert 0 < prev["rebound"] < env.cfg.toss.box_wall_above_floor
    assert env.log[0]["end"] <= env.log[2]["pick_start"]
    assert not env.contacts and env.peaks[0].max() <= 1 and env.peaks[1].max() <= 0.95


def test_miss_into_tray_is_still_a_miss(env):
    env.reset(9942, first_push=np.array([0.05, -0.08]))
    expert = classes("v3twoball2")[1](env, catch=False)
    expert.reset()
    while env.time < 7:
        _, done, _ = env.step(expert.action())
        if done:
            break
    a, b = env.balls
    assert a.failure == "missed catch" and not b.failure
    assert a.cycles == 0 and "caught" not in a.throw
    # The height guard ends the episode early. Follow the same free flight to its
    # first floor contact to check the case where the tray would recover the miss.
    for _ in range(round(0.5 / env.cfg.sim.timestep)):
        mujoco.mj_step(env.model, env.data)
        if any(a.geom in c.geom and env.floor_geoms.intersection(c.geom) for c in env.data.contact):
            break
    else:
        pytest.fail("miss did not land in the tray")
    env.failure = a.failure = None
    env._track_ball()
    assert a.failure == "missed catch" and a.cycles == 0
