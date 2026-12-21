"""End-to-end scheduling, and faults that must not count as a successful return."""

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from juggling.relay3_env import ROUND3, TWO_BALL, classes
from juggling.twoball import TwoBallEnv


@pytest.fixture(scope="module")
def env():
    return TwoBallEnv(render=False)


def test_variant_and_start(env):
    Env, _ = classes("v3twoball")
    assert Env is TwoBallEnv
    assert TWO_BALL.toss == ROUND3.toss
    assert TWO_BALL.relay.speed_limit == ROUND3.relay.speed_limit == 1
    assert TWO_BALL.relay.plan_speed == ROUND3.relay.plan_speed == 0.95
    for seed in range(9920, 9930):
        env.reset(seed)
        a, b = env.balls
        assert 0.44 <= a.pos[0] < b.pos[0] <= 0.56 and b.pos[0] - a.pos[0] > 0.09
        assert np.allclose([a.pos[1], b.pos[1]], env.box_low[1] + env.cfg.ball.radius)
        assert not np.allclose(env.model.geom_rgba[a.geom], env.model.geom_rgba[b.geom])


def test_push_ignores_only_the_released_ball_and_hand(env):
    env.reset(9930)
    m = env.model
    a, b = env.balls
    hand = next(g for g in env.hand_geoms if m.geom_contype[g])

    def collides(g, h):
        return m.geom_contype[g] & m.geom_conaffinity[h] or m.geom_contype[h] & m.geom_conaffinity[g]

    env._fingers_solid(False)
    assert not collides(a.geom, hand)
    assert collides(b.geom, hand) and collides(a.geom, b.geom)
    assert collides(a.geom, m.geom("cup_bottom").id)
    env.reset(9931)
    assert collides(a.geom, hand)


@pytest.mark.parametrize("gust", [0.0, 0.08])
def test_overlap_in_both_directions(env, gust):
    env.reset(9932, gust=gust)
    expert = classes("v3twoball")[1](env)
    expert.reset()
    while env.cycles < 1 or "flight" not in env.log[-1]:
        _, done, _ = env.step(expert.action())
        assert not done, env.failure
    assert [t["ball"] for t in env.log] == ["A", "B", "A"]
    for previous, t in zip(env.log, env.log[1:]):
        assert t["overlap"] and t["other_phase"] == "returning"
        assert t["overlap_s"] > 0 and t["release"] < previous["wall"] < previous["end"]
        assert t["ready"] < t["release"] + t["flight"]
        assert t["other_speed"] > 0.02 and t["other_in_play_s"] > 0
    assert not env.contacts and env.peaks[0].max() <= 1 and env.peaks[1].max() <= 0.95


def test_ball_collision_and_reset(env):
    env.reset(9933)
    a, b = env.balls
    q = env.model.joint("ball_b_joint").qposadr[0]
    env.data.qpos[q] = a.pos[0] + 0.039
    mujoco.mj_forward(env.model, env.data)
    env._track_ball()
    assert a.failure == b.failure == "ball-ball collision"
    env.reset(9933)
    assert not env.contacts and not env.failure and not env.log


@pytest.mark.parametrize("x,reason", [(0.7, "ball left the box"), (1.5, "ball off the table")])
def test_inactive_ball_is_monitored(env, x, reason):
    env.reset(9934)
    env.data.qpos[env.model.joint("ball_b_joint").qposadr[0]] = x
    mujoco.mj_forward(env.model, env.data)
    env._track_cycle()
    assert env.balls[1].failure == reason and not env.balls[0].failure


def test_timeout_before_goal():
    cfg = replace(TWO_BALL, relay=replace(TWO_BALL.relay, time_limit=0.02))
    env = TwoBallEnv(cfg, render=False)
    env.reset(9935)
    _, done, info = env.step(np.r_[env.cup_waiting, env.home, 1])
    assert info["balls"]["B"]["failure"] == "time limit"
    assert done and all(b.failure == "time limit" for b in env.balls)


def test_failed_pick_is_charged_to_active_ball(env):
    env.reset(9936)
    env.time = 5.1
    env._track_cycle()
    assert env.balls[0].failure == "failed pick" and not env.balls[1].failure


def test_missed_catch(env):
    env.reset(9937, first_push=np.array([0.08, -0.08]))
    expert = classes("v3twoball")[1](env, catch=False)
    expert.reset()
    while env.time < 7:
        _, done, _ = env.step(expert.action())
        if done:
            break
    assert env.balls[0].failure == "missed catch" and not env.balls[1].failure


def test_settling_does_not_count_as_overlap(env):
    env.reset(9938)
    a, b = env.balls
    b.phase = "returning"
    b.throw = {"wall": env.time, "entered": 0}
    b.vel[1] = -0.1
    env._release(a)
    assert not a.throw["overlap"]


def test_other_ball_hitting_the_arm_is_not_a_grasp(env):
    env.reset(9939)
    m, d = env.model, env.data
    finger = next(g for g in env.hand_geoms if m.geom_contype[g] and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    q = m.joint("ball_b_joint").qposadr[0]
    d.qpos[q : q + 3] = d.geom_xpos[finger]
    mujoco.mj_forward(m, d)
    env._track_ball()
    assert env.balls[1].failure == "ball-arm collision"
    assert env.contacts and not env.balls[0].failure
