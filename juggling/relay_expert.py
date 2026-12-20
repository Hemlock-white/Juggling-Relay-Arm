"""Scripted relay: the Stage 2 toss, a catch that follows the ball, and a tip back into the box.

The catch reacts like the Stage 1 script: it uses where the ball was 80 ms ago (the oldest image the policy sees) and
keeps re-planning a smooth move to where that ball will cross the cup's height.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .config import G
from .expert import SERVO_LAG
from .relay_env import RelayEnv, relay_plan_config
from .expert import _min_jerk
from .toss_plan import SPEED, Quintic, Table, TossArm, plan_toss


class RelayExpert:
    GRASP_FROM_READY = False
    """Stage 3 finds the grasp from the arm's current pose."""
    THROUGH_READY = False
    """Stage 3 stops at the ready pose on the way to the ball."""
    CONTINUOUS = False
    """Stage 3 picks the ball up with moves that start and end at rest (``plan_toss(continuous=...)``)."""

    def __init__(self, env: RelayEnv, practice: int = 2, catch: bool = True):
        self.env, self.practice, self.catch = env, practice, catch
        self.arm, self.cfg = TossArm(env.model), relay_plan_config(env.cfg)
        self.stiffness = env.model.actuator_gainprm[env.ids.right_u, 0]
        self._a, self._t = np.zeros(env.model.nv), np.zeros(env.model.nv)
        self._twin = type(env)(env.cfg, render=False) if practice else None

    def reset(self) -> None:
        env = self.env
        self.history: list[tuple[np.ndarray, np.ndarray]] = []
        self.left_q = env.data.ctrl[env.ids.left_u].copy()
        self._start_cycle()

    # ---- Toss --------------------------------------------------------------

    def _start_cycle(self, aim: np.ndarray | None = None) -> None:
        env = self.env
        self.cycle, self.t0 = env.cycles, env.time
        start, ball = env.data.ctrl[env.ids.right_u].copy(), env.data.xpos[env.ids.ball_body].copy()
        if aim is None:
            aim = env.target.copy()
            for _ in range(self.practice):
                miss = self._rehearse(aim)
                if miss is None or np.linalg.norm(miss) < 0.003:
                    break
                aim[:2] -= miss
        # Out of the resting pose through the ready pose above the box, clear of the cup.
        ready = np.array(self.cfg.toss_plan.q_ready)
        self.motion = plan_toss(self.arm, start, ball, aim, self.cfg, via=ready, grasp_from=ready if self.GRASP_FROM_READY else None,
                                through_via=self.THROUGH_READY, continuous=self.CONTINUOUS)
        self.release_at = self.motion.start_of("release") + self.cfg.toss_plan.window_before
        self.cup_ref = None
        self.return_motion = None
        self.return_t0 = None

    def _rehearse(self, aim: np.ndarray) -> np.ndarray | None:
        twin = self._twin
        twin.copy_from(self.env)
        rehearsal = type(self)(twin, practice=0, catch=False)
        rehearsal.history, rehearsal.left_q = [], self.left_q.copy()
        rehearsal._start_cycle(aim)
        while twin.landing is None and twin.failure is None and twin.time - self.env.time < 8:
            twin.step(rehearsal.action())
        return None if twin.landing is None else (twin.landing - twin.target)[:2]

    def _toss_action(self) -> tuple[np.ndarray, float]:
        env = self.env
        t = env.time - self.t0
        q, v, a = self.motion(t + env.cfg.sim.control_dt)
        self.arm.pose(q)
        mujoco.mj_comPos(env.model, self.arm.data)
        mujoco.mj_crb(env.model, self.arm.data)
        self._a[env.ids.right_v] = a
        mujoco.mj_mulM(env.model, self.arm.data, self._t, self._a)
        opening = t < self.motion.start_of("close") - 1e-9 or t >= self.release_at - 1e-9
        return q + SERVO_LAG * v + self._t[env.ids.right_v] / self.stiffness, 1.0 if opening else 0.0

    # ---- Catch and return ----------------------------------------------------

    def _catch_action(self) -> np.ndarray:
        env, cfg = self.env, self.env.cfg
        dt, ik = cfg.sim.control_dt, env.cup_ik
        delay = cfg.expert.reaction_steps
        if self.cup_ref is None:
            self.cup_ref = [ik.cup_pose(self.left_q)[0], np.zeros(3), np.zeros(3)]
        if env.phase == "flying" and self.catch and len(self.history) > delay:
            seen, speed = self.history[-1 - delay]
            height = env.target[2]
            if seen[2] > height:
                lead = delay * dt
                position, velocity = seen + speed * lead + np.array([0, 0, -G * lead * lead / 2]), speed + np.array([0, 0, -G * lead])
                remaining = (velocity[2] + np.sqrt(max(velocity[2] ** 2 + 2 * G * (position[2] - height), 0.0))) / G
                goal = np.array([*(position[:2] + velocity[:2] * remaining), height])
                time_left = max(remaining - cfg.expert.settle, 2 * dt)
                plan = Quintic(time_left, self.cup_ref, (goal, np.zeros(3), np.zeros(3)))
                self.cup_ref = list(plan(dt))
        position, velocity, _ = self.cup_ref
        q = ik.solve(position, self.left_q, iterations=15)
        self.left_q = q
        return q + SERVO_LAG * ik.joint_velocity(q, velocity)

    def _straight(self, q: np.ndarray, goal: np.ndarray, duration: float, dt: float = 0.01) -> Table:
        """Move the upright cup along a straight line, so that it keeps clear of the resting toss arm. With
        ``relay.plan_speed`` (relay v3 rounds 1-3), the move is stretched until no joint needs more than that share of its
        speed limit."""
        ik = self.env.cup_ik
        start, path = ik.cup_pose(q)[0], [q]
        for k in range(1, round(duration / dt) + 1):
            s, _ = _min_jerk(k * dt / duration)
            path.append(ik.solve(start + s * (goal - start), path[-1], iterations=30))
        table = Table(np.array(path), dt)
        share = self.env.cfg.relay.plan_speed
        if share is not None and len(path) > 1:
            needed = float((np.abs(np.diff(table.q, axis=0)) / dt / SPEED).max())
            if needed > share:
                return self._straight(q, goal, round(duration * needed / share + 0.05, 2), dt)
        return table

    def _plan_return(self) -> None:
        env, r = self.env, self.env.cfg.relay
        rest = lambda q: (q, np.zeros(7), np.zeros(7))  # noqa: E731
        go = self._straight(env.data.ctrl[env.ids.left_u].copy(), np.array(r.tip_point), r.move)
        above = go.q[-1]
        tipped = above + np.r_[np.zeros(6), r.tip_angle]
        back = self._straight(above, env.target, r.move)
        self.return_motion = [
            go, Quintic(r.tip, rest(above), rest(tipped)), Quintic(r.pour, rest(tipped), rest(tipped)), Quintic(r.tip, rest(tipped), rest(above)), back,
        ]
        self.waiting = back.q[-1]
        self.return_t0 = env.time

    @property
    def returned(self) -> bool:
        """The cup is back at its waiting point."""
        if self.return_motion is None:
            return False
        return self.env.time - self.return_t0 >= sum(s.duration for s in self.return_motion)

    def _return_action(self) -> np.ndarray:
        t = self.env.time - self.return_t0 + self.env.cfg.sim.control_dt
        for segment in self.return_motion:
            if t <= segment.duration:
                q, v, _ = segment(t)
                return q + SERVO_LAG * v
            t -= segment.duration
        return self.waiting.copy()

    # ---- Both arms -----------------------------------------------------------

    def action(self) -> np.ndarray:
        env = self.env
        d, i = env.data, env.ids
        self.history.append((d.xpos[i.ball_body].copy(), d.qvel[i.ball_v : i.ball_v + 3].copy()))
        if env.cycles != self.cycle and self.returned:
            self._start_cycle()  # the toss arm waits until the cup has left the box
        right, grip = self._toss_action()
        # Start back as soon as the ball is in the cup: a still pause here leaves a policy unable to tell when to move.
        if env.phase in ("flying", "caught") and env.in_cup_steps >= 3 and self.return_motion is None and env.cycles == self.cycle:
            self._plan_return()
        if self.return_motion is not None:
            left = self._return_action()
            self.left_q = self.waiting.copy()
        else:
            left = self._catch_action()
        return np.r_[left, right, grip]
