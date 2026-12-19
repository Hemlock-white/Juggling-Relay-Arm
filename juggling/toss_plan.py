"""Plan one toss of the right arm: pick up the ball, wind up, swing, let go, stop.

The trick that makes the release forgiving: around the release the hand itself moves like a falling ball
(``falling_window``). As long as that lasts, the ball keeps the same flight whether the fingers open a little early or
a little late.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .config import DEFAULT, G, JOINT_SPEED_LIMIT, Config
from .scene import Indices

SPEED = np.array(JOINT_SPEED_LIMIT)
GRAVITY = np.array([0.0, 0.0, -G])


class TossArm:
    """Kinematics of the right arm. The tool point is the middle between the finger pads."""

    def __init__(self, model: mujoco.MjModel):
        self.model, self.ids, self.data = model, Indices(model), mujoco.MjData(model)
        self.site = model.site("toss_tcp").id
        self.lo, self.hi = self.ids.right_range.T
        self._jp, self._jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))

    def pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.ids.right_q] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.pose(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        return self._jp[:, self.ids.right_v].copy(), self._jr[:, self.ids.right_v].copy()

    def grasp(self, point: np.ndarray, q0: np.ndarray, posture: np.ndarray | None = None, iterations: int = 200) -> np.ndarray | None:
        """Joint angles with the tool at ``point``, fingers pointing down and opening along x."""
        q, posture = np.array(q0, float), q0 if posture is None else posture
        for _ in range(iterations):
            p, r = self.pose(q)
            side = 1.0 if r[0, 1] >= 0 else -1.0
            tilt = np.cross(r[:, 2], [0.0, 0.0, -1.0])
            yaw = np.cross(r[:, 1], [side, 0.0, 0.0])[2]
            error = np.concatenate([point - p, 0.3 * tilt[:2], [0.3 * yaw]])
            if np.linalg.norm(error) < 2e-4:
                return q
            jp, jr = self.jacobian(q)
            jac = np.vstack([jp, 0.3 * jr])
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-5 * np.eye(6))
            step = pinv @ error + (np.eye(7) - pinv @ jac) @ (0.05 * (posture - q))
            q = np.clip(q + np.clip(step, -0.25, 0.25), self.lo + 0.03, self.hi - 0.03)
        return None

    def joint_rates(self, q: np.ndarray, velocity: np.ndarray, near: np.ndarray) -> np.ndarray:
        """Joint speeds that move the tool at ``velocity`` and differ least from ``near`` (as a share of the limits)."""
        jp, _ = self.jacobian(q)
        w = SPEED**2
        return near + w * (jp.T @ np.linalg.solve((jp * w) @ jp.T, velocity - jp @ near))


class Quintic:
    """Joint motion between two states (position, speed, acceleration)."""

    def __init__(self, duration: float, start, end):
        t = duration
        p0, v0, a0 = (np.asarray(x, float) for x in start)
        p1, v1, a1 = (np.asarray(x, float) for x in end)
        dp, dv, da = p1 - p0 - v0 * t - a0 * t * t / 2, v1 - v0 - a0 * t, a1 - a0
        self.duration = duration
        self.c = [p0, v0, a0 / 2, 10 * dp / t**3 - 4 * dv / t**2 + da / (2 * t), -15 * dp / t**4 + 7 * dv / t**3 - da / t**2, 6 * dp / t**5 - 3 * dv / t**4 + da / (2 * t**3)]

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t, c = min(max(t, 0.0), self.duration), self.c
        position = sum(c[k] * t**k for k in range(6))
        speed = sum(k * c[k] * t ** (k - 1) for k in range(1, 6))
        return position, speed, sum(k * (k - 1) * c[k] * t ** (k - 2) for k in range(2, 6))


class Table:
    """Joint motion stored at every ``dt``."""

    def __init__(self, q: np.ndarray, dt: float):
        self.q, self.dt, self.duration = q, dt, (len(q) - 1) * dt
        self.v = np.gradient(q, dt, axis=0, edge_order=2)
        self.a = np.gradient(self.v, dt, axis=0, edge_order=2)

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = min(max(t / self.dt, 0.0), len(self.q) - 1.000001)
        k = int(x)
        f = x - k
        return tuple((1 - f) * a[k] + f * a[k + 1] for a in (self.q, self.v, self.a))


def release_velocity(release: np.ndarray, target: np.ndarray, flight_time: float) -> np.ndarray:
    return (np.asarray(target) - release) / flight_time - GRAVITY * flight_time / 2


def falling_window(arm: TossArm, q: np.ndarray, rates: np.ndarray, velocity: np.ndarray, before: float, after: float, dt: float = 0.002) -> Table:
    """The tool passes ``arm.pose(q)`` with ``velocity`` and follows the ball's free flight before and after that."""
    origin = arm.pose(q)[0]
    path = {0: np.array(q, float)}
    for sign, length in ((1, after), (-1, before)):
        now, near = np.array(q, float), np.array(rates, float)
        for k in range(1, round(length / dt) + 1):
            middle = sign * (k - 0.5) * dt
            near = arm.joint_rates(now, velocity + GRAVITY * middle, near)
            now = now + sign * dt * near
            t = sign * k * dt
            error = origin + velocity * t + GRAVITY * t * t / 2 - arm.pose(now)[0]
            now = now + arm.joint_rates(now, error, np.zeros(7))
            path[sign * k] = now
    return Table(np.array([path[k] for k in sorted(path)]), dt)


@dataclass
class Motion:
    """Segments played one after the other, each with a name and whether the fingers are open."""

    segments: list[tuple[str, object, bool]]

    def __post_init__(self):
        self.starts = np.cumsum([0.0] + [s.duration for _, s, _ in self.segments])

    @property
    def duration(self) -> float:
        return float(self.starts[-1])

    def start_of(self, name: str) -> float:
        return float(self.starts[[n for n, _, _ in self.segments].index(name)])

    def __call__(self, t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k = min(max(int(np.searchsorted(self.starts, t, side="right")) - 1, 0), len(self.segments) - 1)
        return self.segments[k][1](t - self.starts[k])


def _still(q: np.ndarray, duration: float) -> Quintic:
    rest = (q, np.zeros(7), np.zeros(7))
    return Quintic(duration, rest, rest)


def swing(arm: TossArm, cfg: Config, q_release: np.ndarray, rates: np.ndarray, velocity: np.ndarray) -> tuple[Quintic, Table, Quintic]:
    """Speed up, fall with the ball, brake."""
    p = cfg.toss_plan
    window = falling_window(arm, q_release, rates, velocity, p.window_before, p.window_after)
    zero = np.zeros(7)
    q0, v0, a0 = window(0.0)
    q1, v1, a1 = window(window.duration)
    speed_up = Quintic(p.speed_up, (q0 - 0.5 * p.speed_up * v0, zero, zero), (q0, v0, a0))
    brake = Quintic(p.brake, (q1, v1, a1), (q1 + 0.5 * p.brake * v1, zero, zero))
    return speed_up, window, brake


WINDUP_PASS = 0.3
"""Continuous pick-up: the arm passes the wind-up pose already moving into the swing, at this share of the joint speeds
it has when the swing reaches the release."""
KEEP_WINDUP_POSE = True
"""Pass the same wind-up pose as the toss with stops (True), or one moved back so that the swing's average speed stays
as it was (False)."""


def plan_toss(arm: TossArm, start: np.ndarray, ball: np.ndarray, target: np.ndarray, cfg: Config = DEFAULT, via: np.ndarray | None = None,
              grasp_from: np.ndarray | None = None, through_via: bool = False, continuous: bool = False) -> Motion:
    """``target`` is where the ball should cross the target height. ``via``: a pose to pass through on the way to the ball.
    ``grasp_from``: the pose the grasp search starts from (default ``start``). ``through_via``: do not stop at ``via``
    but pass it already moving on towards the ball (a policy that re-plans after every step can stall where the arm
    stops). ``continuous`` (relay v2 round 3): the pick-up is one motion. The arm passes the pose above the ball already
    moving down, comes to rest only at the ball while the fingers close (the finger joints move, so the policy sees the
    pause and its end), lifts straight up without stopping and passes the wind-up pose already moving into the swing.
    Without it, the arm also stops above the ball, at the top of the lift and at the wind-up pose."""
    p = cfg.toss_plan
    q_release, nominal_rates = np.array(p.q_release), np.array(p.release_rates)
    velocity = release_velocity(arm.pose(q_release)[0], target, p.flight_time)
    rates = arm.joint_rates(q_release, velocity, nominal_rates)
    speed_up, window, brake = swing(arm, cfg, q_release, rates, velocity)
    seed = start if grasp_from is None else grasp_from
    q_grasp = arm.grasp(ball, seed)
    q_above = arm.grasp(ball + [0, 0, p.approach_height], seed)
    if q_grasp is None or q_above is None:
        raise RuntimeError(f"The toss arm cannot reach the ball at {np.round(ball, 3)}")
    rest = lambda q: (q, np.zeros(7), np.zeros(7))  # noqa: E731
    if continuous:
        down = (q_grasp - q_above) / p.lower  # the average speed of the descent, kept while passing above the ball
        lift = p.lower if p.lift is None else p.lift
        q0, v0, a0 = window(0.0)
        v_pass = WINDUP_PASS * v0
        q_pass = q0 - 0.5 * p.speed_up * (v0 + (0 if KEEP_WINDUP_POSE else v_pass))
        above_down, above_up = (q_above, down, np.zeros(7)), (q_above, (q_above - q_grasp) / lift, np.zeros(7))
        if via is None:
            approach = [("approach", Quintic(p.approach, rest(start), above_down), True)]
        else:
            leave = p.approach / 2 if p.leave is None else p.leave
            at_via = (via, (q_above - via) / (p.approach - leave), np.zeros(7)) if through_via else rest(via)
            approach = [("leave", Quintic(leave, rest(start), at_via), True), ("approach", Quintic(p.approach - leave, at_via, above_down), True)]
        return Motion([
            *approach,
            ("lower", Quintic(p.lower, above_down, rest(q_grasp)), True),
            ("close", _still(q_grasp, p.close), False),
            ("lift", Quintic(lift, rest(q_grasp), above_up), False),
            ("wind up", Quintic(p.wind_up, above_up, (q_pass, v_pass, np.zeros(7))), False),
            ("swing", Quintic(p.speed_up, (q_pass, v_pass, np.zeros(7)), (q0, v0, a0)), False),
            ("release", window, True),
            ("brake", brake, True),
        ])
    q_windup = speed_up(0.0)[0]
    if via is None:
        approach = [("approach", Quintic(p.approach, rest(start), rest(q_above)), True)]
    else:
        # Through the via pose at the average speed of the second part, or stopping there.
        leave = p.approach / 2 if p.leave is None else p.leave
        at_via = (via, (q_above - via) / (p.approach - leave), np.zeros(7)) if through_via else rest(via)
        approach = [("leave", Quintic(leave, rest(start), at_via), True), ("approach", Quintic(p.approach - leave, at_via, rest(q_above)), True)]
    return Motion([
        *approach,
        ("lower", Quintic(p.lower, rest(q_above), rest(q_grasp)), True),
        ("close", _still(q_grasp, p.close), False),
        ("lift", Quintic(p.lower, rest(q_grasp), rest(q_above)), False),
        ("wind up", Quintic(p.wind_up, rest(q_above), rest(q_windup)), False),
        ("swing", speed_up, False),
        ("release", window, True),
        ("brake", brake, True),
    ])
