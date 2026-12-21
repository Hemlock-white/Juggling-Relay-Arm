"""Scripted catch: predict where the ball lands, move the cup there, let the ball drop in.

The script knows the true flight of the ball. The learned policy does not.
"""

from __future__ import annotations

import numpy as np

from .env import CatchEnv
from .kinematics import CupIK

SERVO_LAG = 0.1
"""The arm's position controller follows its target with about this delay (kv / kp of the actuators)."""


def _min_jerk(s: float) -> tuple[float, float]:
    """Progress 0..1 and its derivative of a smooth point-to-point move."""
    s = min(max(s, 0.0), 1.0)
    return s**3 * (10 - 15 * s + 6 * s * s), 30 * s * s * (1 - s) ** 2


class CatchExpert:
    def __init__(self, env: CatchEnv):
        self.env, self.ik = env, CupIK(env.model)
        self.ik.posture = env.home

    def reset(self) -> None:
        env, cfg = self.env, self.env.cfg
        self.hold_q = env.data.ctrl[env.ids.left_u].copy()
        self.q_ref = env.data.qpos[env.ids.left_q].copy()
        self.start = env.cup_position
        self.goal = np.array([*env.throw.landing[:2], cfg.catch.centre[2]])
        # The release falls inside a control step; the script may move from the first step it could have seen it.
        release_step = int(np.ceil(env.throw.wait / cfg.sim.control_dt - 1e-9))
        self.move_start = (release_step + cfg.expert.reaction_steps) * cfg.sim.control_dt
        arrival = env.throw.wait + env.throw.flight_time
        distance = float(np.linalg.norm(self.goal - self.start))
        slowest = arrival - cfg.expert.settle - self.move_start
        fastest = 1.875 * distance / cfg.expert.max_speed  # peak speed of a min-jerk move is 1.875 x the average
        self.duration = max(slowest, fastest, 0.1)

    def action(self) -> np.ndarray:
        env = self.env
        t = env.steps * env.cfg.sim.control_dt
        if t < self.move_start - 1e-9:
            return self.hold_q.copy()
        # Aim for the end of this control step, and lead by the servo lag so that the arm is where the plan says.
        s, ds = _min_jerk((t + env.cfg.sim.control_dt - self.move_start) / self.duration)
        position = self.start + s * (self.goal - self.start)
        velocity = ds / self.duration * (self.goal - self.start)
        self.q_ref = self.ik.solve(position, self.q_ref, iterations=15)
        return self.q_ref + SERVO_LAG * self.ik.joint_velocity(self.q_ref, velocity)
