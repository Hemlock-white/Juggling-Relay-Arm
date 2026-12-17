"""Scripted toss: plan the motion, follow it, and correct the aim by practising in a private copy of the simulation."""

from __future__ import annotations

import mujoco
import numpy as np

from .expert import SERVO_LAG
from .toss_env import TossEnv
from .toss_plan import TossArm, plan_toss


class TossExpert:
    def __init__(self, env: TossEnv, practice: int = 3):
        self.env, self.arm, self.practice = env, TossArm(env.model), practice
        self.stiffness = env.model.actuator_gainprm[env.ids.right_u, 0]
        self._acceleration, self._torque = np.zeros(env.model.nv), np.zeros(env.model.nv)
        self._twin = TossEnv(env.cfg, render=False) if practice else None

    def reset(self, aim: np.ndarray | None = None) -> None:
        env = self.env
        start = env.data.ctrl[env.ids.right_u].copy()
        ball = env.ball_rest()
        if aim is None:
            aim = env.target.copy()
            for _ in range(self.practice):
                error = self._try(aim)
                if error is None or np.linalg.norm(error) < 0.003:
                    break
                aim[:2] -= error[:2]
        self.aim = aim
        self.motion = plan_toss(self.arm, start, ball, aim, env.cfg)
        self.release_at = self.motion.start_of("release") + env.cfg.toss_plan.window_before

    def _try(self, aim: np.ndarray) -> np.ndarray | None:
        """Throw at ``aim`` in the twin simulation; returns how far the ball lands from the real target."""
        twin = self._twin
        twin.reset(self.env.seed, self.env.ball_x, self.env.target)
        rehearsal = TossExpert(twin, practice=0)
        rehearsal.reset(aim)
        done = False
        while not done and twin.landing is None:
            _, done, _ = twin.step(rehearsal.action())
        return None if twin.landing is None else twin.landing - self.env.target

    def action(self) -> np.ndarray:
        env = self.env
        t = env.steps * env.cfg.sim.control_dt
        # The target is held for one control step; aim for its middle, and lead by the servo lag and the arm's inertia.
        q, v, a = self.motion(t + env.cfg.sim.control_dt / 2)
        self.arm.pose(q)
        mujoco.mj_comPos(env.model, self.arm.data)
        mujoco.mj_crb(env.model, self.arm.data)
        self._acceleration[env.ids.right_v] = a
        mujoco.mj_mulM(env.model, self.arm.data, self._torque, self._acceleration)
        torque = self._torque[env.ids.right_v]
        opening = t < self.motion.start_of("close") - 1e-9 or t >= self.release_at - 1e-9
        return np.r_[q + SERVO_LAG * v + torque / self.stiffness, 1.0 if opening else 0.0]
