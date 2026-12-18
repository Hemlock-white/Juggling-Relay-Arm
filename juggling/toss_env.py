"""Stage 2 environment: the right arm picks the ball out of the box and throws it at the cup held by the left arm.

The policy sees the same kind of images as in Stage 1, the seven joint angles of the right arm and the finger opening.
It returns seven joint targets and one number for the gripper (above 0.5 = open).
"""

from __future__ import annotations

import math
from functools import lru_cache

import mujoco
import numpy as np

from .config import DEFAULT, LIGHT_INTENSITY, LIGHT_TEMPERATURE, Config
from .env import CAMERAS, CatchEnv, temperature_to_rgb
from .scene import Indices, build_spec

FINGER_OPEN = 0.04


@lru_cache(maxsize=4)
def _toss_model(cfg: Config, task: str = "toss") -> tuple[mujoco.MjModel, np.ndarray]:
    from .kinematics import find_home

    model = build_spec(cfg, task).compile()
    return model, find_home(model, np.asarray(cfg.toss.target_centre))


class TossEnv(CatchEnv):
    TASK = "toss"

    def __init__(self, cfg: Config = DEFAULT, render: bool = True):
        from collections import deque

        from .kinematics import CupIK

        self.cfg = cfg
        self.model, self.cup_home = _toss_model(cfg, self.TASK)
        self.data, self.ids = mujoco.MjData(self.model), Indices(self.model)
        self.render_images = render
        cam = cfg.camera
        self.renderer = mujoco.Renderer(self.model, cam.height, cam.width) if render else None
        self._frames = {c: deque(maxlen=max(cam.stack_steps) + 1) for c in self.CAMERAS}
        self.cup_ik = CupIK(self.model)
        self.cup_ik.posture = self.cup_home
        hand = {self.model.body(n).id for n in ("toss_hand", "toss_left_finger", "toss_right_finger")}
        self.hand_geoms = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in hand}
        self.home = np.array(cfg.toss_plan.q_ready)

    # ---- Episode ---------------------------------------------------------------

    def reset(self, seed: int, ball_x: float | None = None, target: np.ndarray | None = None) -> dict:
        rng = np.random.default_rng(seed)
        m, d, i, t = self.model, self.data, self.ids, self.cfg.toss
        self.seed, self.steps, self.time = seed, 0, 0.0
        sampled_x, offset = rng.uniform(*t.ball_x), rng.uniform(-t.target_range, t.target_range, 2)
        self.ball_x = sampled_x if ball_x is None else float(ball_x)
        self.target = np.array(t.target_centre) + [*offset, 0.0] if target is None else np.array(target, float)
        self.light = np.array([rng.uniform(*LIGHT_INTENSITY), rng.uniform(*LIGHT_TEMPERATURE)])
        noise = rng.uniform(-self.cfg.catch.joint_noise, self.cfg.catch.joint_noise, 7)
        m.light_diffuse[i.light] = self.light[0] * temperature_to_rgb(self.light[1])
        mujoco.mj_resetData(m, d)
        q_cup = self.cup_ik.solve(self.target, self.cup_home, iterations=200)
        d.qpos[i.left_q], d.ctrl[i.left_u] = q_cup, q_cup
        d.qpos[i.right_q], d.ctrl[i.right_u] = self.home + noise, self.home + noise
        d.qpos[i.finger_q], d.ctrl[i.grip_u] = FINGER_OPEN, FINGER_OPEN
        d.qpos[i.ball_q : i.ball_q + 7] = [*self.ball_rest(), 1, 0, 0, 0]
        mujoco.mj_forward(m, d)
        self.opening, self.grip_command = True, FINGER_OPEN
        self.lifted = self.in_cup = False
        self.in_cup_steps, self.release_time, self.landing, self.landing_time = 0, None, None, None
        self._previous_ball = d.xpos[i.ball_body].copy()
        for frames in self._frames.values():
            frames.clear()
        return self.observe()

    def ball_rest(self) -> np.ndarray:
        """Where the ball lies: against the low wall of the box."""
        t = self.cfg.toss
        return np.array([t.box_centre[0] + self.ball_x, t.box_centre[1] - t.box_inner[1] / 2 + self.cfg.ball.radius, 0.0301])

    def _move_fingers(self, opening: bool) -> None:
        """The fingers travel at the real hand's speed. Opening starts from where they are; closing presses harder
        until the grip force is reached."""
        d, t = self.data, self.cfg.toss
        if opening != self.opening:
            self.opening, self.grip_command = opening, float(d.qpos[self.ids.finger_q].mean())
        travel = t.finger_speed * self.model.opt.timestep
        self.grip_command = min(self.grip_command + travel, FINGER_OPEN) if opening else max(self.grip_command - travel, -FINGER_OPEN)
        d.ctrl[self.ids.grip_u] = self.grip_command

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        """Apply 7 joint targets and the gripper command for one control step. Like a real robot controller, the joints
        are led to the new target in small steps instead of one jump, which would overload the motors."""
        m, d, i, t = self.model, self.data, self.ids, self.cfg.toss
        before, goal, n = d.ctrl[i.right_u].copy(), np.clip(action[:7], i.right_range[:, 0], i.right_range[:, 1]), self.cfg.sim.substeps
        for k in range(1, n + 1):
            d.ctrl[i.right_u] = before + (goal - before) * k / n
            self._move_fingers(bool(action[7] > 0.5))
            mujoco.mj_step(m, d)
            self.time += m.opt.timestep
            self._track_ball()
        self.steps += 1
        self.in_cup_steps = self.in_cup_steps + 1 if self.ball_in_cup() else 0
        self.in_cup = self.in_cup or self.in_cup_steps * self.cfg.sim.control_dt >= 0.2
        ball = d.xpos[i.ball_body]
        landed = self.landing_time is not None and self.time - self.landing_time >= 0.3
        lost = self.release_time is not None and self.landing is None and ball[2] < t.target_centre[2] - 0.1 and self.time - self.release_time > 0.3
        done = bool(landed or lost or self.time >= t.time_limit)
        return self.observe(), done, {"success": self.landing_error <= t.tolerance, "in_cup": self.in_cup, "error": self.landing_error}

    @property
    def landing_error(self) -> float:
        """Distance from the target as the ball comes down through the target height."""
        return float("inf") if self.landing is None else float(np.linalg.norm(self.landing[:2] - self.target[:2]))

    def _held(self) -> bool:
        d, ball = self.data, self.ids.ball_geom
        return any(ball in (c.geom1, c.geom2) and (c.geom1 + c.geom2 - ball) in self.hand_geoms for c in d.contact[: d.ncon])

    def _track_ball(self) -> None:
        d, i, height = self.data, self.ids, self.cfg.toss.target_centre[2]
        ball = d.xpos[i.ball_body].copy()
        held = self._held()
        self.lifted = self.lifted or (held and ball[2] > 0.15)
        if self.lifted and held:
            self.release_time, self.release_point = None, None
        elif self.lifted and self.release_time is None:
            self.release_time, self.release_point = self.time, ball
            self.release_speed = d.qvel[i.ball_v : i.ball_v + 3].copy()
        if self.landing is None and self.release_time is not None and self._previous_ball[2] >= height > ball[2]:
            f = (self._previous_ball[2] - height) / (self._previous_ball[2] - ball[2])
            self.landing, self.landing_time = self._previous_ball + f * (ball - self._previous_ball), self.time
        self._previous_ball = ball

    # ---- Observation -----------------------------------------------------------

    def robot_state(self) -> np.ndarray:
        d, i = self.data, self.ids
        return np.r_[d.qpos[i.right_q], d.qpos[i.finger_q].mean()].astype(np.float32)

    @property
    def toss_vector(self) -> np.ndarray:
        """Recorded for verification: ball position in the box, target offset x and y."""
        return np.array([self.ball_x, *(self.target - np.asarray(self.cfg.toss.target_centre))[:2]], np.float32)


def failure_type(env: TossEnv) -> str:
    """Why a toss missed."""
    if not env.lifted:
        return "failed pick"
    if env.release_time is None:
        return "never let go"
    if env.landing is None or env.landing_error > 0.25 or (math.isfinite(env.landing_error) and env.landing_time - env.release_time < 0.2):
        return "bad release"
    return "off target"
