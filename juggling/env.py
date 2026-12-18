"""Stage 1 environment: the simulator throws a ball and the arm has to catch it in the cup.

``CatchEnv`` runs at 50 Hz. The policy sees two 3-channel images and the seven joint angles, and returns seven joint
targets. ``env.throw`` (the true flight) is for the scripted expert and for data verification only.
"""

from __future__ import annotations

import math
from collections import deque
from functools import lru_cache

import mujoco
import numpy as np

from .config import DEFAULT, FULL_RANGE, LIGHT_INTENSITY, LIGHT_TEMPERATURE, Config, ThrowRange
from .scene import RIGHT_PARK, Indices, build_spec
from .throws import Throw, sample_throw

CAMERAS = ("front", "overhead")
GREY = np.array([0.299, 0.587, 0.114], np.float32)


@lru_cache(maxsize=2)
def _model_and_home(cfg: Config) -> tuple[mujoco.MjModel, np.ndarray]:
    from .kinematics import find_home

    model = build_spec(cfg).compile()
    return model, find_home(model, np.asarray(cfg.catch.centre))


def temperature_to_rgb(kelvin: float) -> np.ndarray:
    """Approximate colour of a light of this temperature (Tanner Helland's fit), brightest channel = 1."""
    t = kelvin / 100.0
    r = 255.0 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.12 if t <= 66 else 288.12 * (t - 60) ** -0.0755
    b = 255.0 if t >= 66 else (0.0 if t <= 19 else 138.52 * math.log(t - 10) - 305.04)
    rgb = np.clip([r, g, b], 0, 255) / 255.0
    return rgb / rgb.max()


class CatchEnv:
    CAMERAS = CAMERAS

    def __init__(self, cfg: Config = DEFAULT, render: bool = True):
        self.cfg = cfg
        model, home = _model_and_home(cfg)
        self.model, self.home = model, home.copy()
        self.data = mujoco.MjData(self.model)
        self.ids = Indices(self.model)
        self.render_images = render
        cam = cfg.camera
        self.renderer = mujoco.Renderer(self.model, cam.height, cam.width) if render else None
        self._frames = {c: deque(maxlen=max(cam.stack_steps) + 1) for c in self.CAMERAS}
        self.robot_geoms = {g for g in range(self.model.ngeom) if g != self.ids.ball_geom}

    # ---- Episode ---------------------------------------------------------------

    def reset(self, seed: int, throw_range: ThrowRange = FULL_RANGE, throw: Throw | None = None) -> dict:
        """Everything random about an episode comes from ``seed``."""
        rng = np.random.default_rng(seed)
        m, d, c = self.model, self.data, self.cfg.catch
        self.seed, self.steps, self.time = seed, 0, 0.0
        sampled = sample_throw(rng, throw_range, c)
        self.throw = throw or sampled
        self.light = np.array([rng.uniform(*LIGHT_INTENSITY), rng.uniform(*LIGHT_TEMPERATURE)])
        m.light_diffuse[self.ids.light] = self.light[0] * temperature_to_rgb(self.light[1])
        mujoco.mj_resetData(m, d)
        q = self.home + rng.uniform(-c.joint_noise, c.joint_noise, 7)
        d.qpos[self.ids.left_q], d.ctrl[self.ids.left_u] = q, q
        d.qpos[self.ids.right_q], d.ctrl[self.ids.right_u] = RIGHT_PARK, RIGHT_PARK
        self.released = False
        self._hold_ball()
        mujoco.mj_forward(m, d)
        self.in_cup_steps, self.first_touch, self.cup_error = 0, None, float("nan")
        self._previous_ball = d.xpos[self.ids.ball_body].copy()
        for frames in self._frames.values():
            frames.clear()
        return self.observe()

    def _hold_ball(self) -> None:
        i = self.ids
        self.data.qpos[i.ball_q : i.ball_q + 7] = [*self.throw.release, 1, 0, 0, 0]
        self.data.qvel[i.ball_v : i.ball_v + 6] = 0.0

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        """Apply 7 joint targets for one control step. Returns (observation, done, info)."""
        m, d, i, c = self.model, self.data, self.ids, self.cfg.catch
        d.ctrl[i.left_u] = np.clip(action, i.left_range[:, 0], i.left_range[:, 1])
        for _ in range(self.cfg.sim.substeps):
            if not self.released:
                if self.time >= self.throw.wait:
                    self.released = True
                    d.qvel[i.ball_v : i.ball_v + 3] = self.throw.velocity
                else:
                    self._hold_ball()
            mujoco.mj_step(m, d)
            self.time += m.opt.timestep
            self._track_ball()
        self.steps += 1
        self.in_cup_steps = self.in_cup_steps + 1 if self.ball_in_cup() else 0
        success = self.in_cup_steps * self.cfg.sim.control_dt >= c.hold_time - 1e-9
        ball_z = d.xpos[i.ball_body][2]
        missed = self.released and self.in_cup_steps == 0 and ball_z < c.centre[2] - self.cfg.cup.depth - 0.08
        done = bool(success or missed or self.time >= c.time_limit)
        return self.observe(), done, {"success": bool(success), "missed": bool(missed)}

    def _track_ball(self) -> None:
        d, i = self.data, self.ids
        ball, rim = d.xpos[i.ball_body].copy(), d.site_xpos[i.cup_site]
        if self.released:
            if math.isnan(self.cup_error) and self._previous_ball[2] >= rim[2] > ball[2]:
                self.cup_error = float(np.linalg.norm(ball[:2] - rim[:2]))
            if self.first_touch is None:
                for k in range(d.ncon):
                    if i.ball_geom in (d.contact[k].geom1, d.contact[k].geom2):
                        other = d.contact[k].geom1 + d.contact[k].geom2 - i.ball_geom
                        self.first_touch = self.model.geom(other).name or "arm"
                        break
        self._previous_ball = ball

    def ball_in_cup(self) -> bool:
        d, i, cup = self.data, self.ids, self.cfg.cup
        local = d.site_xmat[i.cup_site].reshape(3, 3).T @ (d.xpos[i.ball_body] - d.site_xpos[i.cup_site])
        return bool(-cup.depth - 0.005 < local[2] < 0.0 and np.hypot(local[0], local[1]) < cup.rim_radius)

    # ---- Observation -----------------------------------------------------------

    def robot_state(self) -> np.ndarray:
        return self.data.qpos[self.ids.left_q].astype(np.float32).copy()

    def observe(self) -> dict:
        obs = {"state": self.robot_state()}
        if self.render_images:
            for camera, frames in self._frames.items():
                self.renderer.update_scene(self.data, camera)
                grey = (self.renderer.render().astype(np.float32) @ GREY + 0.5).astype(np.uint8)
                if not frames:
                    frames.extend([grey] * frames.maxlen)
                else:
                    frames.append(grey)
                obs[camera] = np.stack([frames[-1 - age] for age in self.cfg.camera.stack_steps], axis=-1)
        return obs

    @property
    def cup_position(self) -> np.ndarray:
        return self.data.site_xpos[self.ids.cup_site].copy()

    @property
    def throw_vector(self) -> np.ndarray:
        """Recorded for verification: landing offset x and y from the centre of the catch area, flight time."""
        return np.array([*(self.throw.landing - np.asarray(self.cfg.catch.centre))[:2], self.throw.flight_time], np.float32)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()


def failure_type(env: CatchEnv) -> str:
    """Why a throw was not caught."""
    limit = env.cfg.cup.rim_radius - env.cfg.ball.radius
    if math.isnan(env.cup_error):
        return "hit the arm" if env.first_touch else "never reached the cup height"
    if env.cup_error <= env.cfg.cup.rim_radius:
        return "bounced out" if env.cup_error <= limit else "hit the rim"
    home_error = float(np.linalg.norm((env.throw.landing - np.asarray(env.cfg.catch.centre))[:2]))
    moved_closer = env.cup_error < 0.8 * home_error
    return "stopped short or late" if moved_closer else "moved to the wrong place"
