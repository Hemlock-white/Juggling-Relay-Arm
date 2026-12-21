"""Stage 3 environment: one policy runs both arms. The right arm tosses, the left arm catches the ball in the cup and
tips it back into the box, and the cycle starts again.

Observation: the two images, 7 + 7 joint angles and the finger opening. Action: 7 joint targets for the left arm, 7 for
the right arm, and the gripper command (above 0.5 = open). At the release a random push can send the ball off course (as
if the throw came out wrong), so the catch arm has to watch the ball and move.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import mujoco
import numpy as np

from .config import DEFAULT, G, LIGHT_INTENSITY, LIGHT_TEMPERATURE, Config
from .env import temperature_to_rgb
from .toss_env import FINGER_OPEN, TossEnv
from .toss_plan import SPEED, TossArm, plan_toss


@lru_cache(maxsize=2)
def resting_pose(cfg: Config) -> np.ndarray:
    """Where the toss arm ends up after a throw at the cup's waiting point; every cycle starts and ends there."""
    from .toss_env import _toss_model

    model, _ = _toss_model(cfg)
    arm, t = TossArm(model), cfg.toss
    ball = np.array([t.box_centre[0], t.box_centre[1] - t.box_inner[1] / 2 + cfg.ball.radius, 0.0301])
    motion = plan_toss(arm, np.array(cfg.toss_plan.q_ready), ball, np.array(t.target_centre), cfg)
    return motion(motion.duration)[0]


def relay_plan_config(cfg: Config) -> Config:
    return replace(cfg, toss_plan=replace(cfg.toss_plan, approach=cfg.relay.approach))


_SOLID_CONTACTS: dict[int, tuple[np.ndarray, np.ndarray]] = {}


class RelayEnv(TossEnv):
    TASK = "relay"
    resting = staticmethod(resting_pose)
    lifted_above = 0.15
    """m. A ball touching the hand counts as picked up (phase "held") once it is this high; losing the touch after that
    is the release."""

    def __init__(self, cfg: Config = DEFAULT, render: bool = True):
        super().__init__(cfg, render)
        self.home = self.resting(cfg)
        self.cup_waiting = self.cup_ik.solve(np.array(cfg.toss.target_centre), self.cup_home, iterations=300)
        t = cfg.toss
        self.box_low = np.array([t.box_centre[0] - t.box_inner[0] / 2, t.box_centre[1] - t.box_inner[1] / 2])
        self.box_high = np.array([t.box_centre[0] + t.box_inner[0] / 2, t.box_centre[1] + t.box_inner[1] / 2])
        m = self.model
        self._hand = np.array([g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("right_", "toss_"))])
        # The model is shared by every environment in the process. Take the solid contacts from the first environment that
        # uses it: one made after a run that ended while the fingers were see-through would otherwise keep them see-through.
        self._hand_contacts = _SOLID_CONTACTS.setdefault(id(m), (m.geom_contype[self._hand].copy(), m.geom_conaffinity[self._hand].copy()))
        self.ghost_until = None
        self.limited = [0, 0]

    def _fingers_solid(self, solid: bool) -> None:
        """The model is shared by every environment in this process, so this is always undone (reset, timeout)."""
        m = self.model
        m.geom_contype[self._hand], m.geom_conaffinity[self._hand] = (self._hand_contacts if solid else (0, 0))
        self.ghost_until = None if solid else self.time + self.cfg.relay.pass_through

    def reset(self, seed: int, ball_x: float | None = None, gust: float | None = None, first_push: np.ndarray | None = None) -> dict:
        """``gust``: largest push in metres of landing shift (default from the config, 0 = calm). ``first_push`` fixes
        the push of the first cycle (for recording)."""
        rng = np.random.default_rng(seed)
        m, d, i, t = self.model, self.data, self.ids, self.cfg.toss
        self.seed, self.steps, self.time, self.rng = seed, 0, 0.0, rng
        self.ball_x = rng.uniform(*t.ball_x) if ball_x is None else float(ball_x)
        self.gust = self.cfg.relay.gust if gust is None else float(gust)
        self.pushes = [] if first_push is None else [np.asarray(first_push, float)]
        self.target = np.array(t.target_centre)
        self.light = np.array([rng.uniform(*LIGHT_INTENSITY), rng.uniform(*LIGHT_TEMPERATURE)])
        m.light_diffuse[i.light] = self.light[0] * temperature_to_rgb(self.light[1])
        noise = rng.uniform(-self.cfg.catch.joint_noise, self.cfg.catch.joint_noise, 14)
        self._fingers_solid(True)
        mujoco.mj_resetData(m, d)
        d.qpos[i.left_q], d.ctrl[i.left_u] = self.cup_waiting + noise[:7], self.cup_waiting + noise[:7]
        d.qpos[i.right_q], d.ctrl[i.right_u] = self.home + noise[7:], self.home + noise[7:]
        d.qpos[i.finger_q], d.ctrl[i.grip_u] = FINGER_OPEN, FINGER_OPEN
        self._place_balls()
        mujoco.mj_forward(m, d)
        self.opening, self.grip_command = True, FINGER_OPEN
        self.cycles, self.failure, self.log = 0, None, []
        self.limited = [0, 0]  # control steps in which the speed limit held back the cup arm / the toss arm
        self._new_cycle()
        self._previous_ball = d.xpos[i.ball_body].copy()
        for frames in self._frames.values():
            frames.clear()
        return self.observe()

    def _place_balls(self) -> None:
        start = self.ids.ball_q
        self.data.qpos[start : start + 7] = [*self.ball_rest(), 1, 0, 0, 0]

    def _new_cycle(self) -> None:
        self.phase, self.lifted, self.release_time, self.landing, self.landing_time = "box", False, None, None, None
        self.pushed, self.in_cup_steps, self.caught, self.resting_steps = False, 0, False, 0
        if len(self.pushes) <= self.cycles:
            self.pushes.append(self.rng.uniform(-self.gust, self.gust, 2) if self.gust > 0 else np.zeros(2))
        self.push = self.pushes[self.cycles]

    def copy_from(self, other: "RelayEnv") -> None:
        """Continue from the exact state of another environment (used by the script to practise a toss)."""
        mujoco.mj_copyData(self.data, self.model, other.data)
        self.limited = [0, 0]
        for name in ("steps", "time", "ball_x", "target", "light", "opening", "grip_command", "cycles", "phase", "lifted", "release_time",
                     "landing", "landing_time", "pushed", "in_cup_steps", "caught", "resting_steps", "failure", "_previous_ball", "ghost_until"):
            value = getattr(other, name)
            setattr(self, name, value.copy() if isinstance(value, np.ndarray) else value)
        self.gust, self.push, self.pushes, self.log = 0.0, np.zeros(2), [np.zeros(2)] * (self.cycles + 1), []

    def step(self, action: np.ndarray) -> tuple[dict, bool, dict]:
        m, d, i, n = self.model, self.data, self.ids, self.cfg.sim.substeps
        before = d.ctrl[np.r_[i.left_u, i.right_u]].copy()
        goal = np.r_[np.clip(action[:7], *i.left_range.T), np.clip(action[7:14], *i.right_range.T)]
        if self.cfg.relay.speed_limit is not None:
            # As a real FR3 controller would refuse it: no joint target moves faster than the limit.
            most = np.r_[SPEED, SPEED] * self.cfg.relay.speed_limit * self.cfg.sim.control_dt
            over = np.abs(goal - before) > most + 1e-12
            if over.any():
                self.limited[0] += bool(over[:7].any())
                self.limited[1] += bool(over[7:].any())
                goal = before + np.clip(goal - before, -most, most)
        for k in range(1, n + 1):
            d.ctrl[np.r_[i.left_u, i.right_u]] = before + (goal - before) * k / n
            self._move_fingers(bool(action[14] > 0.5))
            mujoco.mj_step(m, d)
            self.time += m.opt.timestep
            self._track_ball()
        self.steps += 1
        self._track_cycle()
        done = bool(self.failure or self.time >= self.cfg.relay.time_limit)
        return self.observe(), done, {"cycles": self.cycles, "failure": self.failure, "phase": self.phase}

    def _track_ball(self) -> None:
        d, i = self.data, self.ids
        ball = d.xpos[i.ball_body].copy()
        if self.phase in ("box", "held"):
            held = self._held()
            if held and ball[2] > self.lifted_above:
                self.phase = "held"
            elif self.phase == "held" and not held:
                self.phase, self.release_time = "flying", self.time
                self._push(ball)
        if self.ghost_until is not None and self.time >= self.ghost_until:
            self._fingers_solid(True)
        if self.phase == "flying":
            height = self.target[2]
            if self.landing is None and self._previous_ball[2] >= height > ball[2]:
                f = (self._previous_ball[2] - height) / (self._previous_ball[2] - ball[2])
                self.landing, self.landing_time = self._previous_ball + f * (ball - self._previous_ball), self.time
        self._previous_ball = ball

    def _push(self, ball: np.ndarray, velocity_index: int | None = None) -> None:
        """Change the ball's sideways speed so that it lands ``self.push`` away from where it was heading."""
        start = self.ids.ball_v if velocity_index is None else velocity_index
        v = self.data.qvel[start : start + 3]
        dz = ball[2] - self.target[2]
        remaining = (v[2] + np.sqrt(max(v[2] ** 2 + 2 * G * dz, 0.0))) / G
        if remaining > 0.05 and np.any(self.push):
            v[:2] += self.push / remaining
            self._fingers_solid(False)
        self.pushed = True

    def _track_cycle(self) -> None:
        d, i, dt = self.data, self.ids, self.cfg.sim.control_dt
        ball, speed = d.xpos[i.ball_body], np.linalg.norm(d.qvel[i.ball_v : i.ball_v + 3])
        in_box = bool((ball[:2] > self.box_low).all() and (ball[:2] < self.box_high).all() and ball[2] < 0.06)
        self.in_cup_steps = self.in_cup_steps + 1 if self.ball_in_cup() else 0
        if self.phase == "flying":
            if self.in_cup_steps * dt >= self.cfg.catch.hold_time - 1e-9:
                self.phase, self.caught = "caught", True
            elif self.landing is not None and self.in_cup_steps == 0 and ball[2] < self.target[2] - 0.15:
                self.failure = "missed the catch"
        elif self.phase == "caught" and self.in_cup_steps == 0 and not self._near_cup():
            self.phase = "returning"
        elif self.phase == "returning":
            self.resting_steps = self.resting_steps + 1 if in_box and speed < 0.02 else 0
            if self.resting_steps * dt >= 0.2:
                self.log.append({"cycle": self.cycles, "push": self.push.tolist(), "end": round(self.time, 2)})
                self.cycles += 1
                self.ball_x = float(ball[0] - self.cfg.toss.box_centre[0])
                self._new_cycle()
        if ball[2] < 0.06 and not in_box and speed < 0.05:
            self.failure = {"box": "ball left the box", "held": "dropped the ball", "flying": "missed the catch"}.get(self.phase, "ball fell outside the box")
        if self.phase == "box" and self.time > 0 and self._stalled():
            self.failure = "failed pick"

    def _near_cup(self) -> bool:
        return float(np.linalg.norm(self.data.xpos[self.ids.ball_body] - self.data.site_xpos[self.ids.cup_site])) < self.cfg.cup.depth + 0.03

    def _stalled(self) -> bool:
        """No pick-up within 8 s of the cycle starting."""
        start = self.log[-1]["end"] if self.log else 0.0
        return self.time - start > 8.0

    def robot_state(self) -> np.ndarray:
        d, i = self.data, self.ids
        return np.r_[d.qpos[i.left_q], d.qpos[i.right_q], d.qpos[i.finger_q].mean()].astype(np.float32)

    @property
    def throw_vector(self) -> np.ndarray:
        """Recorded for verification: where the ball crossed the cup's height, from the cup's waiting point, and when."""
        if self.landing is None or self.release_time is None:
            return np.full(3, np.nan, np.float32)
        return np.array([*(self.landing - self.target)[:2], self.landing_time - self.release_time], np.float32)
