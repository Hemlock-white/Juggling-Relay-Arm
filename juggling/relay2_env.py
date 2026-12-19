"""Relay v2: the same relay as Stage 3, made to look like juggling.

Three changes from ``relay_env``: a sloped trough replaces the box (the cup tips where it waits and the ball rolls down to
the pick spot), the toss is a bigger arc (about 10 cm up, 30 cm sideways), and the second camera ("side") looks from the front,
top corner on the cup arm's side. Kept as they were: the push at the release, the fingers the ball passes through for 0.3 s after a push, and no
pause after the catch.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from .config import DEFAULT, Config
from .relay_env import RelayEnv
from .scene import pad_height
from .toss_plan import TossArm, plan_toss

RELAY2 = replace(
    DEFAULT,
    # From ``python -m juggling.toss_search --variant relay2 --out toss_search_relay2_r125.json`` (best of 22): the ball
    # rises 12.5 cm above the planned release at (0.69, -0.017, 0.675), travels 30 cm sideways to the cup and flies
    # 0.39 s. Planned peak hand speed 2.05 m/s, at most 95% of the joint speed limits. The hand follows the ball only after
    # the release. (The 10 cm pose before it, from toss_search_relay2.json, gave a rise of only 7.6 cm as seen.)
    toss_plan=replace(
        DEFAULT.toss_plan, flight_time=0.3856, window_before=0.0,
        q_release=(-2.2421, -0.7156, 1.9757, -0.9762, 0.7683, 1.5617, -0.4428),
        release_rates=(-0.3587, -0.5065, 1.2990, 1.5531, 3.7724, 2.7619, 0.2961),
        q_ready=(-1.7047, -0.8707, 1.4311, -1.8853, -0.0435, 1.8206, -0.5325),
    ),
    relay=replace(DEFAULT.relay, tip_point=(0.0, 0.0, 0.0), move=0.4, pour=0.4),
)


REST_AREA = ((-0.02, 0.005), (0.0, 0.02))
"""Where an episode's ball starts, relative to the pick spot (x and y ranges, m). After rolling back down the trough the
ball stops up to 19 mm short of the end wall and up to 19 mm to the side (16 cycle starts of the script, 19 December), so
the first cycle starts anywhere in this area too, and the recordings show picks from all of it. (Round 1 always started
at the pick spot itself, and its policy could not pick up a ball anywhere else.)"""


def pick_spot(cfg: Config) -> np.ndarray:
    """The ball resting against the trough's end wall."""
    t, r = cfg.trough, cfg.ball.radius
    return np.array([t.x, t.y_end + r, pad_height(cfg) + r + 1e-4])


@lru_cache(maxsize=2)
def resting_pose2(cfg: Config) -> np.ndarray:
    """Where the toss arm ends up after a throw; every cycle starts and ends there."""
    from .toss_env import _toss_model

    model, _ = _toss_model(cfg, "relay2")
    motion = plan_toss(TossArm(model), np.array(cfg.toss_plan.q_ready), pick_spot(cfg), np.array(cfg.toss.target_centre), cfg)
    return motion(motion.duration)[0]


class RelayEnv2(RelayEnv):
    TASK = "relay2"
    CAMERAS = ("front", "side")
    resting = staticmethod(resting_pose2)

    def __init__(self, cfg: Config = RELAY2, render: bool = True):
        super().__init__(cfg, render)
        t = cfg.trough
        # The ball counts as back when it rests on the flat pad.
        self.box_low = np.array([t.x - t.width / 2 - 0.01, t.y_end])
        self.box_high = np.array([t.x + t.width / 2 + 0.01, t.y_pad + 0.02])
        self.pad_z = pad_height(cfg)
        # The pick spot is already 0.20 m high, so a ball that only touched a closing finger counted as picked up, and a
        # break in the touch while the fingers closed counted as the release (push and see-through fingers at the pad):
        # 4 of the 250 round 2 recordings. Now it must be lifted 5 cm first.
        self.lifted_above = float(pick_spot(cfg)[2]) + 0.05

    def reset(self, seed: int, ball_x: float | None = None, gust: float | None = None, first_push: np.ndarray | None = None) -> dict:
        # Its own random stream, so that each seed's light, joint noise and pushes stay as they were.
        rng = np.random.default_rng([seed, 2])
        (x0, x1), (y0, y1) = REST_AREA
        self.rest_offset = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1), 0.0])
        return super().reset(seed, ball_x, gust, first_push)

    def ball_rest(self) -> np.ndarray:
        return pick_spot(self.cfg) + getattr(self, "rest_offset", 0.0)

    def _track_cycle(self) -> None:
        d, i, dt = self.data, self.ids, self.cfg.sim.control_dt
        ball, speed = d.xpos[i.ball_body], np.linalg.norm(d.qvel[i.ball_v : i.ball_v + 3])
        on_pad = bool((ball[:2] > self.box_low).all() and (ball[:2] < self.box_high).all() and ball[2] < self.pad_z + 0.04)
        self.in_cup_steps = self.in_cup_steps + 1 if self.ball_in_cup() else 0
        if self.phase == "flying":
            if self.in_cup_steps * dt >= self.cfg.catch.hold_time - 1e-9:
                self.phase, self.caught = "caught", True
            elif self.landing is not None and self.in_cup_steps == 0 and ball[2] < self.target[2] - 0.15:
                self.failure = "missed the catch"
        elif self.phase == "caught" and self.in_cup_steps == 0 and not self._near_cup():
            self.phase = "returning"
        elif self.phase == "returning":
            self.resting_steps = self.resting_steps + 1 if on_pad and speed < 0.02 else 0
            if self.resting_steps * dt >= 0.2:
                self.log.append({"cycle": self.cycles, "push": self.push.tolist(), "end": round(self.time, 2)})
                self.cycles += 1
                self._new_cycle()
        if ball[2] < 0.06 and speed < 0.05:  # on the table: it left the trough or never reached it
            self.failure = {"box": "ball left the trough", "held": "dropped the ball", "flying": "missed the catch"}.get(self.phase, "ball fell out of the trough")
        elif ball[2] < -0.05:  # over the table's edge: there is no floor, so without this the run would go on to 60 s
            self.failure = "ball fell off the table"
        if self.phase == "box" and self.time > 0 and self._stalled():
            self.failure = "failed pick"
