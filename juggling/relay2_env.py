"""Relay v2: the same relay as Stage 3, made to look like juggling.

Three changes from ``relay_env``: a sloped trough replaces the box (the cup tips where it waits and the ball rolls down to
the pick spot), the toss is a bigger arc (10 cm up, 30 cm sideways), and the second camera ("side") looks from the front,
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
    # From ``python -m juggling.toss_search --variant relay2`` (results/toss_search_relay2.json, best of 33): the ball
    # rises 10 cm above the release at (0.665, -0.02, 0.642), travels 30 cm sideways to the cup and flies 0.34 s. Planned
    # peak hand speed 1.95 m/s, at most 84% of the joint speed limits. The hand follows the ball only after the release.
    toss_plan=replace(
        DEFAULT.toss_plan, flight_time=0.3405, window_before=0.0,
        q_release=(1.1272, 0.9249, -1.5067, -1.0595, 0.6145, 1.4937, -0.3813),
        release_rates=(-0.3661, -0.2350, 0.9629, 1.7513, 3.7058, 2.2988, 0.7747),
        q_ready=(1.3844, 1.1089, -1.7898, -1.8814, 0.1978, 1.8037, -0.7137),
    ),
    relay=replace(DEFAULT.relay, tip_point=(0.0, 0.0, 0.0), move=0.4, pour=0.4),
)


def pick_spot(cfg: Config) -> np.ndarray:
    """Where the ball comes to rest: against the trough's end wall."""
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

    def ball_rest(self) -> np.ndarray:
        return pick_spot(self.cfg)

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
        if self.phase == "box" and self.time > 0 and self._stalled():
            self.failure = "failed pick"
