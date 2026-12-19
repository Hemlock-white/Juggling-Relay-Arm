"""Scripted relay v2: the Stage 3 script, except that the cup goes back to its waiting point and tips there, over the
trough, instead of carrying the ball to the box."""

from __future__ import annotations

import numpy as np

from .relay2_env import RelayEnv2
from .relay_expert import RelayExpert
from .toss_plan import Quintic


class RelayExpert2(RelayExpert):
    GRASP_FROM_READY = True
    """Find the grasp from the ready pose, as the toss search checks it: from the resting pose after the 12.5 cm toss, the
    grasp search gets stuck."""
    THROUGH_READY = True
    """Pass the ready pose (above the ball) without stopping: the round 1 policy, re-planning after every step, stopped
    there and never went down to the ball."""

    def __init__(self, env: RelayEnv2, practice: int = 2, catch: bool = True):
        super().__init__(env, practice, catch)

    def _plan_return(self) -> None:
        env, r = self.env, self.env.cfg.relay
        rest = lambda q: (q, np.zeros(7), np.zeros(7))  # noqa: E731
        back = self._straight(env.data.ctrl[env.ids.left_u].copy(), env.target, r.move)
        upright = back.q[-1]
        tipped = upright + np.r_[np.zeros(6), r.tip_angle]
        self.return_motion = [
            back, Quintic(r.tip, rest(upright), rest(tipped)), Quintic(r.pour, rest(tipped), rest(tipped)), Quintic(r.tip, rest(tipped), rest(upright)),
        ]
        self.waiting = upright
        self.return_t0 = env.time
