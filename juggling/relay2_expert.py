"""Scripted relay v2: the Stage 3 script, except that the cup goes back to its waiting point and tips there, over the
trough, instead of carrying the ball to the box.

Round 3 rule: the script may pause only where whatever ends the pause is visible to the policy. Where it still comes to
rest, and what ends each rest (docs section 9, round 3):

- toss arm, at its resting pose between cycles (and at the start): ends when the cup is back at its waiting pose and the
  ball lies still on the pad;
- toss arm, at the ball while the fingers close: the finger joints move; the lift starts as they reach the ball;
- cup, at its waiting pose: ends when the ball leaves the toss hand;
- cup, for an instant at the catch and at the end of each tip: ends when the ball is in the cup, or out of it.
"""

from __future__ import annotations

import numpy as np

from .relay2_env import RelayEnv2
from .relay_expert import RelayExpert
from .toss_plan import Quintic

POUR_LIMIT = 1.5
"""s. The tipped cup waits at most this long for the ball to drop out (it always has, so far)."""


class RelayExpert2(RelayExpert):
    GRASP_FROM_READY = True
    """Find the grasp from the ready pose, as the toss search checks it: from the resting pose after the 12.5 cm toss, the
    grasp search gets stuck."""
    THROUGH_READY = True
    """Pass the ready pose (above the ball) without stopping: the round 1 policy, re-planning after every step, stopped
    there and never went down to the ball."""
    CONTINUOUS = True
    """Round 3: the pick-up is one motion, with no stop above the ball, at the top of the lift or at the wind-up pose."""

    def __init__(self, env: RelayEnv2, practice: int = 2, catch: bool = True):
        super().__init__(env, practice, catch)

    def _plan_return(self) -> None:
        env, r = self.env, self.env.cfg.relay
        rest = lambda q: (q, np.zeros(7), np.zeros(7))  # noqa: E731
        back = self._straight(env.data.ctrl[env.ids.left_u].copy(), env.target, r.move)
        upright = back.q[-1]
        tipped = upright + np.r_[np.zeros(6), r.tip_angle]
        # No fixed pour: the cup tips back as soon as the ball has dropped out (see _return_action).
        self.return_motion = [back, Quintic(r.tip, rest(upright), rest(tipped)), Quintic(r.tip, rest(tipped), rest(upright))]
        self.waiting = upright
        self.return_t0 = env.time
        self.pour_held = 0.0

    def _return_action(self) -> np.ndarray:
        env, dt = self.env, self.env.cfg.sim.control_dt
        tipped_at = self.return_motion[0].duration + self.return_motion[1].duration
        # Hold the tipped pose while the ball is still in the cup: its leaving ends the pause, and the policy sees it.
        if env.time - self.return_t0 + dt > tipped_at and env.phase == "caught" and self.pour_held < POUR_LIMIT:
            self.return_t0 += dt
            self.pour_held += dt
        return super()._return_action()
