"""Relay v3: the Stage 3 relay with catch practice, plus a bigger throw and a longer box.

Two changes from Stage 3, everything else kept (the pick-up with its stops, both cameras, the push at the release, the
fingers the ball passes through for 0.3 s after a push, no pause after the catch):

- The throw is a bigger arc, the size of relay v2's: a planned rise of 12.5 cm above the release (about 10 cm as seen) and
  at least 30 cm sideways. Relay v2's release pose cannot be used from the box: picking the ball there and swinging to it
  needs 95-116% of the joint speed limits, depending on where the ball lies. The pose below comes from
  ``python -m juggling.toss_search --variant relay3``, which plans from the box.
- The box is longer: its high end moves from y = -0.14 to y = 0.00 (inner length 16 -> 30 cm), so the cup tips the ball
  out closer to where it catches, and the ball rolls down to the low wall. The low wall, the slope, the width and the
  low end's wall heights stay as in Stage 3, so the place where the ball is picked looks the same. All four walls stay.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

from .config import DEFAULT, Config
from .relay_env import RelayEnv
from .relay_expert import RelayExpert

RELAY3 = replace(
    DEFAULT,
    toss=replace(
        DEFAULT.toss, box_centre=(0.50, -0.15), box_inner=(0.26, 0.30),
        # Stage 3's walls end 5.4 cm high; at its low end that is 4.6 cm above the floor.
        box_wall_above_floor=0.046,
    ),
    # From ``python -m juggling.toss_search --variant relay3 --workers 2 --seconds 360 --refine-seconds 180 --refine-jobs 4
    # --out toss_search_relay3.json`` (laptop, 20 December 2026; best of 10 usable poses after refining): release at
    # (0.609, -0.018, 0.656), a planned rise of 12.5 cm and 30 cm sideways to the cup, flight 0.377 s; at most 94% of the
    # joint speed limits over the whole cycle (for the ball at -6, 0 and +6 cm along the low wall), planned peak hand speed
    # 2.02 m/s. As in relay v2, the hand follows the ball only after the release (window_before 0).
    toss_plan=replace(
        DEFAULT.toss_plan, flight_time=0.3768, window_before=0.0,
        q_release=(1.4081, 1.0634, -1.8028, -1.3813, 0.8909, 1.5408, -0.3893),
        release_rates=(-0.0742, -0.2143, 0.4800, 1.6155, 4.0490, 2.8088, 0.8608),
        q_ready=(1.6279, 1.4116, -1.9541, -2.6781, 0.4772, 2.1937, -1.1047),
        # More time for the moves that are not the pick-up: from the resting pose after a throw to the ready pose
        # (0.8 -> 1.2 s; relay v2's pose needed 181% of the joint speed limits there in 0.8 s) and the wind-up after the lift
        # (1.0 -> 1.2 s). From the ready pose to the ball (0.8 s), the lowering, closing and lift stay as in Stage 3.
        leave=1.2, wind_up=1.2,
    ),
    relay=replace(
        DEFAULT.relay,
        # The cup tips 5 cm inside the new high wall (Stage 3: 3 cm inside its high wall, at y = -0.17).
        tip_point=(0.50, -0.05, 0.20),
        # Resting pose -> ready pose -> above the ball: 1.2 + 0.8 s (Stage 3: 0.8 + 0.8 s).
        approach=2.0,
    ),
)


class RelayEnv3(RelayEnv):
    def __init__(self, cfg: Config = RELAY3, render: bool = True):
        super().__init__(cfg, render)


class RelayExpert3(RelayExpert):
    GRASP_FROM_READY = True
    """The grasp is found from the ready pose, as the release search checks it (relay v2 needed this for its bigger
    throw: from the arm's resting pose after it, the grasp search got stuck)."""


# ---- Relay v3 rounds: one change at a time, all on the same cloud instance ----------------------------------------
# Round 0 is Stage 3's catch practice unchanged (variant "relay"). From round 1 on, the FR3 joint speed limits hold for
# both arms: the environment holds back any joint target that would move faster (``relay.speed_limit``), and the script
# plans within 95% of the limits. Measured before (docs section 9): Stage 3's toss arm needed 163% leaving its resting
# pose (joint 4, 0.8 s) and its cup arm up to 210% on the way to the tip point and 157% while tipping (joint 7, 0.5 s).

LIMITS = dict(
    speed_limit=1.0, plan_speed=0.95,
    # Tipping turns joint 7 by 2.2 rad; a smooth move needs 1.875 x 2.2 / (0.95 x 5.26 rad/s) = 0.83 s.
    tip=0.85,
)

ROUND1 = replace(
    DEFAULT,
    # Resting pose -> ready pose: 1.4 s (Stage 3: 0.8 s at 163%); ready pose -> above the ball stays 0.8 s.
    toss_plan=replace(DEFAULT.toss_plan, leave=1.4),
    relay=replace(DEFAULT.relay, approach=2.2, **LIMITS),
)
"""Round 1: catch practice with the speed limits."""

ROUND2 = replace(ROUND1, toss_plan=RELAY3.toss_plan, relay=replace(ROUND1.relay, approach=RELAY3.relay.approach))
"""Round 2: round 1 with the bigger throw (relay v3's release pose and timings)."""

ROUND3 = replace(ROUND2, toss=RELAY3.toss, relay=replace(ROUND2.relay, tip_point=RELAY3.relay.tip_point))
"""Round 3 if round 2 passes: round 2 with the longer box (and the tip point in it)."""

ROUND3B = replace(ROUND1, toss=RELAY3.toss, relay=replace(ROUND1.relay, tip_point=RELAY3.relay.tip_point))
"""Round 3 if round 2 fails: round 1 with the longer box, Stage 3's throw."""

TWO_BALL = replace(
    ROUND3, toss_plan=replace(ROUND3.toss_plan, leave=1.22),
    relay=replace(ROUND3.relay, approach=2.02, tip_point=(0.50, -0.005, 0.37), move=3.42, tip=1.4, tip_angle=1.45, pour=0.42),
)

TWO_BALL_V2 = replace(
    TWO_BALL,
    toss=replace(TWO_BALL.toss, box_centre=(0.50, 0.05), box_inner=(0.26, 0.70), box_offset=(0.0, 0.13, 0.15)),
    relay=replace(TWO_BALL.relay, tip_point=TWO_BALL.toss.target_centre, move=0.84),
)
"""Settle at the catch target. The tray changes only beyond the old high wall."""

TWO_BALL_VARIANTS = ("v3twoball", "v3twoball2")
CONFIGS = {"relay": DEFAULT, "relay3": RELAY3, "v3r1": ROUND1, "v3r2": ROUND2, "v3r3": ROUND3, "v3r3b": ROUND3B}
VARIANTS = tuple(CONFIGS)
_V3_THROW = ("relay3", "v3r2", "v3r3")


def classes(variant: str):
    """The environment (called as ``Env(render=...)``) and the script class of a variant."""
    if variant == "v3twoball2":
        from .twoball import TwoBallEnv, PourExpert

        return partial(TwoBallEnv, TWO_BALL_V2), PourExpert
    if variant == "v3twoball":
        from .twoball import TwoBallEnv, TwoBallExpert

        return TwoBallEnv, TwoBallExpert
    cfg = CONFIGS[variant]
    return partial(RelayEnv, cfg), (RelayExpert3 if variant in _V3_THROW else RelayExpert)
