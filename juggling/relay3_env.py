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


VARIANTS = ("relay", "relay3")


def classes(variant: str) -> tuple[type[RelayEnv], type[RelayExpert]]:
    """The environment and script of a variant: "relay" (Stage 3) or "relay3" (relay v3)."""
    if variant == "relay3":
        return RelayEnv3, RelayExpert3
    if variant != "relay":
        raise ValueError(variant)
    return RelayEnv, RelayExpert
