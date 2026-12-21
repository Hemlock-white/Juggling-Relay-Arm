"""Every number of the Stage 1 (catch) task lives here. Units: metres, seconds, kilograms, radians.

World frame: the two-arm base is at the origin, x points forward, y to the robot's left, z up.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_DIR = Path(os.environ.get("JUGGLING_HOME", Path.home() / "juggling"))
"""Robot model, datasets, checkpoints and results (not in git)."""
MENAGERIE_DIR = Path(os.environ.get("MENAGERIE_DIR", WORK_DIR / "mujoco_menagerie"))

G = 9.81


@dataclass(frozen=True)
class SimConfig:
    timestep: float = 0.002
    control_hz: int = 50

    @property
    def control_dt(self) -> float:
        return 1.0 / self.control_hz

    @property
    def substeps(self) -> int:
        return round(self.control_dt / self.timestep)


@dataclass(frozen=True)
class CupConfig:
    """A funnel: wide at the rim, narrow at the bottom."""

    rim_radius: float = 0.060
    bottom_radius: float = 0.032
    depth: float = 0.10
    wall: float = 0.006
    panels: int = 20
    forward: float = 0.12
    """Distance from the arm's flange to the cup axis."""
    mass: float = 0.15


@dataclass(frozen=True)
class BallConfig:
    radius: float = 0.020
    mass: float = 0.040
    restitution: float = 0.15
    """Rebound speed / impact speed. Low, like a small bean bag."""
    contact_stiffness: float = 50000.0


@dataclass(frozen=True)
class ThrowRange:
    """Where and when the ball crosses the catch plane. Offsets are relative to CatchConfig.centre."""

    x: tuple[float, float]
    y: tuple[float, float]
    flight_time: tuple[float, float]


FULL_RANGE = ThrowRange(x=(-0.12, 0.12), y=(-0.12, 0.12), flight_time=(0.45, 0.65))
"""Every throw the robot is tested on."""
NARROW_RANGE = ThrowRange(x=(-0.04, 0.04), y=(-0.04, 0.04), flight_time=(0.52, 0.58))
"""Round 0 demonstrations: only 1 of the 27 coverage cells."""


@dataclass(frozen=True)
class CatchConfig:
    centre: tuple[float, float, float] = (0.65, 0.30, 0.65)
    """Centre of the catch plane; the cup rim waits here."""
    release: tuple[float, float, float] = (0.65, -0.07, 1.05)
    release_noise: float = 0.03
    wait: tuple[float, float] = (0.20, 0.50)
    """The ball is held this long before it is released, so the policy has to react to the ball, not to the clock."""
    hold_time: float = 0.5
    """The ball must stay in the cup this long."""
    time_limit: float = 2.4
    joint_noise: float = 0.01


@dataclass(frozen=True)
class TossConfig:
    """Stage 2: the right arm picks the ball out of the box and throws it at the cup held by the left arm."""

    box_centre: tuple[float, float] = (0.50, -0.22)
    box_inner: tuple[float, float] = (0.26, 0.16)
    box_wall_height: float = 0.030
    box_wall: float = 0.006
    box_slope: float = 0.10
    """Radians. The floor drops towards -y, so the ball always comes to rest against that wall."""
    box_floor: float = 0.008
    """Height of the floor at its lowest point."""
    box_wall_above_floor: float | None = None
    """Relay v3: the walls' tops follow the sloped floor at this height above it, so that a longer box keeps the low end
    (where the ball is picked) as it was. None (Stages 2 and 3): all walls end at one height, ``box_wall_height`` above
    the floor's highest point."""
    ball_x: tuple[float, float] = (-0.06, 0.06)
    """Where the ball lies along the low wall, from the box centre."""

    target_centre: tuple[float, float, float] = (0.65, 0.28, 0.55)
    """The cup rim is held at this height; x and y change every episode."""
    target_range: float = 0.08
    tolerance: float = 0.06
    """Success: the ball passes within this distance of the target at the target height."""

    tcp: float = 0.1034
    """Distance from the hand flange to the middle of the finger pads."""
    finger_speed: float = 0.05
    """m/s per finger, Franka Hand datasheet."""
    grip_force: float = 30.0
    """N. The Franka Hand holds up to 70 N continuously."""
    time_limit: float = 5.0
    box_offset: tuple[float, float, float] | None = None
    """Optional offset of the extension in x. Start y, end y of the transition, then total x shift."""

    def box_x(self, y: float) -> float:
        """Centre of a constant-width cross-section, in world coordinates."""
        if self.box_offset is None:
            return self.box_centre[0]
        start, end, shift = self.box_offset
        return self.box_centre[0] + shift * min(1.0, max(0.0, (y - start) / (end - start)))


@dataclass(frozen=True)
class TossPlanConfig:
    """Timing and release pose of the scripted toss. The pose comes from ``python -m juggling.toss_search``."""

    flight_time: float = 0.37
    q_release: tuple[float, ...] = (-1.8440, -1.2621, 1.2401, -1.2633, 1.3425, 1.5945, -0.3510)
    release_rates: tuple[float, ...] = (-0.6251, 0.6372, 0.8869, 1.8763, 3.8775, 2.6147, 0.3056)
    q_ready: tuple[float, ...] = (-1.5752, -1.5578, 1.2155, -2.6612, 0.6383, 2.1138, -1.2295)
    window_before: float = 0.02
    window_after: float = 0.10
    """The hand falls with the ball from 20 ms before to 100 ms after the planned release."""
    speed_up: float = 0.5
    brake: float = 0.4
    approach: float = 0.6
    lower: float = 0.5
    approach_height: float = 0.08
    close: float = 0.5
    wind_up: float = 1.0
    leave: float | None = None
    """With a pose to pass on the way to the ball: the time to reach it (default half of ``approach``)."""
    lift: float | None = None
    """Continuous pick-up: the time from the ball up to the pose above it (default ``lower``)."""


@dataclass(frozen=True)
class RelayConfig:
    """Stage 3: toss, catch, tip the ball back into the box, repeat."""

    gust: float = 0.08
    """A push at the release (a throw that comes out wrong) moves the landing point up to this far from the cup's waiting
    point, in each direction."""
    pass_through: float = 0.3
    """After a push, the ball passes through the toss arm and its opening fingers for this long instead of bouncing off."""
    approach: float = 1.6
    """The toss arm starts from its resting pose, farther from the box than in Stage 2."""
    tip_point: tuple[float, float, float] = (0.50, -0.17, 0.20)
    """Where the cup rim is held above the box to tip the ball out."""
    tip_angle: float = 2.2
    move: float = 1.0
    tip: float = 0.5
    pour: float = 0.6
    hold: float = 0.5
    time_limit: float = 60.0
    cycles_needed: int = 3
    speed_limit: float | None = None
    """Relay v3 rounds 1-3: each control step, a joint's target may move at most this share of the FR3 joint speed limit
    (``JOINT_SPEED_LIMIT``) times the step, for the script and the policy alike; a real FR3 aborts a motion that goes over
    its limits. None (Stage 3): no limit."""
    plan_speed: float | None = None
    """Relay v3 rounds 1-3: the script stretches the cup's moves to and from the tip point until no joint needs more than
    this share of its speed limit. None (Stage 3): the moves take ``move`` seconds."""


@dataclass(frozen=True)
class CameraConfig:
    width: int = 320
    height: int = 240
    stack_steps: tuple[int, ...] = (0, 2, 4)
    """Ages, in control steps, of the grey images combined into one 3-channel image: now, 40 ms ago, 80 ms ago."""


@dataclass(frozen=True)
class ExpertConfig:
    reaction_steps: int = 4
    """Control steps between the release and the first move: 80 ms, the age of the oldest stacked image.
    A faster script would react to motion the policy cannot see yet."""
    settle: float = 0.03
    """The cup should be in place this long before the ball arrives."""
    max_speed: float = 1.7
    """Cup speed limit (m/s); the FR3 datasheet allows 2 m/s."""


@dataclass(frozen=True)
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    cup: CupConfig = field(default_factory=CupConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    catch: CatchConfig = field(default_factory=CatchConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)
    toss: TossConfig = field(default_factory=TossConfig)
    toss_plan: TossPlanConfig = field(default_factory=TossPlanConfig)
    relay: RelayConfig = field(default_factory=RelayConfig)


DEFAULT = Config()

LEFT_JOINTS = tuple(f"left_fr3v2_joint{i}" for i in range(1, 8))
RIGHT_JOINTS = tuple(f"right_fr3v2_joint{i}" for i in range(1, 8))
JOINT_SPEED_LIMIT = (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26)
"""rad/s, FR3 datasheet: 150 deg/s for joints 1-4, 301 for 5 and 7, 239 for 6."""

LIGHT_INTENSITY = (0.5, 1.0)
LIGHT_TEMPERATURE = (3000.0, 6500.0)

# Separate random seeds, so that no reported number comes from a throw that was used to pick anything.
DEMO_SEEDS = range(0, 10000)
SELECTION_SEEDS = range(20000, 20050)
EVALUATION_SEEDS = range(10000, 10100)
