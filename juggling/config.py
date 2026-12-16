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
    absorb_speed: float = 0.0
    absorb_time: float = 0.0


@dataclass(frozen=True)
class Config:
    sim: SimConfig = field(default_factory=SimConfig)
    cup: CupConfig = field(default_factory=CupConfig)
    ball: BallConfig = field(default_factory=BallConfig)
    catch: CatchConfig = field(default_factory=CatchConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    expert: ExpertConfig = field(default_factory=ExpertConfig)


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
