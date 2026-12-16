"""Throws: plan a ball flight that crosses the catch plane at a chosen place and time.

``restitution_table`` and ``damping_for_restitution`` are adapted from Mini PAC-MAN (minipacman/balls.py), an earlier
group course project (ICT PAI, November 2026).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import mujoco
import numpy as np

from .config import G, CatchConfig, ThrowRange


@dataclass(frozen=True)
class Throw:
    release: np.ndarray
    velocity: np.ndarray
    landing: np.ndarray
    """Where the ball centre crosses the catch plane."""
    flight_time: float
    wait: float

    def position(self, t: float) -> np.ndarray:
        """Ball centre t seconds after the release (gravity only)."""
        return self.release + self.velocity * t - np.array([0.0, 0.0, 0.5 * G * t * t])


def plan_throw(landing: np.ndarray, flight_time: float, release: np.ndarray, wait: float) -> Throw:
    velocity = (landing - release) / flight_time + np.array([0.0, 0.0, 0.5 * G * flight_time])
    return Throw(np.asarray(release, float), velocity, np.asarray(landing, float), float(flight_time), float(wait))


def sample_throw(rng: np.random.Generator, throw_range: ThrowRange, cfg: CatchConfig) -> Throw:
    centre = np.asarray(cfg.centre)
    offset = np.array([rng.uniform(*throw_range.x), rng.uniform(*throw_range.y), 0.0])
    flight_time = rng.uniform(*throw_range.flight_time)
    release = np.asarray(cfg.release) + rng.uniform(-cfg.release_noise, cfg.release_noise, 3)
    return plan_throw(centre + offset, flight_time, release, rng.uniform(*cfg.wait))


# ---- Bounciness: contact damping <-> coefficient of restitution -----------------


@lru_cache(maxsize=8)
def restitution_table(timestep: float, stiffness: float, impact_speed: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Drop a ball in a tiny scene and return (damping values, measured restitution)."""
    dampings = 2.0 * np.sqrt(stiffness) * np.concatenate([[0.0], np.geomspace(0.005, 1.0, 29)])
    return dampings, np.array([_drop_test(b, timestep, stiffness, impact_speed) for b in dampings])


def _drop_test(damping: float, timestep: float, stiffness: float, impact_speed: float) -> float:
    r = 0.1
    z0 = r + impact_speed**2 / (2 * G)
    model = mujoco.MjModel.from_xml_string(
        f'<mujoco><option timestep="{timestep}" integrator="implicitfast"/><worldbody><geom type="plane" size="1 1 0.1"/>'
        f'<body pos="0 0 {z0}"><freejoint/><geom type="sphere" size="{r}" mass="0.15" priority="1" '
        f'condim="3" solref="{-stiffness} {-damping}"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    v_in, previous = None, 0.0
    for _ in range(int(3.0 / timestep)):
        mujoco.mj_step(model, data)
        if v_in is None and data.ncon > 0:
            v_in = -previous
        elif v_in is not None and data.ncon == 0:
            return float(max(data.qvel[2], 0.0) / v_in)
        previous = data.qvel[2]
    return 0.0


def damping_for_restitution(restitution: float, timestep: float, stiffness: float) -> float:
    dampings, measured = restitution_table(timestep, stiffness)
    order = np.argsort(measured)
    return float(np.interp(restitution, measured[order], dampings[order]))
