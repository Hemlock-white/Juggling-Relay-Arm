"""Inverse kinematics of the catch arm: joint angles that hold the cup upright at a point."""

from __future__ import annotations

import mujoco
import numpy as np

from .scene import Indices

HOME_SEED = np.array([0.0, -0.3, 0.0, -2.2, 0.0, 3.4, 0.8])


class CupIK:
    def __init__(self, model: mujoco.MjModel):
        self.model, self.ids = model, Indices(model)
        self.data = mujoco.MjData(model)
        self.jp, self.jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        self.posture: np.ndarray | None = None

    def cup_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.data.qpos[self.ids.left_q] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)
        return self.data.site_xpos[self.ids.cup_site].copy(), self.data.site_xmat[self.ids.cup_site].reshape(3, 3).copy()

    def _error(self, q: np.ndarray, target: np.ndarray, yaw_weight: float) -> tuple[np.ndarray, np.ndarray]:
        p, r = self.cup_pose(q)
        mujoco.mj_jacSite(self.model, self.data, self.jp, self.jr, self.ids.cup_site)
        jp, jr = self.jp[:, self.ids.left_v], self.jr[:, self.ids.left_v]
        tilt = np.cross(r[:, 2], [0.0, 0.0, 1.0])  # rotation that brings the cup axis upright
        yaw = np.cross(-r[:, 0], [1.0, 0.0, 0.0])[2]  # rotation that points the flange forward
        error = np.concatenate([target - p, 0.3 * tilt[:2], [0.3 * yaw_weight * yaw]])
        jacobian = np.vstack([jp, 0.3 * jr[:2], 0.3 * yaw_weight * jr[2:3]])
        return error, jacobian

    def solve(
        self, target: np.ndarray, q0: np.ndarray, iterations: int = 60, yaw_weight: float = 0.15,
        tolerance: float = 2e-4, *, yaw: float | None = None,
    ) -> np.ndarray:
        """Hold the rim upright. For a directed pour also converge on the specified flange yaw."""
        q = np.array(q0, float)
        lo, hi = self.ids.left_range.T
        posture = q0 if self.posture is None else self.posture
        for _ in range(iterations):
            error, jac = self._error(q, np.asarray(target, float), yaw_weight)
            if yaw is not None:
                r = self.data.site_xmat[self.ids.cup_site].reshape(3, 3)
                error[-1] = 0.3 * yaw_weight * (yaw - np.arctan2(-r[1, 0], -r[0, 0]))
            if np.linalg.norm(error[:5] if yaw is None else error) < tolerance:
                break
            pinv = jac.T @ np.linalg.inv(jac @ jac.T + 1e-5 * np.eye(len(error)))
            step = pinv @ error
            if yaw is None:
                step += (np.eye(7) - pinv @ jac) @ (0.05 * (posture - q))
            limit = 0.25 if yaw is None else 0.1
            q = np.clip(q + np.clip(step, -limit, limit), lo + 0.02, hi - 0.02)
        return q

    def joint_velocity(self, q: np.ndarray, velocity: np.ndarray) -> np.ndarray:
        _, jac = self._error(q, np.zeros(3), 0.15)
        twist = np.concatenate([velocity, np.zeros(3)])
        return jac.T @ np.linalg.inv(jac @ jac.T + 1e-5 * np.eye(len(twist))) @ twist


def find_home(model: mujoco.MjModel, centre: np.ndarray, tries: int = 200, seed: int = 0) -> np.ndarray:
    """Comfortable waiting posture: the random restart that can also reach every corner of the catch area with the
    least joint movement and stays far from the joint limits."""
    ik, rng = CupIK(model), np.random.default_rng(seed)
    lo, hi = ik.ids.left_range.T
    corners = [np.array(centre) + [dx, dy, 0.0] for dx in (-0.12, 0.12) for dy in (-0.12, 0.12)]
    best, best_cost = None, np.inf
    for k in range(tries):
        start = HOME_SEED if k == 0 else rng.uniform(lo, hi)
        q = ik.solve(centre, start, iterations=300, yaw_weight=0.5)
        p, r = ik.cup_pose(q)
        if np.linalg.norm(p - centre) > 1e-3 or r[2, 2] < 0.9999:
            continue
        margin = np.min(np.minimum(q - lo, hi - q))
        moves = []
        for c in corners:
            qc = ik.solve(c, q, iterations=150)
            pc, rc = ik.cup_pose(qc)
            if np.linalg.norm(pc - c) > 1e-3 or rc[2, 2] < 0.9999:
                break
            moves.append(np.max(np.abs(qc - q) / np.array([2.62] * 4 + [5.26, 4.18, 5.26])))
            margin = min(margin, np.min(np.minimum(qc - lo, hi - qc)))
        if len(moves) < 4 or margin < 0.3:
            continue
        cost = max(moves) + 0.05 / margin
        if cost < best_cost:
            best, best_cost = q, cost
    if best is None:
        raise RuntimeError("No arm posture reaches the whole catch area; change CatchConfig.centre")
    return best
