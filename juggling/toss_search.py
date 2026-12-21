"""Find the release pose of the scripted toss (run once; the result is stored in config.TossPlanConfig).

    python -m juggling.toss_search --seconds 240 --workers 6

Random arm poses are scored by how hard the whole toss would work the joints, for the centre and the corners of the
target area. Poses that leave the joint limits or bump into something are dropped.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np

from .config import DEFAULT, WORK_DIR, Config, G
from .toss_plan import GRAVITY, SPEED, Motion, TossArm, plan_toss, release_velocity

VARIANT = os.environ.get("JUGGLING_TOSS_VARIANT", "toss")
""""toss" (Stage 2), "relay2" (relay v2: a juggling arc over the trough) or "relay3" (relay v3: the same arc, thrown from the
Stage 3 box, longer). Set by --variant, read again in every worker."""
ARC = ("relay2", "relay3")
"""The variants with the juggling arc below."""
RISE, SIDEWAYS, FLIGHT = 0.125, 0.30, (0.32, 0.45)
"""Relay v2 and v3 only: the ball rises this far above the release (m), travels at least this far sideways (m), and the flight
time, which follows from the release height, stays in this range (s), inside the Throw Coverage range of 0.30-0.50 s.
A first try asked for a 15 cm rise, 35 cm sideways and 0.45-0.65 s, which needs a release high above the cup where the
arm runs out of joint speed; a sweep over rise and sideways distance (docs/juggling_relay.md, section 9) chose 10 cm and
30 cm. The ball then left the fingers about 18 ms late and rose only 7.6 cm above that point, so the planned rise is now
12.5 cm, for about 10 cm seen."""

MARGIN = 0.10
TORQUE = np.array([87.0] * 4 + [12.0] * 3)
HAND_SPEED = 1.95
"""m/s. The FR3 datasheet allows 2."""


def with_pose(cfg: Config, q, rates, flight_time: float | None = None) -> Config:
    plan = replace(cfg.toss_plan, q_release=tuple(map(float, q)), release_rates=tuple(map(float, rates)))
    return replace(cfg, toss_plan=plan if flight_time is None else replace(plan, flight_time=float(flight_time)))


def targets(cfg: Config) -> list[np.ndarray]:
    c, r = np.array(cfg.toss.target_centre), cfg.toss.target_range
    return [c] + [c + [sx * r, sy * r, 0.0] for sx in (-1, 1) for sy in (-1, 1)]


def ball_position(cfg: Config, x: float = 0.0) -> np.ndarray:
    """The ball at rest against the low wall, ``x`` from the box centre (relay v2: against the trough's end wall)."""
    if VARIANT == "relay2":
        from .relay2_env import pick_spot

        return pick_spot(cfg)
    t = cfg.toss
    return np.array([t.box_centre[0] + x, t.box_centre[1] - t.box_inner[1] / 2 + cfg.ball.radius, 0.0301])


def clearance(arm: TossArm, motion: Motion, cfg: Config, dt: float = 0.01) -> float:
    """Smallest gap between the flying ball and the opening fingers, until the ball has left the hand."""
    t0 = motion.start_of("release") + cfg.toss_plan.window_before
    q, rates, _ = motion(t0)
    origin, velocity = arm.pose(q)[0], arm.jacobian(q)[0] @ rates
    smallest = np.inf
    for t in np.arange(cfg.toss_plan.window_after, 0.5, dt):
        p, r = arm.pose(motion(t0 + t)[0])
        ball = r.T @ (origin + velocity * t + GRAVITY * t * t / 2 - p)
        smallest = min(smallest, min(cfg.toss.finger_speed * t, 0.04 - cfg.ball.radius) - abs(ball[1]))
        if np.hypot(ball[0], ball[2]) > 0.035:
            break
    return float(smallest)


def effort(arm: TossArm, motion: Motion, cfg: Config, dt: float = 0.01) -> tuple[float, float, float, float, float, bool]:
    """Largest share of the joint speed limits, joint acceleration, hand speed and share of the torque limits; how far
    the ball comes too close to a finger; and whether the arm stays inside its joint limits."""
    q, v, a = (np.array(x) for x in zip(*[motion(t) for t in np.arange(0, motion.duration, dt)]))
    inside = bool((q > arm.lo + MARGIN).all() and (q < arm.hi - MARGIN).all())
    tool, torque = [], 0.0
    full, result = np.zeros(arm.model.nv), np.zeros(arm.model.nv)
    for x, acceleration in zip(q, a):
        tool.append(arm.pose(x)[0])
        mujoco.mj_comPos(arm.model, arm.data)
        mujoco.mj_crb(arm.model, arm.data)
        full[arm.ids.right_v] = acceleration
        mujoco.mj_mulM(arm.model, arm.data, result, full)
        torque = max(torque, float(np.abs(result[arm.ids.right_v] / TORQUE).max()))
    hand_speed = float(np.linalg.norm(np.diff(tool, axis=0), axis=1).max() / dt)
    touching = max(0.0, 0.003 - clearance(arm, motion, cfg))
    return float(np.abs(v / SPEED).max()), float(np.abs(a).max()), hand_speed, torque, touching, inside


def collides(arm: TossArm, motion: Motion, left_q: np.ndarray, dt: float = 0.02) -> bool:
    m, d, i = arm.model, arm.data, arm.ids
    d.qpos[i.left_q] = left_q
    d.qpos[i.ball_q : i.ball_q + 3] = [0, 0, 5]
    d.qpos[i.finger_q] = 0.04
    for t in np.arange(0, motion.duration, dt):
        d.qpos[i.right_q] = motion(t)[0]
        mujoco.mj_fwdPosition(m, d)
        if d.ncon:
            return True
    return False


class Scorer:
    def __init__(self):
        from .kinematics import CupIK, find_home
        from .scene import build_spec

        if VARIANT == "relay2":
            from .relay2_env import RELAY2

            self.cfg = RELAY2
        elif VARIANT == "relay3":
            from .relay3_env import RELAY3

            self.cfg = RELAY3
        else:
            self.cfg = DEFAULT
        model = build_spec(self.cfg, "relay" if VARIANT == "relay3" else VARIANT).compile()
        self.arm, self.centre = TossArm(model), np.array(self.cfg.toss.target_centre)
        cup_q, cups = find_home(model, self.centre), CupIK(model)
        self.cup_qs = [cups.solve(t, cup_q, iterations=200) for t in targets(self.cfg)]

    def flight_time(self, q: np.ndarray) -> float:
        """Relay v2: the time to fall from the release to the cup's height after rising RISE above the release."""
        if VARIANT not in ARC:
            return self.cfg.toss_plan.flight_time
        drop = self.centre[2] - self.arm.pose(q)[0][2]
        up = np.sqrt(2 * G * RISE)
        return float((up + np.sqrt(up * up - 2 * G * drop)) / G)

    def velocity(self, q: np.ndarray) -> np.ndarray:
        return release_velocity(self.arm.pose(q)[0], self.centre, self.flight_time(q))

    def turn_fingers(self, q: np.ndarray, v: np.ndarray, margin: float = 0.3) -> np.ndarray | None:
        """Turn the last joint until the fingers open sideways to the throw."""
        r = self.arm.pose(q)[1]
        want = np.cross(r[:, 2], v)
        want /= np.linalg.norm(want)
        turn = np.arctan2(np.cross(r[:, 1], want) @ r[:, 2], r[:, 1] @ want)
        options = [q[6] + turn + k * np.pi for k in (0, -1, 1, -2, 2)]
        options = [o for o in options if self.arm.lo[6] + margin < o < self.arm.hi[6] - margin]
        return np.r_[q[:6], min(options, key=lambda o: abs(o - q[6]))] if options else None

    def arc_ok(self, q: np.ndarray) -> bool:
        """Relay v2: the throw from this release point rises and travels far enough."""
        if VARIANT not in ARC:
            return True
        p = self.arm.pose(q)[0]
        return bool(FLIGHT[0] <= self.flight_time(q) <= FLIGHT[1] and np.hypot(*(self.centre[:2] - p[:2])) >= SIDEWAYS)

    def full_cycles(self, trial: Config, ready: np.ndarray, limit: float) -> np.ndarray | None:
        """Relay v3: the motion the script runs in every cycle (``RelayExpert3``): from the resting pose after a throw, through
        the ready pose, to the ball, then the throw at the cup's waiting point. Checked for the ball at both ends and in the
        middle of its band along the low wall, because the swing from the box is what made relay v2's pose too fast here."""
        from .relay_env import relay_plan_config

        arm, plan = self.arm, relay_plan_config(trial)
        centre, left_q = targets(trial)[0], self.cup_qs[0]
        first = plan_toss(arm, ready, ball_position(trial), centre, trial)
        resting = first(first.duration)[0]
        worst = np.zeros(5)
        for x in (trial.toss.ball_x[0], 0.0, trial.toss.ball_x[1]):
            motion = plan_toss(arm, resting, ball_position(trial, x), centre, plan, via=ready, grasp_from=ready)
            *loads, inside = effort(arm, motion, plan)
            if not inside or loads[0] > limit or collides(arm, motion, left_q):
                return None
            worst = np.maximum(worst, loads)
        return worst

    def __call__(self, q: np.ndarray, rates: np.ndarray, limit: float = 0.95) -> dict | None:
        arm, cfg = self.arm, self.cfg
        if not self.arc_ok(q):
            return None
        trial, ball = with_pose(cfg, q, rates, self.flight_time(q) if VARIANT in ARC else None), ball_position(cfg)
        try:
            ready = arm.grasp(ball + [0, 0, 0.18], q, iterations=400)
            if ready is None:
                return None
            worst = np.zeros(5)
            for target, left_q in zip(targets(cfg), self.cup_qs):
                motion = plan_toss(arm, ready, ball, target, trial)
                *loads, inside = effort(arm, motion, trial)
                if not inside or loads[0] > limit or collides(arm, motion, left_q):
                    return None
                worst = np.maximum(worst, loads)
            if VARIANT == "relay3":
                cycles = self.full_cycles(trial, ready, limit)
                if cycles is None:
                    return None
                worst = np.maximum(worst, cycles)
        except (RuntimeError, np.linalg.LinAlgError):
            return None
        p = arm.pose(q)[0]
        return {
            "share": float(worst[0]), "acceleration": float(worst[1]), "hand_speed": float(worst[2]),
            "torque": float(worst[3]), "touching": float(worst[4]), "release": p.tolist(),
            "q": q.tolist(), "rates": rates.tolist(), "ready": ready.tolist(), "flight_time": trial.toss_plan.flight_time,
        }


def cost(found: dict) -> float:
    """Speed and acceleration, with a steep price for a hand faster than allowed, strained motors or a finger in the way."""
    over = 10 * max(0.0, found["hand_speed"] - HAND_SPEED) + 3 * max(0.0, found["torque"] - 0.6) + 100 * found["touching"]
    return found["share"] + found["acceleration"] / 40 + over


def _refine(job: tuple[int, float, dict]) -> dict:
    """Improve one pose with small random changes."""
    seed, seconds, best = job
    score, rng, start = Scorer(), np.random.default_rng(1000 + seed), time.time()
    size = 0.15
    while time.time() - start < seconds:
        q = score.turn_fingers(np.array(best["q"]) + rng.normal(0, size, 7), score.velocity(np.array(best["q"])), margin=0.15)
        if q is None:
            continue
        rates = score.arm.joint_rates(q, score.velocity(q), np.array(best["rates"]) * rng.uniform(0.8, 1.05) + rng.normal(0, 3 * size, 7))
        y, jr = score.arm.pose(q)[1][:, 1], score.arm.jacobian(q)[1]
        tilt = np.linalg.norm((np.eye(3) - np.outer(y, y)) @ jr @ rates)
        if np.abs(rates / SPEED).max() > 0.95 or tilt > 2.0:
            continue
        found = score(q, rates)
        if found and cost(found) < cost(best):
            best, size = found, min(size * 1.2, 0.2)
        else:
            size = max(size * 0.985, 0.01)
    return best


def _rescore(q: np.ndarray, rates: np.ndarray) -> dict | None:
    score = Scorer()
    q = score.turn_fingers(q, score.velocity(q), margin=0.1)
    return None if q is None else score(q, score.arm.joint_rates(q, score.velocity(q), rates))


def _search(job: tuple[int, float]) -> list[dict]:
    from scipy.optimize import linprog

    seed, seconds = job
    score, rng = Scorer(), np.random.default_rng(seed)
    arm, lo, hi = score.arm, score.arm.lo + 0.3, score.arm.hi - 0.3
    found, start = [], time.time()
    while time.time() - start < seconds:
        q = rng.uniform(lo, hi)
        p, r = arm.pose(q)
        if not (0.40 < p[0] < 0.85 and -0.40 < p[1] < 0.10 and 0.60 < p[2] < 1.2):
            continue
        v = score.velocity(q)
        speed = np.linalg.norm(v)
        if speed > (2.0 if VARIANT in ARC else 1.8) or r[:, 2] @ v / speed < -0.3 or not score.arc_ok(q):
            continue
        q = score.turn_fingers(q, v)
        if q is None:
            continue
        jr, jp = arm.jacobian(q)[::-1]
        y = arm.pose(q)[1][:, 1]
        tilt = (np.eye(3) - np.outer(y, y)) @ jr
        a_ub = np.vstack([np.c_[np.diag(1 / SPEED), -np.ones(7)], np.c_[-np.diag(1 / SPEED), -np.ones(7)], np.c_[tilt, np.zeros(3)], np.c_[-tilt, np.zeros(3)]])
        # Relay v2's arc is harder on the joints than Stage 2's toss, so the first filter is looser; the full check
        # (Scorer) still keeps the whole motion within 95% of the joint speed limits.
        turn, share = (2.0, 0.95) if VARIANT in ARC else (1.5, 0.85)
        best = linprog(np.r_[np.zeros(7), 1], A_ub=a_ub, b_ub=np.r_[np.zeros(14), turn * np.ones(6)], A_eq=np.c_[jp, np.zeros(3)], b_eq=v, bounds=[(None, None)] * 7 + [(0, None)], method="highs")
        if best.success and best.x[7] < share and (good := score(q, best.x[:7])):
            found.append(good)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=240)
    parser.add_argument("--refine-seconds", type=float, default=200)
    parser.add_argument("--workers", type=int, default=3, help="Each needs about 0.7 GB of memory.")
    parser.add_argument("--refine-jobs", type=int, default=6, help="How many of the best poses to refine.")
    parser.add_argument("--start-from", type=Path, help="JSON list of poses ({q, rates}) to refine as well.")
    parser.add_argument("--variant", choices=("toss", "relay2", "relay3"), default="toss")
    parser.add_argument("--out", help="File name in results/ (default: toss_search.json or toss_search_<variant>.json).")
    args = parser.parse_args()
    out = WORK_DIR / "results" / (args.out or ("toss_search.json" if args.variant == "toss" else f"toss_search_{args.variant}.json"))
    if args.out and out.exists():
        raise SystemExit(f"{out} exists; choose another --out")
    os.environ["JUGGLING_TOSS_VARIANT"] = args.variant  # the spawned workers read it when they import this module
    with mp.get_context("spawn").Pool(args.workers) as pool:
        found = [f for part in pool.map(_search, [(k, args.seconds) for k in range(args.workers)]) for f in part]
        if args.start_from:
            given = [(np.array(g["q"]), np.array(g["rates"])) for g in json.loads(args.start_from.read_text())]
            found += [f for f in pool.starmap(_rescore, given) if f]
        found.sort(key=cost)
        print(f"{len(found)} usable poses; refining the best", flush=True)
        if not found:
            raise SystemExit("No usable pose found")
        jobs = [(k, args.refine_seconds, found[k % len(found)]) for k in range(args.refine_jobs)]
        found = sorted(pool.map(_refine, jobs, chunksize=1), key=cost)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=1))
    print(f"Best saved to {out}")
    for f in found[:8]:
        print({k: np.round(v, 2).tolist() for k, v in f.items()})


if __name__ == "__main__":
    main()
