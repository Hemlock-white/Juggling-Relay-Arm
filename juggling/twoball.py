"""Overlapping relay on the round 3 tray. A is amber, B is green."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .relay3_env import TWO_BALL, RelayExpert3
from .relay_env import RelayEnv
from .toss_plan import SPEED, Quintic, Table, plan_toss


@dataclass
class Ball:
    """Live position and velocity views, independent state machine and current log entry."""

    name: str
    geom: int
    pos: np.ndarray
    vel: np.ndarray
    v: int
    lane: float
    phase: str = "box"
    cycles: int = 0
    in_cup: int = 0
    still: int = 0
    failure: str | None = None
    throw: dict | None = None
    previous_z: float = 0.0


class TwoBallEnv(RelayEnv):
    """Track both bodies even while the script targets just one of them.

    active selects the toss and catch feedback source. It can change during
    catch verification. The previous ball keeps its own cup and return counters.
    """

    TASK = "v3twoball"

    def __init__(self, cfg=TWO_BALL, render=True):
        super().__init__(cfg, render)
        m = self.model
        self.ball_geoms = [m.geom(name).id for name in ("ball", "ball_b")]
        self.floor_geoms = {g for g in range(m.ngeom) if m.geom(g).name.startswith("box_floor")}
        self.low_wall = m.geom("box_low").id
        self.parts = []
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if name.startswith(("right_", "toss_")):
                name = "hand" if g in self.hand_geoms else "right"
            elif name.startswith("left_"):
                name = "left"
            self.parts.append(name)
        self.speed_indices = np.array([self.ids.left_v, self.ids.right_v])

    def _fingers_solid(self, solid):
        # Keep ball-ball, arm-arm and all contacts with the returning ball enabled even on pushes.
        if solid:
            self.model.geom_conaffinity[self.ball_geoms] |= 4
            self.ghost_until = None
        else:
            self.model.geom_conaffinity[self.balls[self.active].geom] &= ~4
            self.ghost_until = self.time + self.cfg.relay.pass_through

    def _place_balls(self):
        m, d = self.model, self.data
        self.balls = []
        # Mirror the sampled offset so lighting, joint noise and pushes use the same RNG stream as v3.
        distance = 0.054 + self.ball_x / 12
        for label, name, sign in (("A", "ball", -1), ("B", "ball_b", 1)):
            joint = m.joint(name + "_joint")
            q, v = joint.qposadr[0], joint.dofadr[0]
            self.ball_x = sign * distance
            d.qpos[q : q + 7] = [*self.ball_rest(), 1, 0, 0, 0]
            self.balls.append(Ball(label, m.geom(name).id, d.xpos[m.body(name).id], d.qvel[v : v + 3], v, sign * 0.05))
        self.by_geom = {b.geom: b for b in self.balls}

    def _new_cycle(self):
        self.active = 0
        self.phase = "box"
        self.contacts = Counter()
        self.peaks = np.zeros((2, 7))
        self.pick_start = self.time
        self.cup_due = None
        self.pick_pos = self.balls[0].pos.tolist()
        self.starts = {b.name: b.pos.tolist() for b in self.balls}
        self.cup_travel = 0.0
        self.previous_rim = self.cup_position
        self.entries = 0

    def step(self, action):
        obs, done, info = super().step(action)
        info["balls"] = {b.name: {"cycles": b.cycles, "phase": b.phase, "failure": b.failure} for b in self.balls}
        return obs, done, info

    def inside(self, b):
        d, site, cup = self.data, self.ids.cup_site, self.cfg.cup
        local = d.site_xmat[site].reshape(3, 3).T @ (b.pos - d.site_xpos[site])
        return bool(-cup.depth - 0.005 < local[2] < 0 and np.hypot(*local[:2]) < cup.rim_radius)

    def fail(self, b, why):
        if b.failure is None:
            b.failure = why
        if not self.failure:
            self.failure = f"{b.name}: {why}"

    def _release(self, b):
        other = self.balls[1 - self.active]
        if len(self.pushes) <= len(self.log):
            self.pushes.append(self.rng.uniform(-self.gust, self.gust, 2) if self.gust else np.zeros(2))
        self.push = self.pushes[len(self.log)]
        self._push(b.pos, b.v)
        b.phase = "flying"
        rolling = (
            other.phase == "returning" and "wall" not in other.throw and other.vel[1] < -0.02 and other.pos[2] < 0.06
        )
        playing = bool(other.phase == "caught" or rolling)
        b.throw = dict(
            ball=b.name,
            release=self.time,
            origin=b.pos.tolist(),
            rise=0.0,
            push=self.push.tolist(),
            other_phase=other.phase,
            other_speed=float(np.linalg.norm(other.vel)),
            other_pos=other.pos.tolist(),
            overlap=playing,
            cup_due=self.cup_due,
            pick_start=self.pick_start,
            pick_pos=self.pick_pos,
            other_in_play_s=self.time - other.throw["entered"] if playing else 0.0,
        )
        self.log.append(b.throw)

    def _contacts(self):
        """Check the physics contacts and return whether the selected ball touches the grasping hand."""

        held = False
        for c in self.data.contact:
            g, h = c.geom1, c.geom2
            if h in self.by_geom:
                g, h = h, g
            a, part = self.parts[g], self.parts[h]
            if g in self.by_geom:
                b = self.by_geom[g]
                if part == "hand" and b is self.balls[self.active] and b.phase in ("box", "held"):
                    held = True
                    continue
                if part == "box" and b.phase == "flying":
                    # A missed throw can now land in the tray. Only a confirmed catch
                    # can transition to returning, even when the ball rolls to the wall.
                    self.fail(b, "missed catch")
                if b.phase == "returning" and h in self.floor_geoms and "impact" not in b.throw:
                    b.throw.update(impact=b.pos.tolist(), impact_time=self.time, rebound=0.0)
                if h == self.low_wall and b.phase == "returning" and "wall" not in b.throw:
                    b.throw["wall"] = self.time
                    if self.log[-1] is not b.throw and self.log[-1]["overlap"]:
                        self.log[-1]["overlap_s"] = self.time - self.log[-1]["release"]
                if part == "box" or (part == "cup" and b.phase in ("flying", "caught")):
                    continue
                if h in self.by_geom:
                    self.fail(b, "ball-ball collision")
                    self.fail(self.by_geom[h], "ball-ball collision")
                elif part in ("hand", "right", "left", "cup"):
                    self.fail(b, "ball-arm collision")
            elif not (
                {a, part} & {"hand", "right"}
                and {a, part} & {"cup", "left", "box"}
                or {a, part} & {"cup", "left"}
                and "box" in (a, part)
            ):
                continue
            self.contacts[" / ".join(sorted((a, part)))] += 1
        return held

    def _track_ball(self):
        self.peaks = np.maximum(self.peaks, np.abs(self.data.qvel[self.speed_indices]) / SPEED)
        held = self._contacts()
        for returning in self.balls:
            if returning.phase == "returning" and "impact" in returning.throw:
                # Height relative to the inclined plane at first contact, not world z.
                hit = returning.throw["impact"]
                gap = returning.pos[2] - hit[2] - (returning.pos[1] - hit[1]) * np.tan(self.cfg.toss.box_slope)
                returning.throw["rebound"] = max(returning.throw["rebound"], float(gap))
        b = self.balls[self.active]
        if b.phase == "box" and held and b.pos[2] > self.lifted_above:
            b.phase = "held"
        elif b.phase == "held" and not held:
            self._release(b)
        if self.ghost_until is not None and self.time >= self.ghost_until:
            self._fingers_solid(True)
        if b.phase == "flying":
            t = b.throw
            t["rise"] = max(t["rise"], float(b.pos[2] - t["origin"][2]))
            if (
                t["cup_due"] is not None
                and "ready" not in t
                and np.linalg.norm(self.cup_position - self.target) < 0.005
            ):
                t["ready"] = self.time
            if "flight" not in t and b.previous_z >= self.target[2] > b.pos[2]:
                fraction = (self.target[2] - b.pos[2]) / (b.previous_z - b.pos[2])
                landing = b.pos[:2] - fraction * self.cfg.sim.timestep * b.vel[:2]
                t.update(flight=self.time - t["release"], sideways=float(np.linalg.norm(landing - t["origin"][:2])))
        b.previous_z = b.pos[2]

    def _track_cycle(self):
        dt = self.cfg.sim.control_dt
        rim = self.cup_position
        self.cup_travel += float(np.linalg.norm(rim - self.previous_rim))
        self.previous_rim = rim
        for b in self.balls:
            b.in_cup = b.in_cup + 1 if self.inside(b) else 0
            x, y, z = b.pos
            centre = self.cfg.toss.box_x(y)
            in_box = abs(x - centre) < self.cfg.toss.box_inner[0] / 2 and self.box_low[1] < y < self.box_high[1]
            if z < 0 or not (-0.3 < x < 1.3 and -0.9 < y < 0.9):
                self.fail(b, "ball off the table")
            elif b.phase == "flying":
                if b.in_cup == 1:
                    b.throw.update(
                        entered=self.time,
                        catch_rim=rim.tolist(),
                        catch_ball=b.pos.tolist(),
                        travel=self.cup_travel if self.entries else None,
                    )
                    self.entries += 1
                    self.cup_travel = 0.0
                if b.in_cup * dt >= self.cfg.catch.hold_time:
                    b.phase = "caught"
                    b.throw["caught"] = self.time
                elif (not b.in_cup and z < self.target[2] - 0.15) or self.time - b.throw["release"] > 1.5:
                    self.fail(b, "missed catch")
            elif b.phase == "caught" and not b.in_cup:
                if "exit" not in b.throw:
                    b.throw.update(exit=b.pos.tolist(), exit_rim=rim.tolist(), exit_time=self.time)
                if np.linalg.norm(b.pos - rim) > 0.09:
                    b.phase = "returning"
                    b.throw["out"] = self.time
            elif b.phase == "returning":
                if "impact" in b.throw and not in_box:
                    self.fail(b, "ball left the box")
                b.still = b.still + 1 if in_box and z < 0.06 and np.linalg.norm(b.vel) < 0.02 else 0
                if b.still * dt >= 0.2:
                    if abs(x - self.cfg.toss.box_centre[0]) > 0.06 or "wall" not in b.throw:
                        self.fail(b, "outside pick band")
                        continue
                    b.throw.update(end=self.time, stop=b.pos.tolist())
                    b.phase, b.still = "box", 0
                    b.cycles += 1
            elif b.phase == "box" and b is self.balls[self.active] and self.time - self.pick_start > 5:
                self.fail(b, "failed pick")
            if b.phase in ("box", "returning") and z < 0.06 and not in_box:
                self.fail(b, "ball left the box")
            if b.phase == "box" and z < 0.06 and abs(x - self.cfg.toss.box_centre[0]) > 0.06:
                self.fail(b, "outside pick band")
        self.cycles = min(b.cycles for b in self.balls)
        self.phase = self.balls[self.active].phase
        if self.steps * dt >= self.cfg.relay.time_limit and not self.failure:
            for b in self.balls:
                if b.cycles < self.cfg.relay.cycles_needed:
                    self.fail(b, "time limit")
            self._fingers_solid(True)


def rest(q):
    return q, np.zeros(7), np.zeros(7)


class TwoBallExpert(RelayExpert3):
    """Use the cup plan as a clock for the next pickup. Both motions run independently."""

    def __init__(self, env, catch=True):
        super().__init__(env, practice=0, catch=catch)

    def reset(self):
        self.left_q = self.env.data.ctrl[self.env.ids.left_u].copy()
        self.return_motion = None
        self._pick(0, self.env.time)

    def _pick(self, index, start):
        env = self.env
        b = env.balls[index]
        env.active, env.pick_start, env.phase = index, start, b.phase
        self.history, self.cup_ref = [], None
        env.pick_pos = b.pos.tolist()
        self.t0 = start
        ready = np.array(self.cfg.toss_plan.q_ready)
        self.motion = plan_toss(
            self.arm, env.data.ctrl[env.ids.right_u].copy(), b.pos, env.target, self.cfg, via=ready, grasp_from=ready
        )
        self.release_at = self.motion.start_of("release")

    def _plan_return(self):
        env, r = self.env, self.cfg.relay
        point = np.array(r.tip_point)
        point[0] += env.balls[env.active].lane
        go = self._straight(env.data.ctrl[env.ids.left_u].copy(), point, r.move)
        above = go.q[-1]
        tipped = above + np.r_[np.zeros(6), r.tip_angle]
        self.waiting = env.cup_waiting
        # Simultaneously retract and untip. Trapezoid, with linear ramps at each end.
        duration, ramp = 0.56, 0.14
        t = np.linspace(0, duration, round(duration / 0.01) + 1)
        s = (
            t
            - ramp / 2
            + np.maximum(ramp - t, 0) ** 2 / (2 * ramp)
            - np.maximum(t - duration + ramp, 0) ** 2 / (2 * ramp)
        ) / (duration - ramp)
        back = Table(tipped + s[:, None] * (self.waiting - tipped), 0.01)
        self.return_motion = [
            go,
            Quintic(r.tip, rest(above), rest(tipped)),
            Quintic(r.pour, rest(tipped), rest(tipped)),
            back,
        ]
        self.return_t0 = env.time
        env.cup_due = env.time + sum(s.duration for s in self.return_motion)
        env.balls[env.active].throw.update(
            move=env.time,
            tip=env.time + go.duration,
            tip_point=point.tolist(),
            back=env.cup_due - duration,
            due=env.cup_due,
        )

    opening_lead = 0.08

    def _pick_time(self):
        return self.env.cup_due - self.opening_lead - self.release_at

    def _can_start_pick(self, b):
        return b.phase == "caught"

    def action(self):
        env = self.env
        b = env.balls[env.active]
        if self.returned:
            self.return_motion = None
            self.left_q = self.waiting.copy()
        if self.return_motion is None and b.phase == "flying" and b.in_cup >= 3:
            self._plan_return()
        if self.return_motion and env.time - self.t0 >= self.motion.duration - 1e-9 and self._can_start_pick(b):
            other = env.balls[1 - env.active]
            if other.phase != "box":
                env.fail(other, "return not ready for pickup")
            else:
                # Open before the cup gets home, leaving the rest of the flight for push feedback.
                # Both pickups use the same segment durations. Never skip past the start of a move.
                self._pick(1 - env.active, max(env.time, self._pick_time()))
            b = env.balls[env.active]
        self.history.append((b.pos.copy(), b.vel.copy()))
        right, grip = self._toss_action()
        left = self._return_action() if self.return_motion else self._catch_action()
        return np.r_[left, right, grip]


class PourExpert(TwoBallExpert):
    """Settle at the waiting point, aim the pour down the tray, then rotate about the rim."""

    def reset(self):
        super().reset()
        self.above = self.env.cup_ik.solve(
            self.env.target, self.env.cup_waiting, yaw=-0.36, yaw_weight=1.0, tolerance=1e-7
        )

    def _can_start_pick(self, b):
        # The catch is still being verified when braking ends. Its independent timer
        # must continue even after the gripper starts working on the next ball.
        if self.env.time < self._pick_time() - 1e-9:
            return False
        other = self.env.balls[1 - self.env.active]
        if other.phase == "returning" and self.env.time < self._pick_time() + 0.3:
            return False  # target the measured stop, even if it costs the next overlap
        return b.phase == "caught" or (b.phase == "flying" and b.in_cup >= 3)

    def _plan_return(self):
        env, r = self.env, self.cfg.relay
        q = self.above
        tipped = q + np.r_[np.zeros(6), r.tip_angle]
        self.waiting = env.cup_waiting
        start = env.data.ctrl[env.ids.left_u].copy()
        # Align the end of untipping with the next opening. Allow time for the previous
        # throw's brake after cup entry. Hold upright until the pickup is under way.
        back = 1.06
        duration = self.release_at + 0.30 + self.opening_lead
        hold = duration - r.move - r.tip - r.pour - back
        self.return_motion = [
            Quintic(r.move, rest(start), rest(q)),
            Quintic(hold, rest(q), rest(q)),
            Quintic(r.tip, rest(q), rest(tipped)),
            Quintic(r.pour, rest(tipped), rest(tipped)),
            Quintic(back, rest(tipped), rest(self.waiting)),
        ]
        self.return_t0 = env.time
        env.cup_due = env.time + duration
        env.balls[env.active].throw.update(
            move=env.time,
            tip=env.time + r.move + hold,
            tip_point=env.target.tolist(),
            back=env.cup_due - back,
            due=env.cup_due,
        )
