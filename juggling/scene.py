"""Build the scene: FR3 Duo (two arms), the cup, the ball, a table, lights and two cameras.

The robot and gripper come from MuJoCo Menagerie (Apache-2.0, see get_assets.sh). Everything else is made here from
basic shapes; no Entry Level asset is used.
"""

from __future__ import annotations

import math
from dataclasses import replace

import mujoco
import numpy as np

from .config import DEFAULT, LEFT_JOINTS, MENAGERIE_DIR, RIGHT_JOINTS, Config
from .throws import damping_for_restitution

BALL_RGBA = [1.0, 0.75, 0.35, 1.0]
CUP_RGBA = [0.15, 0.45, 0.75, 1.0]
BOX_RGBA = [0.45, 0.30, 0.20, 1.0]
RIGHT_PARK = (-0.9, -0.6, 0.0, -2.2, 0.0, 1.8, 0.785)
"""The toss arm does nothing in Stage 1; it waits here, away from the ball's path."""


def _add_cup(flange: mujoco.MjsBody, cfg: Config) -> None:
    cup = cfg.cup
    # Cup frame: z is the cup axis (up when the flange points forward), origin at the centre of the rim.
    body = flange.add_body(name="cup", pos=[0, 0, cup.forward], quat=[math.sqrt(0.5), 0, math.sqrt(0.5), 0])
    body.add_site(name="cup_rim", pos=[0, 0, 0], size=[0.003] * 3, group=4)
    common = dict(rgba=CUP_RGBA, friction=[0.8, 0.01, 0.001], group=2)
    geoms = cup.panels + 2
    taper = math.atan2(cup.rim_radius - cup.bottom_radius, cup.depth)
    slant = math.hypot(cup.rim_radius - cup.bottom_radius, cup.depth)
    middle = (cup.rim_radius + cup.bottom_radius) / 2 + cup.wall / 2
    for k in range(cup.panels):
        a = 2 * math.pi * k / cup.panels
        half_width = (cup.rim_radius + cup.wall) * math.tan(math.pi / cup.panels) * 1.05
        quat_z = np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])
        quat_y = np.array([math.cos(taper / 2), 0, math.sin(taper / 2), 0])
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, quat_z, quat_y)
        body.add_geom(
            name=f"cup_wall_{k}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[cup.wall / 2, half_width, slant / 2],
            pos=[middle * math.cos(a), middle * math.sin(a), -cup.depth / 2], quat=quat, mass=cup.mass / geoms, **common,
        )
    body.add_geom(
        name="cup_bottom", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[cup.bottom_radius + cup.wall, cup.wall / 2, 0],
        pos=[0, 0, -cup.depth - cup.wall / 2], mass=cup.mass / geoms, **common,
    )
    reach = cup.forward - cup.bottom_radius
    body.add_geom(
        name="cup_handle", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.008, 0.012, reach / 2],
        pos=[cup.bottom_radius + reach / 2, 0, -cup.depth + 0.02], quat=[math.sqrt(0.5), 0, math.sqrt(0.5), 0],
        mass=cup.mass / geoms, contype=0, conaffinity=0, **common,
    )


def _add_box(world: mujoco.MjsBody, cfg: Config) -> None:
    """An open tray whose floor slopes towards -y, so the ball rolls back to the same wall every time."""
    t = cfg.toss
    (cx, cy), (lx, ly), w = t.box_centre, t.box_inner, t.box_wall
    body = world.add_body(name="box", pos=[cx, cy, 0])
    common = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=BOX_RGBA, friction=[0.8, 0.01, 0.001], group=2)
    rise, half = math.sin(t.box_slope) * ly / 2, 0.004
    body.add_geom(
        name="box_floor", size=[lx / 2, ly / 2 / math.cos(t.box_slope) + w, half], pos=[0, 0, t.box_floor + rise - half],
        quat=[math.cos(t.box_slope / 2), math.sin(t.box_slope / 2), 0, 0], **common,
    )
    if t.box_wall_above_floor is not None:
        # Relay v3: walls whose tops follow the floor. The low and high walls are level; the side walls are turned like the
        # floor. The low end (where the ball is picked) looks as with the Stage 3 box when the height above the floor matches.
        h, s = t.box_wall_above_floor, t.box_slope
        for name, y, floor in (("low", -ly / 2 - w / 2, t.box_floor), ("high", ly / 2 + w / 2, t.box_floor + 2 * rise)):
            top = floor + h
            body.add_geom(name=f"box_{name}", size=[lx / 2 + w, w / 2, top / 2], pos=[0, y, top / 2], **common)
        length = ly / math.cos(s)
        for name, sign in (("left", -1), ("right", 1)):
            # A slab turned about x, its top edge h above the floor's top surface, reaching down below the floor.
            depth = h + 0.02
            centre_z = t.box_floor + rise + h - depth / 2 * math.cos(s)
            body.add_geom(name=f"box_{name}", size=[w / 2, length / 2, depth / 2], pos=[sign * (lx / 2 + w / 2), 0, centre_z],
                          quat=[math.cos(s / 2), math.sin(s / 2), 0, 0], **common)
        return
    top = t.box_floor + 2 * rise + t.box_wall_height
    for name, size, pos in (
        ("low", [lx / 2 + w, w / 2], [0, -ly / 2 - w / 2]), ("high", [lx / 2 + w, w / 2], [0, ly / 2 + w / 2]),
        ("left", [w / 2, ly / 2], [-lx / 2 - w / 2, 0]), ("right", [w / 2, ly / 2], [lx / 2 + w / 2, 0]),
    ):
        body.add_geom(name=f"box_{name}", size=[*size, top / 2], pos=[*pos, top / 2], **common)


def _extended_box(spec: mujoco.MjSpec, cfg: Config) -> None:
    """Keep the entire original low end. Extend its inclined plane under the offset catch region."""
    t = cfg.toss
    start, bend, shift = t.box_offset
    (cx, cy), (width, length) = t.box_centre, t.box_inner
    low, high = cy - length / 2, cy + length / 2
    mid = (low + start) / 2
    original = replace(t, box_centre=(cx, mid), box_inner=(width, start - low), box_offset=None)
    _add_box(spec.worldbody, replace(cfg, toss=original))
    body = spec.body("box")
    w, s, h = t.box_wall, t.box_slope, t.box_wall_above_floor
    # Continue the exact top plane of the original rotated slab, including its thickness.
    slab = spec.geom("box_floor")
    z_mid = slab.pos[2] + slab.size[2] / math.cos(s)
    edge = mid + slab.size[1] * math.cos(s) - slab.size[2] * math.sin(s)

    def floor(y):
        return z_mid + (y - mid) * math.tan(s)

    wall = spec.geom("box_high")
    half = (floor(high) + h) / 2
    wall.pos = [shift, high - mid + w / 2, half]
    wall.size[2] = half

    # The two long walls and floor each continue through two convex sections.
    # Only the floor starts at the slab edge, which extends a little past the old high wall.
    for label, x0, x1, top in (
        ("floor", -width / 2, width / 2, 0.0),
        ("left", -width / 2 - w, -width / 2, h),
        ("right", width / 2, width / 2 + w, h),
    ):
        for k, (a, b) in enumerate(((edge if label == "floor" else start, bend), (bend, high))):
            name = f"box_{label}_extension_{k}"
            vertices = [
                [t.box_x(y) - cx + x, y - mid, floor(y) + z] for y in (a, b) for x in (x0, x1) for z in (-0.008, top)
            ]
            spec.add_mesh(name=name, uservert=np.ravel(vertices).tolist())
            body.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=name,
                rgba=BOX_RGBA,
                friction=[0.8, 0.01, 0.001],
                group=2,
            )


def build_spec(cfg: Config = DEFAULT, task: str = "catch") -> mujoco.MjSpec:
    """``task`` is "catch" (Stage 1), "toss" (Stage 2: adds the box, a stronger grip and wider cameras) or "relay"
    (Stage 3: as "toss", but the second camera looks from the side, where the ball's place in the box is easy to see; it
    keeps the name "overhead" so that the recorder and trainer stay the same)."""
    spec = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / "franka_fr3_duo" / "fr3_duo.xml"))
    spec.modelname = "juggling_relay"
    spec.option.timestep = cfg.sim.timestep
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for key in list(spec.keys):
        spec.delete(key)
    for body in spec.bodies:
        if "fr3v2" in body.name:
            body.gravcomp = 1.0  # the real controller also cancels the arm's own weight

    hand = mujoco.MjSpec.from_file(str(MENAGERIE_DIR / "franka_emika_panda" / "hand.xml"))
    for key in list(hand.keys):
        hand.delete(key)
    for body in hand.bodies:
        body.gravcomp = 1.0
    site = spec.site("right_attachment_site")
    site.quat = [math.cos(math.pi / 8), 0, 0, -math.sin(math.pi / 8)]
    if task == "v3twoball":
        # World bit 1, balls 2, gripper 4. The pushed ball can ignore just the opening hand.
        for geom in hand.geoms:
            if geom.contype:
                geom.contype, geom.conaffinity = 4, 1 | 4
    spec.attach(hand, prefix="toss_", site=site)
    _add_cup(spec.body("left_fr3v2_link8"), cfg)

    world = spec.worldbody
    spec.add_texture(
        name="table", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=[0.16, 0.18, 0.20], rgb2=[0.16, 0.18, 0.20], width=32, height=32,
    )
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.8, 0.9, 0.02], pos=[0.5, 0, -0.02], rgba=[0.16, 0.18, 0.20, 1],
    )
    world.add_geom(name="backdrop", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01, 2.0, 1.5], pos=[-0.6, 0, 1.0], rgba=[0.12, 0.13, 0.16, 1], contype=0, conaffinity=0)
    world.add_light(name="key_light", pos=[1.0, -0.6, 2.0], dir=[-0.4, 0.3, -1.0], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.7] * 3, castshadow=False)
    spec.visual.headlight.ambient = [0.35] * 3
    spec.visual.headlight.diffuse = [0.25] * 3
    spec.visual.headlight.specular = [0.0] * 3
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960

    b = cfg.ball
    balls = [("ball", BALL_RGBA)]
    if task == "v3twoball":
        balls.append(("ball_b", [0.18, 0.94, 0.47, 1.0]))
    for name, colour in balls:
        ball = world.add_body(name=name, pos=list(cfg.catch.release))
        ball.add_freejoint(name=f"{name}_joint")
        sphere = ball.add_geom(
            name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[b.radius, 0, 0], mass=b.mass, rgba=colour, priority=1, condim=6,
            friction=[0.6, 0.005, 0.002], solref=[-b.contact_stiffness, -damping_for_restitution(b.restitution, cfg.sim.timestep, b.contact_stiffness)],
        )

        if task == "v3twoball":
            sphere.contype, sphere.conaffinity = 2, 1 | 2 | 4

    if task in ("toss", "relay", "v3twoball"):
        if cfg.toss.box_offset is None:
            _add_box(world, cfg)
        else:
            _extended_box(spec, cfg)
        spec.body("toss_hand").add_site(name="toss_tcp", pos=[0, 0, cfg.toss.tcp], size=[0.004] * 3, group=4)
        # Position control in metres of finger travel, strong enough to hold the ball during the swing.
        grip = spec.actuator("toss_actuator8")
        stiffness = 5000.0
        grip.gainprm[0], grip.biasprm[1], grip.biasprm[2] = stiffness, -stiffness, -100.0
        grip.ctrlrange, grip.forcerange = [-0.04, 0.04], [-2 * cfg.toss.grip_force, 2 * cfg.toss.grip_force]
        _add_camera(world, "front", position=[2.15, 0.0, 1.25], target=[0.55, 0.0, 0.45], fovy=44)
        if task in ("relay", "v3twoball"):
            _add_camera(world, "overhead", position=[0.62, -1.45, 1.30], target=[0.58, 0.02, 0.32], fovy=48)
        else:
            _add_camera(world, "overhead", position=[0.62, 0.02, 2.05], target=[0.60, 0.02, 0.3], fovy=34)
        _add_camera(world, "video", position=[2.05, -1.15, 1.15], target=[0.45, -0.02, 0.50], fovy=44)
        return spec

    cx, cy, cz = cfg.catch.centre
    look = np.array([cx, (cy + cfg.catch.release[1]) / 2, (cz + cfg.catch.release[2]) / 2])
    _add_camera(world, "front", position=look + [1.45, 0.0, 0.15], target=look + [0, 0, 0.10], fovy=46)
    _add_camera(world, "overhead", position=look + [0.02, 0.0, 1.45], target=look, fovy=36)
    _add_camera(world, "video", position=[2.05, -1.15, 1.15], target=[0.42, 0.05, 0.68], fovy=40)
    return spec


def _add_camera(world, name: str, position, target, fovy: float) -> None:
    position, target = np.asarray(position, float), np.asarray(target, float)
    z = position - target
    z /= np.linalg.norm(z)
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 0.05:
        x = np.array([0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).flatten())
    world.add_camera(name=name, pos=position, quat=quat, fovy=fovy)


class Indices:
    """Where things are in qpos/qvel/ctrl."""

    def __init__(self, model: mujoco.MjModel):
        joint = lambda n: model.joint(n)
        self.left_q = np.array([joint(n).qposadr[0] for n in LEFT_JOINTS])
        self.left_v = np.array([joint(n).dofadr[0] for n in LEFT_JOINTS])
        self.left_u = np.array([model.actuator(n).id for n in LEFT_JOINTS])
        self.left_range = np.array([joint(n).range for n in LEFT_JOINTS])
        self.right_q = np.array([joint(n).qposadr[0] for n in RIGHT_JOINTS])
        self.right_v = np.array([joint(n).dofadr[0] for n in RIGHT_JOINTS])
        self.right_u = np.array([model.actuator(n).id for n in RIGHT_JOINTS])
        self.right_range = np.array([joint(n).range for n in RIGHT_JOINTS])
        self.finger_q = np.array([joint(f"toss_finger_joint{k}").qposadr[0] for k in (1, 2)])
        self.grip_u = model.actuator("toss_actuator8").id
        self.ball_q = int(joint("ball_joint").qposadr[0])
        self.ball_v = int(joint("ball_joint").dofadr[0])
        self.ball_body = model.body("ball").id
        self.ball_geom = model.geom("ball").id
        self.cup_site = model.site("cup_rim").id
        self.light = model.light("key_light").id
