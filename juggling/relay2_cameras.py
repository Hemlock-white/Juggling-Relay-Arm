"""Relay v2 camera candidates: what each sees, and how often it sees the ball (segmentation, >= 5 pixels at 320x240),
over one pushed scripted run (seed 20000, Stage 3 toss, 3 cycles). Writes a picture sheet (ball on the pad, mid-flight,
in the cup) to the given path.

    python -m juggling.relay2_cameras relay2_camera_candidates.png

Ball states: "flight", "trough/pad" (rolling down or waiting to be picked), "in cup", "held" (in the gripper).
"""
import sys, numpy as np, mujoco
from dataclasses import replace
from PIL import Image, ImageDraw
from juggling.config import DEFAULT
from juggling.relay2_env import RELAY2, RelayEnv2
from juggling.relay2_expert import RelayExpert2

CANDIDATES = {  # name: (position, target, fovy)
    "A  Stage 3 side camera (left)": ([0.62, -1.45, 1.30], [0.58, 0.02, 0.32], 48),
    "B  v2 'side' now (right, high)": ([0.66, 1.00, 1.90], [0.62, 0.02, 0.50], 55),
    "C  mirror of A (right)": ([0.62, 1.45, 1.30], [0.58, -0.02, 0.32], 48),
    "D  front-right-top corner": ([1.55, 1.15, 1.45], [0.60, 0.00, 0.45], 50),
}

def free(pos, target):
    pos, target = np.array(pos, float), np.array(target, float)
    f = target - pos; dist = np.linalg.norm(f); f /= dist
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = target; c.distance = dist
    c.azimuth, c.elevation = np.degrees(np.arctan2(f[1], f[0])), np.degrees(np.arcsin(f[2]))
    return c

env = RelayEnv2(replace(RELAY2, toss_plan=DEFAULT.toss_plan), render=False)
expert = RelayExpert2(env)
m, d, i = env.model, env.data, env.ids
cams = {k: (free(p, t), fov) for k, (p, t, fov) in CANDIDATES.items()}
seg = mujoco.Renderer(m, 240, 320); seg.enable_segmentation_rendering()
rgb = mujoco.Renderer(m, 300, 400)
counts = {k: {} for k in cams}
shots = {"ball on the pad": None, "mid-flight": None, "in the cup": None}
pictures = {k: {} for k in cams}

def snap(moment):
    for k, (c, fov) in cams.items():
        m.vis.global_.fovy = fov
        rgb.update_scene(d, c); pictures[k][moment] = rgb.render().copy()

env.reset(20000, gust=0.08); expert.reset()
done, flying_since = False, None
while not done and env.cycles < 3:
    held = env.phase == "held"
    cup = env.phase == "caught" or (env.phase in ("flying", "returning") and env._near_cup())
    state = "held" if held else "in cup" if cup else "flight" if env.phase == "flying" else "trough/pad"
    for k, (c, fov) in cams.items():
        m.vis.global_.fovy = fov
        seg.update_scene(d, c); ids = seg.render()
        vis = int(((ids[..., 0] == i.ball_geom) & (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum()) >= 5
        n = counts[k].setdefault(state, [0, 0]); n[0] += vis; n[1] += 1
    if env.cycles == 1:
        if env.phase == "box" and "ball on the pad" not in pictures[next(iter(cams))]:
            snap("ball on the pad")
        if env.phase == "flying" and not cup:
            flying_since = flying_since if flying_since is not None else env.time
            if env.time - flying_since >= 0.15 and "mid-flight" not in pictures[next(iter(cams))]:
                snap("mid-flight")
        if cup and "in the cup" not in pictures[next(iter(cams))]:
            snap("in the cup")
    _, done, _ = env.step(expert.action())
print("run:", env.cycles, "cycles", env.failure)
for k, c in counts.items():
    print(k, {s: f"{v}/{n} ({100 * v / n:.0f}%)" for s, (v, n) in c.items()})
moments = list(shots)
W, H, pad = 400, 300, 26
sheet = Image.new("RGB", (W * len(moments), (H + pad) * len(cams)), (20, 22, 27))
draw = ImageDraw.Draw(sheet)
for r, k in enumerate(cams):
    for col, mo in enumerate(moments):
        if mo in pictures[k]:
            sheet.paste(Image.fromarray(pictures[k][mo]), (col * W, r * (H + pad) + pad))
        draw.text((col * W + 8, r * (H + pad) + 6), f"{k}  |  {mo}", fill=(255, 255, 255))
sheet.save(sys.argv[1])
