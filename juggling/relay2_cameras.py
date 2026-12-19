"""Relay v2 camera candidates: what each sees, and how often it sees the ball (segmentation, >= 5 pixels at 320x240).

    python -m juggling.relay2_cameras relay2_camera_candidates.png                       # second try: A-D, one run
    python -m juggling.relay2_cameras relay3_front_candidates.png --set front-top --seeds 20000-20004 --json relay3_cameras.json

``--set v2`` (second try, 19 December): side-camera candidates A-D over one pushed scripted run (seed 20000) with the
Stage 3 toss. ``--set front-top`` (round 3): front-top candidates E-G next to today's ``front`` and camera D, over pushed
scripted runs of the current relay (3 cycles each, one process per run), with:

- the ball seen per state: "trough/pad" (rolling down or waiting), "pick" (waiting while the toss hand is within 12 cm
  of it, until it is lifted: does the arm hide the ball?), "held", "flight", "in cup";
- pixels per centimetre at the middle of the pick area, along x (towards the front) and y (along the trough);
- how much of the image the workspace fills (pick area, release, top of the arc, the cup's catch range).

The picture sheet shows each camera with the ball on the pad, at the pick, mid-flight and in the cup.
"""
import argparse, json, multiprocessing as mp, numpy as np, mujoco

GEOM = int(mujoco.mjtObj.mjOBJ_GEOM)  # as an int: comparing an image with the enum itself goes pixel by pixel in Python, ~80 ms
from dataclasses import replace
from PIL import Image, ImageDraw
from juggling.config import DEFAULT, WORK_DIR

SETS = {  # name: (position, target, fovy)
    "v2": {
        "A  Stage 3 side camera (left)": ([0.62, -1.45, 1.30], [0.58, 0.02, 0.32], 48),
        "B  v2 'side' now (right, high)": ([0.66, 1.00, 1.90], [0.62, 0.02, 0.50], 55),
        "C  mirror of A (right)": ([0.62, 1.45, 1.30], [0.58, -0.02, 0.32], 48),
        "D  front-right-top corner": ([1.55, 1.15, 1.45], [0.60, 0.00, 0.45], 50),
    },
    "front-top": {
        "front now (34 deg down)": ([2.15, 0.0, 1.25], [0.55, 0.0, 0.45], 44),
        "E  front-top, 50 deg": ([1.64, 0.10, 1.43], [0.65, 0.10, 0.44], 26.5),
        "F  front-top, 58 deg": ([1.45, 0.10, 1.59], [0.65, 0.10, 0.44], 24.5),
        "G  front-top, 66 deg": ([1.24, 0.10, 1.71], [0.65, 0.10, 0.44], 24.5),
        "H  front-top, 58 deg, from the toss arm's side": ([1.42, -0.30, 1.59], [0.65, 0.06, 0.44], 26),
        "D  side (kept)": ([1.55, 1.15, 1.45], [0.60, 0.00, 0.45], 50),
    },
}
KEPT = {"front-top": "D  side (kept)"}
"""The camera that stays: each candidate is also counted together with it (seen by either)."""
W, H = 320, 240
MOMENTS = ("ball on the pad", "pick", "mid-flight", "in the cup")


def free(pos, target):
    pos, target = np.array(pos, float), np.array(target, float)
    f = target - pos; dist = np.linalg.norm(f); f /= dist
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = target; c.distance = dist
    c.azimuth, c.elevation = np.degrees(np.arctan2(f[1], f[0])), np.degrees(np.arcsin(f[2]))
    return c


def project(cam, p):
    """Pixel (u, v) of world point p in a W x H image (the same view as scene._add_camera)."""
    pos, target, fovy = (np.array(cam[0], float), np.array(cam[1], float), cam[2])
    z = pos - target; z /= np.linalg.norm(z)
    x = np.cross([0, 0, 1.0], z); x /= np.linalg.norm(x); y = np.cross(z, x)
    d = np.asarray(p, float) - pos; depth = -d @ z; f = (H / 2) / np.tan(np.radians(fovy) / 2)
    return np.array([W / 2 + f * (d @ x) / depth, H / 2 - f * (d @ y) / depth])


def geometry(cam, cfg):
    """Pixels per cm at the middle of the pick area, and the share of the image the workspace spans."""
    from juggling.relay2_env import REST_AREA, pick_spot
    (x0, x1), (y0, y1) = REST_AREA
    c = pick_spot(cfg) + [(x0 + x1) / 2, (y0 + y1) / 2, 0]
    u0 = project(cam, c)
    per_cm = [float(np.linalg.norm(project(cam, c + e) - u0)) for e in ([0.01, 0, 0], [0, 0.01, 0])]
    tx, ty, tz = cfg.toss.target_centre
    points = [pick_spot(cfg) + [x, y, 0] for x in (x0, x1) for y in (y0, y1)] + [[0.69, -0.017, 0.675], [0.67, 0.12, 0.80]]
    points += [[tx + a, ty + b, tz + h] for a in (-0.14, 0.14) for b in (-0.14, 0.14) for h in (-0.05, 0.03)]
    uv = np.array([project(cam, p) for p in points])
    lo, hi = uv.min(0), uv.max(0)
    return {"px_per_cm_x": round(per_cm[0], 2), "px_per_cm_y": round(per_cm[1], 2), "fill_w": round(float((hi[0] - lo[0]) / W), 2),
            "fill_h": round(float((hi[1] - lo[1]) / H), 2), "inside": bool((lo >= 0).all() and hi[0] <= W and hi[1] <= H)}


def run(args):
    seed, set_name, pictures_wanted = args
    from juggling.relay2_env import RELAY2, RelayEnv2
    from juggling.relay2_expert import RelayExpert2
    cfg = replace(RELAY2, toss_plan=DEFAULT.toss_plan) if set_name == "v2" else RELAY2
    env = RelayEnv2(cfg, render=False); expert = RelayExpert2(env)
    m, d, i = env.model, env.data, env.ids
    cams = {k: (free(p, t), fov) for k, (p, t, fov) in SETS[set_name].items()}
    seg = mujoco.Renderer(m, H, W); seg.enable_segmentation_rendering()
    rgb = mujoco.Renderer(m, 300, 400) if pictures_wanted else None
    tcp = m.site("toss_tcp").id
    counts = {k: {} for k in cams}; pictures = {k: {} for k in cams}; pair = {k: {} for k in cams}
    kept = KEPT.get(set_name)
    def snap(moment):
        if rgb is None or moment in pictures[next(iter(cams))]:
            return
        for k, (c, fov) in cams.items():
            m.vis.global_.fovy = fov; rgb.update_scene(d, c); pictures[k][moment] = rgb.render().copy()
    env.reset(seed, gust=0.08); expert.reset()
    done, flying_since = False, None
    while not done and env.cycles < 3:
        ball = d.xpos[i.ball_body]
        cup = env.phase == "caught" or (env.phase in ("flying", "returning") and env._near_cup())
        near = np.linalg.norm(d.site_xpos[tcp] - ball) < 0.12
        state = ("held" if env.phase == "held" else "in cup" if cup else "flight" if env.phase == "flying"
                 else "pick" if env.phase == "box" and near else "trough/pad")
        seen = {}
        for k, (c, fov) in cams.items():
            m.vis.global_.fovy = fov; seg.update_scene(d, c); ids = seg.render()
            seen[k] = vis = int(((ids[..., 0] == i.ball_geom) & (ids[..., 1] == GEOM)).sum()) >= 5
            n = counts[k].setdefault(state, [0, 0]); n[0] += vis; n[1] += 1
        if kept:
            for k in cams:
                n = pair[k].setdefault(state, [0, 0]); n[0] += seen[k] or seen[kept]; n[1] += 1
        if env.cycles == (0 if set_name == "front-top" else 1):
            if env.phase == "box" and not near:
                snap("ball on the pad")
            if env.phase == "box" and near and not expert.env.opening:
                snap("pick")
            if env.phase == "flying" and not cup:
                flying_since = flying_since if flying_since is not None else env.time
                if env.time - flying_since >= 0.15:
                    snap("mid-flight")
            if cup:
                snap("in the cup")
        _, done, _ = env.step(expert.action())
    return {"seed": seed, "cycles": env.cycles, "failure": env.failure, "counts": counts, "pair": pair, "pictures": pictures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sheet")
    parser.add_argument("--set", choices=tuple(SETS), default="v2")
    parser.add_argument("--seeds", default="20000")
    parser.add_argument("--json", help="Also write the counts and geometry here (in results/).")
    args = parser.parse_args()
    a, _, b = args.seeds.partition("-")
    seeds = list(range(int(a), int(b or a) + 1))
    with mp.get_context("spawn").Pool(len(seeds)) as pool:
        runs = pool.map(run, [(s, args.set, k == 0) for k, s in enumerate(seeds)])
    from juggling.relay2_env import RELAY2
    cams = SETS[args.set]
    total, both = {k: {} for k in cams}, {k: {} for k in cams}
    for r in runs:
        print("seed", r["seed"], "cycles", r["cycles"], r["failure"])
        for key, sums in (("counts", total), ("pair", both)):
            for k, c in r[key].items():
                for state, (v, n) in c.items():
                    t = sums[k].setdefault(state, [0, 0]); t[0] += v; t[1] += n
    result = {"set": args.set, "seeds": seeds, "runs": [{k: r[k] for k in ("seed", "cycles", "failure")} for r in runs], "cameras": {}}
    for k in cams:
        geo = geometry(cams[k], RELAY2)
        result["cameras"][k] = {"position": cams[k][0], "target": cams[k][1], "fovy": cams[k][2], "seen": total[k], "seen_with_kept": both[k], **geo}
        print(k, {s: f"{v}/{n} ({100 * v / n:.0f}%)" for s, (v, n) in total[k].items()}, geo)
        if both[k]:
            print("    with the kept camera:", {s: f"{v}/{n}" for s, (v, n) in both[k].items()})
    if args.json:
        (WORK_DIR / "results" / args.json).write_text(json.dumps(result, indent=1) + "\n")
    pictures = runs[0]["pictures"]
    moments = [mo for mo in MOMENTS if mo in pictures[next(iter(cams))]]
    PW, PH, pad = 400, 300, 26
    sheet = Image.new("RGB", (PW * len(moments), (PH + pad) * len(cams)), (20, 22, 27))
    draw = ImageDraw.Draw(sheet)
    for r, k in enumerate(cams):
        for col, mo in enumerate(moments):
            sheet.paste(Image.fromarray(pictures[k][mo]), (col * PW, r * (PH + pad) + pad))
            draw.text((col * PW + 8, r * (PH + pad) + 6), f"{k}  |  {mo}", fill=(255, 255, 255))
    out = args.sheet if args.sheet.startswith("/") else str(WORK_DIR / "results" / args.sheet)
    sheet.save(out)
    print("sheet:", out)


if __name__ == "__main__":
    main()
