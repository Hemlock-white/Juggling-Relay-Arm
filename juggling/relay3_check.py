"""Relay v3 check with the script, before any recording: cycles, the throw's arc, joint and hand speeds, where tipped balls
stop, unwanted contacts, and (on a few runs) whether the cameras see the ball.

    python -m juggling.relay3_check --seeds 20000-20029 --gust 0.08 --workers 2 --out relay3_check_30.json
    python -m juggling.relay3_check --pose toss_search_relay3.json:0 ...   (try a pose from the search before storing it)

By default a run ends at 3 cycles, a failure, or 60 s. With --full-minute it continues past the cycle goal and
measures rim travel between consecutive catches. The script steers from the simulator's state, not from the
images, so everything but the camera counts is the same on every machine (docs/juggling_relay.md, section 9: the laptop
re-run of relay v2's gate came out exactly as on the cloud, camera counts included). Every run depends only on its seed,
so files made with different numbers of workers can be compared run by run.

Cameras: segmentation rendering at the policy's image size on the runs of ``--camera-seeds``; the ball counts as seen
when at least ``--pixels`` of its pixels show. Flight frames run from the release until the ball is in the cup (or has
fallen past it).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from .config import G, WORK_DIR

_ARGS = None


def seeds(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def with_search_pose(cfg, spec: str):
    """``file.json:k``: pose k of a release search result in results/."""
    name, _, k = spec.partition(":")
    found = json.loads((WORK_DIR / "results" / name).read_text())[int(k or 0)]
    plan = replace(cfg.toss_plan, q_release=tuple(found["q"]), release_rates=tuple(found["rates"]), q_ready=tuple(found["ready"]),
                   flight_time=float(found["flight_time"]))
    return replace(cfg, toss_plan=plan), found


def part(model, geom: int) -> str:
    name = model.body(model.geom_bodyid[geom]).name
    if name.startswith(("right_", "toss_")):
        return "toss arm"
    if name.startswith("left_") or name == "cup":
        return "cup arm"
    return name or "world"


def _init(args) -> None:
    global _ARGS
    _ARGS = args


def run_seed(seed: int) -> dict:
    import mujoco

    from .env import CAMERAS
    from .toss_plan import SPEED

    from .relay_env import RelayEnv
    from .relay3_env import CONFIGS, classes

    args = _ARGS
    cfg = CONFIGS[args.variant]
    if args.pose:
        cfg = with_search_pose(cfg, args.pose)[0]
    env = RelayEnv(cfg, render=False)
    expert = classes(args.variant)[1](env)
    m, d, i = env.model, env.data, env.ids
    t = cfg.toss
    cameras = seed in seeds(args.camera_seeds)
    if cameras:
        renderer = mujoco.Renderer(m, cfg.camera.height, cfg.camera.width)
        renderer.enable_segmentation_rendering()
    geom_type = int(mujoco.mjtObj.mjOBJ_GEOM)  # as an int: comparing an image with the enum goes pixel by pixel in Python
    site, velocity = m.site("toss_tcp").id, np.zeros(6)
    arcs, stops, contacts = [], [], {}
    seen = {"flight": 0, "out": 0, "out_any": 0, **{f"flight_{c}": 0 for c in CAMERAS}, **{f"out_{c}": 0 for c in CAMERAS}}
    env.reset(seed, gust=args.gust)
    expert.reset()
    done, peak, share, cycle, where = False, 0.0, np.zeros(2), None, {}
    apex = release = returning_since = None
    previous_rim, travel, catches = env.cup_position, 0.0, []
    while not done and (args.full_minute or env.cycles < args.cycles):
        if cameras and env.steps % args.camera_stride == 0:
            visible = {}
            for name in CAMERAS:
                renderer.update_scene(d, name)
                ids = renderer.render()
                visible[name] = int(((ids[..., 0] == i.ball_geom) & (ids[..., 1] == geom_type)).sum()) >= args.pixels
            flying = env.phase == "flying" and env.in_cup_steps == 0 and (env.landing is None or d.xpos[i.ball_body][2] > env.target[2] - 0.15)
            in_cup = env.phase == "caught" or (env.phase in ("flying", "returning") and env._near_cup())
            if args.full_minute:  # Match the two-ball check's geometric camera mask.
                in_cup = env.ball_in_cup()
            if not in_cup:
                seen["out"] += 1
                seen["out_any"] += any(visible.values())
                for c in CAMERAS:
                    seen[f"out_{c}"] += visible[c]
            if flying:
                seen["flight"] += 1
                for c in CAMERAS:
                    seen[f"flight_{c}"] += visible[c]
        # The throw's arc, from where the ball left the fingers (free flight since then).
        if env.phase == "flying" and cycle != env.cycles:
            dt, v = env.time - env.release_time, d.qvel[i.ball_v : i.ball_v + 3]
            release = d.xpos[i.ball_body] - v * dt + np.array([0, 0, -G]) * dt * dt / 2
            cycle, apex = env.cycles, max(release[2], d.xpos[i.ball_body][2])
        if env.phase == "flying":
            apex = max(apex, d.xpos[i.ball_body][2])
            if env.landing is not None and release is not None:
                arcs.append({
                    "seed": seed, "cycle": env.cycles, "push": env.push.tolist(), "rise": float(apex - release[2]),
                    "sideways": float(np.hypot(*(env.landing[:2] - release[:2]))), "flight_time": float(env.landing_time - env.release_time),
                })
                release = None
        # Contacts that should not happen: the two arms touching, or an arm touching the box.
        for c in d.contact[: d.ncon]:
            a, b = sorted((part(m, c.geom1), part(m, c.geom2)))
            if (a, b) == ("cup arm", "toss arm") or ("box" in (a, b) and ("cup arm" in (a, b) or "toss arm" in (a, b))):
                names = sorted(m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
                key = f"{a} / {b}: {names[0]} - {names[1]}"
                contacts[key] = contacts.get(key, 0) + 1
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
        peak = max(peak, float(np.linalg.norm(velocity[3:])))
        now = [np.abs(d.qvel[i.left_v] / SPEED).max(), np.abs(d.qvel[i.right_v] / SPEED).max()]
        for k, arm in enumerate(("cup arm", "toss arm")):
            if now[k] > share[k]:
                where[arm] = {"phase": env.phase, "joint": int(np.argmax(np.abs(d.qvel[i.left_v if k == 0 else i.right_v] / SPEED))) + 1,
                              "time": round(env.time, 2), "returning": expert.return_motion is not None and not expert.returned}
        share = np.maximum(share, now)
        if env.phase == "returning" and returning_since is None:
            returning_since = env.time
        before = env.cycles
        _, done, _ = env.step(expert.action())
        if args.full_minute:
            rim = env.cup_position
            travel += float(np.linalg.norm(rim - previous_rim))
            previous_rim = rim
            if env.phase == "flying" and env.in_cup_steps == 1:
                catches.append(dict(time=env.time, cup=rim.tolist(), travel=travel if catches else None))
                travel = 0.0
        if env.cycles > before:  # the tipped ball came to rest in the box
            ball = d.xpos[i.ball_body]
            stops.append({"seed": seed, "cycle": before, "x": float(ball[0] - t.box_centre[0]),
                          "from_low_wall": float(ball[1] - (t.box_centre[1] - t.box_inner[1] / 2) - cfg.ball.radius),
                          "out_to_rest_s": round(env.time - returning_since, 2) if returning_since is not None else None})
            returning_since = None
    if cameras:
        renderer.close()
    run = {"seed": seed, "cycles": env.cycles, "failure": env.failure, "time": round(env.time, 2), "peak_hand_speed": round(peak, 3),
           "joint_speed_share": {"cup arm": round(float(share[0]), 3), "toss arm": round(float(share[1]), 3)}, "fastest": where, "cameras": cameras,
           "speed_limit_held_back_steps": {"cup arm": env.limited[0], "toss arm": env.limited[1]}}
    if args.full_minute:
        run.update(catches=catches, steps=env.steps)
    print((seed, run["cycles"], run["failure"]) if args.full_minute else run, flush=True)
    return {"run": run, "arcs": arcs, "stops": stops, "seen": seen, "contacts": contacts}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="20000-20029")
    parser.add_argument("--gust", type=float, default=0.08)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument(
        "--full-minute", action="store_true",
        help="Continue past the cycle goal, measure rim travel and use the two-ball check's geometric cup mask.",
    )
    parser.add_argument("--camera-stride", type=int, default=1, help="Sample every Nth control step.")
    parser.add_argument("--pixels", type=int, default=5)
    parser.add_argument("--camera-seeds", default="20000-20004", help="Check the cameras on these runs (the slow part).")
    parser.add_argument("--pose", help="file.json:k from the release search, instead of the pose in the variant's config.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--variant", default="relay3", help="relay (Stage 3), relay3, or a relay v3 round: v3r1, v3r2, v3r3, v3r3b (relay3_env.CONFIGS).")
    parser.add_argument("--stage3", action="store_true", help="Same as --variant relay.")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.camera_stride < 1:
        parser.error("Camera stride must be positive")
    out = WORK_DIR / "results" / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --out")

    from .env import CAMERAS
    from .relay3_env import CONFIGS

    if args.stage3:
        args.variant = "relay"
    cfg, pose = with_search_pose(CONFIGS[args.variant], args.pose) if args.pose else (CONFIGS[args.variant], None)
    with mp.get_context("spawn").Pool(args.workers, _init, (args,)) as pool:
        parts = pool.map(run_seed, seeds(args.seeds), chunksize=1)
    runs = [p["run"] for p in parts]
    arcs = [a for p in parts for a in p["arcs"]]
    stops = [s for p in parts for s in p["stops"]]
    seen = {k: sum(p["seen"][k] for p in parts) for k in parts[0]["seen"]}
    contacts: dict[str, int] = {}
    for p in parts:
        for k, n in p["contacts"].items():
            contacts[k] = contacts.get(k, 0) + n
    t = cfg.toss
    a = {k: np.array([x[k] for x in arcs]) for k in ("rise", "sideways", "flight_time")}
    sx = np.array([s["x"] for s in stops])
    summary = {
        "variant": args.variant, "pose": args.pose or "from the variant's config", "search_entry": pose, "runs": len(runs), "reached": sum(r["cycles"] >= args.cycles for r in runs),
        "gust": args.gust, "failures": [r["failure"] for r in runs if r["failure"]],
        "peak_hand_speed": max(r["peak_hand_speed"] for r in runs),
        "joint_speed_share": {arm: max(r["joint_speed_share"][arm] for r in runs) for arm in ("cup arm", "toss arm")},
        "speed_limit_held_back_steps": {arm: sum(r["speed_limit_held_back_steps"][arm] for r in runs) for arm in ("cup arm", "toss arm")},
        "speed_limit": cfg.relay.speed_limit,
        "arc": {k: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())} for k, v in a.items()} if arcs else {},
        "throws": len(arcs),
        "stops": {
            "count": len(stops), "x_min": float(sx.min()) if len(sx) else None, "x_max": float(sx.max()) if len(sx) else None,
            "outside_start_band": int(((sx < t.ball_x[0]) | (sx > t.ball_x[1])).sum()), "start_band": list(t.ball_x),
            "from_low_wall_max": max((s["from_low_wall"] for s in stops), default=None),
            "out_to_rest_s_max": max((s["out_to_rest_s"] or 0 for s in stops), default=None),
        },
        "contacts": contacts,
        "visibility": {
            "camera_seeds": args.camera_seeds, "pixels": args.pixels, "flight_frames": seen["flight"], "out_of_cup_frames": seen["out"],
            **{f"{c}_in_flight": seen[f"flight_{c}"] / max(seen["flight"], 1) for c in CAMERAS},
            **{f"{c}_out_of_cup": seen[f"out_{c}"] / max(seen["out"], 1) for c in CAMERAS},
            "any_camera_out_of_cup": seen["out_any"] / max(seen["out"], 1),
        },
    }
    if args.full_minute:
        travel = [c["travel"] for r in runs for c in r["catches"] if c["travel"] is not None]
        summary.update(
            cycles_per_minute=sum(r["cycles"] for r in runs) / len(runs),
            steps=sum(r["steps"] for r in runs),
            cup_travel_m=dict(count=len(travel), mean=float(np.mean(travel)) if travel else None),
        )
    if args.camera_stride != 1:
        summary["visibility"]["stride"] = args.camera_stride
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "runs": runs, "arcs": arcs, "stops": stops}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
