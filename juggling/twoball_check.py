"""Check both balls for a full minute per seed, with optional sampled segmentation.

python -m juggling.twoball_check --gust 0 --out twoball_calm.json
python -m juggling.twoball_check --gust .08 --out twoball_pushed.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections import Counter
from functools import partial

import mujoco
import numpy as np

from .config import WORK_DIR
from .env import CAMERAS
from .relay3_check import seeds
from .relay3_env import TWO_BALL_VARIANTS, classes


def visibility(env, renderer, counts, pixels):
    outside = [b for b in env.balls if not env.inside(b)]
    visible = set()
    for camera in CAMERAS:
        renderer.update_scene(env.data, camera)
        ids = renderer.render()
        geoms = ids[..., 0][ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)]
        for b in outside:
            if np.count_nonzero(geoms == b.geom) >= pixels:
                counts[b.name][camera] += 1
                visible.add(b.name)
    for b in outside:
        counts[b.name]["frames"] += 1
        counts[b.name]["either"] += int(b.name in visible)


def run_seed(seed, args):
    Env, Expert = classes(args.variant)
    env = Env(render=False)
    expert = Expert(env)
    env.reset(seed, gust=args.gust)
    expert.reset()
    seen = {b.name: Counter() for b in env.balls}
    renderer = None
    if args.camera_seeds and seed in seeds(args.camera_seeds):
        renderer = mujoco.Renderer(env.model, env.cfg.camera.height, env.cfg.camera.width)
        renderer.enable_segmentation_rendering()
    try:
        for step in range(round(env.cfg.relay.time_limit / env.cfg.sim.control_dt)):
            if renderer and step % args.camera_stride == 0:
                visibility(env, renderer, seen, args.pixels)
            _, done, _ = env.step(expert.action())
            if done:
                break
    finally:
        if renderer:
            renderer.close()
    peaks = env.peaks.max(axis=1)
    overlap = all(t["overlap"] for t in env.log[1:])
    passed = (
        env.cycles >= env.cfg.relay.cycles_needed
        and overlap
        and env.failure is None
        and peaks[0] <= 1
        and peaks[1] <= 0.95
    )
    result = dict(
        seed=seed,
        passed=bool(passed),
        time=round(env.time, 3),
        steps=env.steps,
        starts=env.starts,
        cycles={b.name: b.cycles for b in env.balls},
        failure=env.failure,
        failures={b.name: b.failure for b in env.balls},
        all_overlap=overlap,
        throws=env.log,
        contacts=env.contacts,
        peak=peaks.tolist(),
        limited=env.limited,
        seen=seen,
    )
    print(seed, result["passed"], result["cycles"], result["failure"], peaks, env.contacts, flush=True)
    return result


def stats(values):
    values = list(values)
    if not values:
        return None
    return dict(min=min(values), median=float(np.median(values)), max=max(values))


def summary(runs):
    throws = [t for r in runs for t in r["throws"]]
    later = [t for r in runs for t in r["throws"][1:]]
    travel = [t["travel"] for t in throws if t.get("travel") is not None]
    impacts = [t for t in throws if "impact" in t]
    stops = [t["stop"] for t in throws if "stop" in t]
    seen = {}
    for name in ("A", "B"):
        counts = sum((r["seen"][name] for r in runs), Counter())
        seen[name] = dict(
            counts=counts,
            share={k: counts[k] / counts["frames"] for k in (*CAMERAS, "either")} if counts["frames"] else {},
        )
    return dict(
        runs=len(runs),
        passed=sum(r["passed"] for r in runs),
        failures={r["seed"]: r["failure"] or "overlap, speed or cycle target" for r in runs if not r["passed"]},
        cycles_per_minute=sum(sum(r["cycles"].values()) for r in runs) / len(runs),
        cycles={b: stats(r["cycles"][b] for r in runs) for b in ("A", "B")},
        throws=len(throws),
        cup_travel_m=dict(count=len(travel), mean=float(np.mean(travel)) if travel else None),
        returns=dict(
            impacts=len(impacts),
            stops=len(stops),
            drop=stats(t["exit"][2] - t["impact"][2] for t in impacts),
            rebound=stats(t["rebound"] for t in impacts),
            roll=stats(t["wall"] - t["impact_time"] for t in impacts if "wall" in t),
            x=stats(p[0] for p in stops),
            y=stats(p[1] for p in stops),
            outside_band=sum(abs(p[0] - 0.5) > 0.06 for p in stops),
        ),
        catch_region={
            axis: stats(t["catch_rim"][j] for t in throws if "catch_rim" in t) for j, axis in enumerate("xy")
        },
        after_first=len(later),
        overlaps=sum(t["overlap"] for t in later),
        arcs={k: stats(t[k] for t in throws if k in t) for k in ("rise", "sideways", "flight")},
        timing={k: stats(t[k] for t in later if k in t) for k in ("other_in_play_s", "overlap_s", "other_speed")},
        arrival_after_ready=stats(
            t["release"] + t["flight"] - t["ready"] for t in later if "ready" in t and "flight" in t
        ),
        stop_x={b: stats(t["stop"][0] for t in throws if "stop" in t and t["ball"] == b) for b in ("A", "B")},
        arms={
            name: dict(peak=max(r["peak"][k] for r in runs), limited=sum(r["limited"][k] for r in runs))
            for k, name in enumerate(("cup", "toss"))
        },
        steps=sum(r["steps"] for r in runs),
        contacts=sum((r["contacts"] for r in runs), Counter()),
        visibility=seen,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=TWO_BALL_VARIANTS, default="v3twoball")
    parser.add_argument("--seeds", default="20000-20029")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    parser.add_argument("--gust", type=float, required=True)
    parser.add_argument("--camera-seeds", default="20000-20004", help="Pass an empty string to skip rendering.")
    parser.add_argument("--camera-stride", type=int, default=10)
    parser.add_argument("--pixels", type=int, default=5)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = WORK_DIR / "results" / args.out
    if out.exists() or args.camera_stride < 1 or args.pixels < 1 or not seeds(args.seeds):
        parser.error("Use a new output path, positive stride and pixel count, and nonempty seed range.")
    out.parent.mkdir(exist_ok=True, parents=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        runs = pool.map(partial(run_seed, args=args), seeds(args.seeds), chunksize=1)
    report = dict(variant=args.variant, settings=vars(args), summary=summary(runs), runs=runs)
    with out.open("x") as f:
        json.dump(report, f, indent=1, allow_nan=False)
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
