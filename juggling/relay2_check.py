"""Relay v2 gate check with the script: cycles, the toss arc, hand speed and whether the cameras see the ball.

    python -m juggling.relay2_check --seeds 20000-20029 --gust 0.08 --out relay2_gate.json

Each run goes on until 3 cycles are done, a failure, or 60 s. The cameras are checked with segmentation rendering at the
policy's image size: the ball counts as seen when at least ``--pixels`` of its pixels show. Flight frames run from the
release until the ball is in the cup (or has fallen past it). The ball needs to be seen only while it is out of the cup:
once it is caught, the cup arm only has to tip it out, and the policy knows its own arm's position.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from dataclasses import replace

from .config import DEFAULT, WORK_DIR
from .relay2_env import RELAY2, RelayEnv2
from .relay2_expert import RelayExpert2


def seeds(text: str) -> list[int]:
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="20000-20029")
    parser.add_argument("--gust", type=float, default=0.08)
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--pixels", type=int, default=5)
    parser.add_argument("--out", default="relay2_gate.json")
    parser.add_argument("--old-toss", action="store_true", help="Use the Stage 3 toss (to test the trough and the camera on their own).")
    args = parser.parse_args()
    out = WORK_DIR / "results" / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; choose another --out")

    env = RelayEnv2(replace(RELAY2, toss_plan=DEFAULT.toss_plan) if args.old_toss else RELAY2, render=False)
    expert = RelayExpert2(env)
    m, d, i = env.model, env.data, env.ids
    cam = env.cfg.camera
    renderer = mujoco.Renderer(m, cam.height, cam.width)
    renderer.enable_segmentation_rendering()
    site, velocity = m.site("toss_tcp").id, np.zeros(6)
    runs, arcs = [], []
    seen = {"flight": 0, "flight_side": 0, "flight_front": 0, "all": 0, "all_any": 0, "all_side": 0, "all_front": 0, "out": 0, "out_any": 0}
    unseen_phases: dict[str, int] = {}
    for seed in seeds(args.seeds):
        env.reset(seed, gust=args.gust)
        expert.reset()
        done, peak, cycle = False, 0.0, None
        apex = release = None
        while not done and env.cycles < args.cycles:
            visible = {}
            for name in env.CAMERAS:
                renderer.update_scene(d, name)
                ids = renderer.render()
                visible[name] = int(((ids[..., 0] == i.ball_geom) & (ids[..., 1] == mujoco.mjtObj.mjOBJ_GEOM)).sum()) >= args.pixels
            flying = env.phase == "flying" and env.in_cup_steps == 0 and (env.landing is None or d.xpos[i.ball_body][2] > env.target[2] - 0.15)
            # In the cup: caught, or flying into it / tipped out of it and still within its depth.
            in_cup = env.phase == "caught" or (env.phase in ("flying", "returning") and env._near_cup())
            seen["all"] += 1
            seen["all_any"] += any(visible.values())
            seen["all_side"] += visible["side"]
            seen["all_front"] += visible["front"]
            if not in_cup:
                seen["out"] += 1
                seen["out_any"] += any(visible.values())
                if not any(visible.values()):
                    unseen_phases[env.phase] = unseen_phases.get(env.phase, 0) + 1
            if flying:
                seen["flight"] += 1
                seen["flight_side"] += visible["side"]
                seen["flight_front"] += visible["front"]
            # Toss arc of this cycle.
            if env.phase == "flying" and cycle != env.cycles:
                # Back to where the ball was when the fingers let go (free flight since then).
                t, v = env.time - env.release_time, d.qvel[i.ball_v : i.ball_v + 3]
                release = d.xpos[i.ball_body] - v * t + np.array([0, 0, -9.81]) * t * t / 2
                cycle, apex = env.cycles, max(release[2], d.xpos[i.ball_body][2])
            if env.phase == "flying":
                apex = max(apex, d.xpos[i.ball_body][2])
                if env.landing is not None and release is not None:
                    arcs.append({
                        "seed": seed, "cycle": env.cycles, "push": env.push.tolist(), "rise": float(apex - release[2]),
                        "sideways": float(np.hypot(*(env.landing[:2] - release[:2]))), "flight_time": float(env.landing_time - env.release_time),
                        "release": release.tolist(),
                    })
                    release = None
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, site, velocity, 0)
            peak = max(peak, float(np.linalg.norm(velocity[3:])))
            _, done, _ = env.step(expert.action())
        runs.append({"seed": seed, "cycles": env.cycles, "failure": env.failure, "time": round(env.time, 2), "peak_hand_speed": peak})
        print(runs[-1], flush=True)
    a = {k: np.array([x[k] for x in arcs]) for k in ("rise", "sideways", "flight_time")}
    summary = {
        "toss": "stage3" if args.old_toss else "relay2", "runs": len(runs), "reached": sum(r["cycles"] >= args.cycles for r in runs), "gust": args.gust,
        "failures": [r["failure"] for r in runs if r["failure"]],
        "peak_hand_speed": max(r["peak_hand_speed"] for r in runs),
        "arc": {k: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())} for k, v in a.items()} if arcs else {},
        "throws": len(arcs),
        "visibility": {
            "side_in_flight": seen["flight_side"] / max(seen["flight"], 1), "front_in_flight": seen["flight_front"] / max(seen["flight"], 1),
            "any_camera_out_of_cup": seen["out_any"] / max(seen["out"], 1), "out_of_cup_frames": seen["out"],
            "any_camera_all_frames": seen["all_any"] / max(seen["all"], 1), "side_all_frames": seen["all_side"] / max(seen["all"], 1),
            "frames": seen["all"], "flight_frames": seen["flight"], "out_of_cup_unseen_by_phase": unseen_phases, "pixels": args.pixels,
        },
    }
    out.write_text(json.dumps({"summary": summary, "runs": runs, "arcs": arcs}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
