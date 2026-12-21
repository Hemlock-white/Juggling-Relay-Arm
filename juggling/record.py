"""Record scripted catches as a LeRobot dataset.

    python -m juggling.record --name catch_round0 --throws narrow --episodes 150
    python -m juggling.record --name catch_round1 --throws full   --episodes 150

Only successful catches are saved. ``full`` aims at the 27 throw cells in turn, so that every cell gets demonstrations.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time

import numpy as np

from .config import DEFAULT, DEMO_SEEDS, FULL_RANGE, NARROW_RANGE, WORK_DIR, ThrowRange
from .coverage import balanced_cells, cell_range

TASK = "catch the ball in the cup."
CAMERAS = ("front", "overhead")


def features() -> dict:
    cam = DEFAULT.camera
    joints = [f"joint{i}" for i in range(1, 8)]
    image = {"dtype": "image", "shape": (cam.height, cam.width, 3), "names": ["height", "width", "channel"]}
    return {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": joints},
        "action": {"dtype": "float32", "shape": (7,), "names": joints},
        **{f"observation.images.{c}": dict(image) for c in CAMERAS},
        # For data verification only. LeRobot does not feed these to a policy (no "observation." prefix).
        "throw.ball": {"dtype": "float32", "shape": (3,), "names": ["landing_x", "landing_y", "flight_time"]},
        "object_position.ball": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
        "lighting.key_light": {"dtype": "float32", "shape": (2,), "names": ["intensity", "color_temperature"]},
    }


_env = _expert = None


def _init_worker() -> None:
    global _env, _expert
    from .env import CatchEnv
    from .expert import CatchExpert

    _env = CatchEnv(render=True)
    _expert = CatchExpert(_env)


def _demonstrate(job: tuple[int, ThrowRange]) -> dict:
    seed, throw_range = job
    obs = _env.reset(seed, throw_range)
    _expert.reset()
    frames, done, info = [], False, {}
    while not done:
        action = _expert.action().astype(np.float32)
        frames.append((obs["state"], action, *[obs[c] for c in CAMERAS]))
        obs, done, info = _env.step(action)
    return {
        "seed": seed, "success": info["success"], "frames": frames, "throw": _env.throw_vector,
        "release": _env.throw.release.astype(np.float32), "light": _env.light.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Dataset name; saved in $JUGGLING_HOME/datasets/<name>")
    parser.add_argument("--throws", choices=("narrow", "full"), required=True)
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = WORK_DIR / "datasets" / args.name
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)

    cells = balanced_cells(args.episodes) if args.throws == "full" else [None] * args.episodes
    last_seed = args.first_seed + 2 * args.episodes
    if not (DEMO_SEEDS.start <= args.first_seed and last_seed <= DEMO_SEEDS.stop):
        raise SystemExit(f"Demonstration seeds must stay inside {DEMO_SEEDS}")
    throw_range = lambda cell: NARROW_RANGE if cell is None else cell_range(cell, FULL_RANGE)

    dataset = LeRobotDataset.create(
        repo_id=f"juggling/{args.name}", fps=DEFAULT.sim.control_hz, features=features(), root=root, robot_type="franka_fr3_duo",
        use_videos=False, image_writer_threads=8,
    )
    start, attempts, saved, seeds = time.time(), 0, 0, []
    with mp.get_context("spawn").Pool(args.workers, _init_worker) as pool:
        pending = cells
        next_seed = args.first_seed
        while pending:
            jobs = [(next_seed + i, throw_range(cell)) for i, cell in enumerate(pending)]
            next_seed += len(jobs)
            if next_seed > last_seed:
                raise SystemExit("Too many failed demonstrations; check the scripted catch")
            failed = []
            for cell, episode in zip(pending, pool.imap(_demonstrate, jobs)):
                attempts += 1
                if not episode["success"]:
                    failed.append(cell)
                    continue
                for state, action, front, overhead in episode["frames"]:
                    dataset.add_frame({
                        "observation.state": state, "action": action, "observation.images.front": front,
                        "observation.images.overhead": overhead, "throw.ball": episode["throw"],
                        "object_position.ball": episode["release"], "lighting.key_light": episode["light"], "task": TASK,
                    })
                dataset.save_episode()
                saved += 1
                seeds.append(episode["seed"])
                if saved % 25 == 0:
                    print(f"{saved}/{args.episodes} saved, {attempts} attempts, {time.time() - start:.0f} s", flush=True)
            pending = failed
    dataset.finalize()
    (root / "recording.json").write_text(json.dumps({
        "throws": args.throws, "episodes": saved, "attempts": attempts, "seeds": seeds, "seconds": round(time.time() - start, 1),
    }, indent=2) + "\n")
    print(f"Saved {saved} episodes ({attempts} attempts) to {root}")


if __name__ == "__main__":
    main()
