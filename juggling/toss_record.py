"""Record scripted tosses as a LeRobot dataset.

    python -m juggling.toss_record --name toss_full --episodes 100

The cup area is split into 3 x 3 cells and the ball's place in the box into 3 parts. Episodes aim at the 27 combinations
in turn. Only tosses that land within 3 cm of the target and end up in the cup are saved.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import time

import numpy as np

from .config import DEFAULT, DEMO_SEEDS, WORK_DIR
from .coverage import balanced_cells

TASK = "pick up the ball and throw it into the cup."
CAMERAS = ("front", "overhead")
GOOD_ENOUGH = 0.03


def features() -> dict:
    cam = DEFAULT.camera
    image = {"dtype": "image", "shape": (cam.height, cam.width, 3), "names": ["height", "width", "channel"]}
    joints = [f"joint{i}" for i in range(1, 8)]
    position = {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]}
    return {
        "observation.state": {"dtype": "float32", "shape": (8,), "names": [*joints, "finger"]},
        "action": {"dtype": "float32", "shape": (8,), "names": [*joints, "open"]},
        **{f"observation.images.{c}": dict(image) for c in CAMERAS},
        # For data verification only. LeRobot does not feed these to a policy (no "observation." prefix).
        "object_position.ball": dict(position),
        "object_position.cup": dict(position),
        "lighting.key_light": {"dtype": "float32", "shape": (2,), "names": ["intensity", "color_temperature"]},
    }


def sample_in_cell(seed: int, cell: int) -> tuple[float, np.ndarray]:
    """Ball place and cup position, random inside combination ``cell`` = (ball * 3 + y) * 3 + x."""
    t, rng = DEFAULT.toss, np.random.default_rng(seed + 500_000)
    ix, iy, ib = cell % 3, (cell // 3) % 3, cell // 9
    part = lambda lo, hi, k: rng.uniform(lo + (hi - lo) * k / 3, lo + (hi - lo) * (k + 1) / 3)  # noqa: E731
    offset = [part(-t.target_range, t.target_range, ix), part(-t.target_range, t.target_range, iy), 0.0]
    return part(*t.ball_x, ib), np.array(t.target_centre) + offset


_env = _expert = None


def _init_worker() -> None:
    global _env, _expert
    from .toss_env import TossEnv
    from .toss_expert import TossExpert

    _env = TossEnv(render=True)
    _expert = TossExpert(_env)


def _demonstrate(job: tuple[int, int]) -> dict:
    seed, cell = job
    obs = _env.reset(seed, *sample_in_cell(seed, cell))
    ball, cup = _env.ball_rest(), _env.target
    _expert.reset()
    frames, done, info = [], False, {}
    while not done:
        action = _expert.action().astype(np.float32)
        if _env.landing is None:  # nothing to learn once the ball has landed
            frames.append((obs["state"], action, *[obs[c] for c in CAMERAS]))
        obs, done, info = _env.step(action)
    return {
        "seed": seed, "success": bool(info["error"] <= GOOD_ENOUGH and info["in_cup"]), "error": info["error"], "frames": frames,
        "ball": ball.astype(np.float32), "cup": cup.astype(np.float32), "light": _env.light.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="Dataset name; saved in $JUGGLING_HOME/datasets/<name>")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = WORK_DIR / "datasets" / args.name
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)
    last_seed = args.first_seed + 3 * args.episodes
    if not (DEMO_SEEDS.start <= args.first_seed and last_seed <= DEMO_SEEDS.stop):
        raise SystemExit(f"Demonstration seeds must stay inside {DEMO_SEEDS}")

    dataset = LeRobotDataset.create(
        repo_id=f"juggling/{args.name}", fps=DEFAULT.sim.control_hz, features=features(), root=root, robot_type="franka_fr3_duo",
        use_videos=False, image_writer_threads=8,
    )
    start, attempts, seeds, errors = time.time(), 0, [], []
    pending, next_seed = balanced_cells(args.episodes), args.first_seed
    with mp.get_context("spawn").Pool(args.workers, _init_worker) as pool:
        while pending:
            jobs = [(next_seed + i, cell) for i, cell in enumerate(pending)]
            next_seed += len(jobs)
            if next_seed > last_seed:
                raise SystemExit("Too many failed demonstrations; check the scripted toss")
            failed = []
            for cell, episode in zip(pending, pool.imap(_demonstrate, jobs)):
                attempts += 1
                if not episode["success"]:
                    failed.append(cell)
                    continue
                for state, action, front, overhead in episode["frames"]:
                    dataset.add_frame({
                        "observation.state": state, "action": action, "observation.images.front": front, "observation.images.overhead": overhead,
                        "object_position.ball": episode["ball"], "object_position.cup": episode["cup"], "lighting.key_light": episode["light"], "task": TASK,
                    })
                dataset.save_episode()
                seeds.append(episode["seed"])
                errors.append(episode["error"])
                if len(seeds) % 20 == 0:
                    print(f"{len(seeds)}/{args.episodes} saved, {attempts} attempts, {time.time() - start:.0f} s", flush=True)
            pending = failed
    dataset.finalize()
    (root / "recording.json").write_text(json.dumps({
        "episodes": len(seeds), "attempts": attempts, "seeds": seeds, "median_error_m": round(float(np.median(errors)), 4), "seconds": round(time.time() - start, 1),
    }, indent=2) + "\n")
    print(f"Saved {len(seeds)} episodes ({attempts} attempts) to {root}")


if __name__ == "__main__":
    main()
