"""Record scripted relay cycles as a LeRobot dataset.

    python -m juggling.relay_record --name relay_full --episodes 45

One episode is one full cycle: pick up, toss, catch, tip back into the box, both arms back where they started. The
gust of each episode aims at one of 3 x 3 landing cells in turn, so that every cell gets demonstrations.

``--variant relay2`` records relay v2 (trough, high toss, cameras "front" and "side").

``--clips N`` adds N catch-practice episodes after the full cycles: each keeps only the catch, from 0.3 s before the
release until 0.6 s after the cup starts back, with the push aimed at the 8 outer landing cells in turn (where the
Stage 3 policy missed most). The camera history starts fresh at the first kept frame, as at the start of any episode.

Relay v2 round 3 adds two kinds, and the ball of every full cycle starts in one of the 3 x 3 cells of the pick area in turn:

- ``--three-cycle N``: N episodes of three full cycles with random pushes, so that the data has picks of balls that really
  rolled down the trough, from the arm pose the toss arm has after a throw.
- ``--pick-clips N``: N pick-practice episodes. A calm relay runs unrecorded until cycle 2 or 3 (in turn) is about to
  start; then the ball is moved to a cell of the pick area (in turn) and only the pick-up is kept, until the ball has been
  lifted. They have no throw (``throw.ball`` is NaN, which the Throw Coverage check skips).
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

TASKS = {
    "relay": "toss the ball, catch it in the cup and tip it back into the box.",
    "relay2": "toss the ball high, catch it in the cup and tip it into the trough.",
}
CAMERAS = {"relay": ("front", "overhead"), "relay2": ("front", "side")}
CELLS = 3
OUTER_CELLS = (0, 1, 2, 3, 5, 6, 7, 8)
CLIP_BEFORE, CLIP_AFTER = 0.3, 0.6


def features(variant: str = "relay") -> dict:
    cam = DEFAULT.camera
    image = {"dtype": "image", "shape": (cam.height, cam.width, 3), "names": ["height", "width", "channel"]}
    joints = [f"left_joint{i}" for i in range(1, 8)] + [f"right_joint{i}" for i in range(1, 8)]
    return {
        "observation.state": {"dtype": "float32", "shape": (15,), "names": [*joints, "finger"]},
        "action": {"dtype": "float32", "shape": (15,), "names": [*joints, "open"]},
        **{f"observation.images.{c}": dict(image) for c in CAMERAS[variant]},
        # For data verification only. LeRobot does not feed these to a policy (no "observation." prefix).
        "throw.ball": {"dtype": "float32", "shape": (3,), "names": ["landing_x", "landing_y", "flight_time"]},
        "object_position.ball": {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
        "lighting.key_light": {"dtype": "float32", "shape": (2,), "names": ["intensity", "color_temperature"]},
    }


def push_in_cell(seed: int, cell: int) -> np.ndarray:
    """A gust that moves the landing point into cell ``cell`` = y * 3 + x of the push range."""
    g, rng = DEFAULT.relay.gust, np.random.default_rng(seed + 700_000)
    part = lambda k: rng.uniform(-g + 2 * g * k / CELLS, -g + 2 * g * (k + 1) / CELLS)  # noqa: E731
    return np.array([part(cell % CELLS), part(cell // CELLS)])


_env = _expert = None


def _init_worker(variant: str = "relay") -> None:
    global _env, _expert
    if variant == "relay2":
        from .relay2_env import RelayEnv2 as RelayEnv
        from .relay2_expert import RelayExpert2 as RelayExpert
    else:
        from .relay_env import RelayEnv
        from .relay_expert import RelayExpert

    _env = RelayEnv(render=True)
    _expert = RelayExpert(_env)


def _demonstrate(job: tuple) -> dict:
    seed, kind, cell, ball_cell, before = job
    if kind == "pick":
        return _pick_clip(seed, ball_cell, before)
    clip, cycles = kind == "catch", 3 if kind == "three" else 1
    where = {} if ball_cell is None else {"ball_cell": ball_cell}
    obs = _env.reset(seed, first_push=None if kind == "three" else push_in_cell(seed, cell), **where)
    ball = _env.ball_rest()
    _expert.reset()
    frames, done, throw, keeping = [], False, None, not clip
    while not done and not (_env.cycles >= cycles and _expert.returned):
        action = _expert.action().astype(np.float32)
        if not keeping and _env.time >= _expert.t0 + _expert.release_at - CLIP_BEFORE:
            for history in _env._frames.values():
                history.clear()
            obs, keeping = _env.observe(), True
        if keeping:
            frames.append((obs["state"], action, *[obs[c] for c in _env.CAMERAS]))
        obs, done, _ = _env.step(action)
        if throw is None and _env.landing is not None:
            throw = _env.throw_vector
        if clip and _expert.return_t0 is not None and _env.time >= _expert.return_t0 + CLIP_AFTER:
            break
    success = (_expert.return_t0 is not None and throw is not None) if clip else _env.cycles >= cycles
    return {
        "seed": seed, "success": success and _env.failure is None, "frames": frames, "throw": throw,
        "ball": ball.astype(np.float32), "light": _env.light.astype(np.float32),
    }


def _pick_clip(seed: int, ball_cell: int, before: int) -> dict:
    """The pick of cycle ``before + 1``, with the ball moved to ``ball_cell`` of the pick area just before it starts."""
    from .relay2_env import area_point

    obs, done, placed, ball, frames = _env.reset(seed, gust=0.0), False, False, None, []
    _expert.reset()
    while not done:
        if not placed and _env.cycles == before and _expert.returned and _expert.cycle != _env.cycles:
            ball = area_point(_env.cfg, np.random.default_rng([seed, 3]), ball_cell)
            _env.place_ball(ball)
            for history in _env._frames.values():
                history.clear()
            obs, placed = _env.observe(), True
        action = _expert.action().astype(np.float32)
        if placed:
            frames.append((obs["state"], action, *[obs[c] for c in _env.CAMERAS]))
        obs, done, _ = _env.step(action)
        if placed and _env.phase == "held":
            break
    return {
        "seed": seed, "success": placed and _env.phase == "held" and _env.failure is None, "frames": frames,
        "throw": np.full(3, np.nan, np.float32), "ball": (ball if ball is not None else _env.ball_rest()).astype(np.float32),
        "light": _env.light.astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--episodes", type=int, default=45)
    parser.add_argument("--first-seed", type=int, default=6000)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--variant", choices=("relay", "relay2"), default="relay")
    parser.add_argument("--clips", type=int, default=0, help="Catch-practice episodes to add after the full cycles.")
    parser.add_argument("--three-cycle", type=int, default=0, help="Relay v2: episodes of three full cycles.")
    parser.add_argument("--pick-clips", type=int, default=0, help="Relay v2: pick-practice episodes (cycles 2 and 3 in turn).")
    args = parser.parse_args()
    cameras = CAMERAS[args.variant]

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    root = WORK_DIR / "datasets" / args.name
    if root.exists():
        if not args.overwrite:
            raise SystemExit(f"{root} exists; pass --overwrite to replace it")
        shutil.rmtree(root)
    total = args.episodes + args.clips + args.three_cycle + args.pick_clips
    if (args.three_cycle or args.pick_clips) and args.variant != "relay2":
        raise SystemExit("--three-cycle and --pick-clips are for --variant relay2")
    last_seed = args.first_seed + 3 * total
    if not (DEMO_SEEDS.start <= args.first_seed and last_seed <= DEMO_SEEDS.stop):
        raise SystemExit(f"Demonstration seeds must stay inside {DEMO_SEEDS}")
    dataset = LeRobotDataset.create(
        repo_id=f"juggling/{args.name}", fps=DEFAULT.sim.control_hz, features=features(args.variant), root=root, robot_type="franka_fr3_duo",
        use_videos=False, image_writer_threads=8,
    )
    start, attempts, seeds, kinds = time.time(), 0, [], []
    ball_cell = (lambda k: k % 9) if args.variant == "relay2" else (lambda k: None)  # noqa: E731
    pending = (
        [("full", int(c) % CELLS**2, ball_cell(k), 0) for k, c in enumerate(balanced_cells(args.episodes))]
        + [("three", 0, ball_cell(k), 0) for k in range(args.three_cycle)]
        + [("pick", 0, k % 9, 1 + k // 9 % 2) for k in range(args.pick_clips)]
        + [("catch", OUTER_CELLS[k % len(OUTER_CELLS)], None, 0) for k in range(args.clips)]
    )
    next_seed = args.first_seed
    with mp.get_context("spawn").Pool(args.workers, _init_worker, (args.variant,)) as pool:
        while pending:
            jobs = [(next_seed + i, *job) for i, job in enumerate(pending)]
            next_seed += len(jobs)
            if next_seed > last_seed:
                raise SystemExit("Too many failed demonstrations; check the scripted relay")
            failed = []
            for job, episode in zip(pending, pool.imap(_demonstrate, jobs)):
                attempts += 1
                if not episode["success"]:
                    failed.append(job)
                    continue
                kinds.append(job[0])
                for state, action, *images in episode["frames"]:
                    dataset.add_frame({
                        "observation.state": state, "action": action, **{f"observation.images.{c}": x for c, x in zip(cameras, images)},
                        "throw.ball": episode["throw"], "object_position.ball": episode["ball"], "lighting.key_light": episode["light"], "task": TASKS[args.variant],
                    })
                dataset.save_episode()
                seeds.append(episode["seed"])
                if len(seeds) % 9 == 0:
                    print(f"{len(seeds)}/{total} saved, {attempts} attempts, {time.time() - start:.0f} s", flush=True)
            pending = failed
    dataset.finalize()
    counts = {k: kinds.count(k) for k in ("full", "three", "pick", "catch")}
    (root / "recording.json").write_text(json.dumps({
        "episodes": len(seeds), "catch_clips": counts["catch"], "kinds": counts, "episode_kinds": kinds, "attempts": attempts, "seeds": seeds,
        "seconds": round(time.time() - start, 1),
    }, indent=2) + "\n")
    print(f"Saved {len(seeds)} episodes ({attempts} attempts) to {root}")


if __name__ == "__main__":
    main()
