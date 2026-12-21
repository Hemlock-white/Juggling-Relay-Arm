"""Throw 100 balls at a policy and count the catches.

    python -m juggling.evaluate --controller still  --name still
    python -m juggling.evaluate --controller expert --name expert
    python -m juggling.evaluate --controller act --checkpoint <pretrained_model dir> --name act_round1

Every controller faces the same throws (same seeds). Writes $JUGGLING_HOME/results/<name>.jsonl, a rollout log that
``scripts/store.py compare`` reads, and <name>.json with the summary.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .config import DEFAULT, EVALUATION_SEEDS, FULL_RANGE, SELECTION_SEEDS, WORK_DIR
from .coverage import cell_of

SEED_SETS = {"evaluation": EVALUATION_SEEDS, "selection": SELECTION_SEEDS}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of the rate k/n. Adapted from Mini PAC-MAN (minipacman/report.py)."""
    if n == 0:
        return float("nan"), float("nan")
    p, den = k / n, 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


class ActController:
    """Runs a trained ACT policy. Plans a chunk of actions and looks again after ``replan`` control steps."""

    def __init__(self, checkpoint: Path, replan: int, single_image: bool):
        import torch
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.factory import make_pre_post_processors

        self.torch, self.replan, self.single_image = torch, replan, single_image
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.policy = ACTPolicy.from_pretrained(checkpoint).to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=str(checkpoint))
        self.cameras = [k.removeprefix("observation.images.") for k in self.policy.config.input_features if k.startswith("observation.images.")]

    def plan(self, observations: list[dict]) -> np.ndarray:
        """(environments, replan, 7) joint targets."""
        torch = self.torch
        batch = {"observation.state": torch.from_numpy(np.stack([o["state"] for o in observations]))}
        for camera in self.cameras:
            images = np.stack([o[camera] for o in observations])
            if self.single_image:
                images = np.repeat(images[..., :1], 3, axis=-1)
            batch[f"observation.images.{camera}"] = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.pre(batch))
            return self.post(chunk[:, : self.replan]).cpu().numpy()


def _worker(connection, controller: str) -> None:
    from .env import CatchEnv, failure_type
    from .expert import CatchExpert

    env = CatchEnv(render=controller == "act")
    expert = CatchExpert(env)
    while (seed := connection.recv()) is not None:
        obs = env.reset(seed, FULL_RANGE)
        expert.reset()
        cup_start, done, info = env.cup_position, False, {}
        while not done:
            if controller == "act":
                connection.send(("observe", obs))
                actions = connection.recv()
            else:
                actions = [expert.action() if controller == "expert" else env.home]
            for action in actions:
                obs, done, info = env.step(action)
                if done:
                    break
        connection.send(("done", {
            "seed": seed, "success": info["success"], "throw": [float(v) for v in env.throw_vector],
            "release": [float(v) for v in env.throw.release], "light": [float(v) for v in env.light],
            "cup_error": None if math.isnan(env.cup_error) else env.cup_error, "cup_travel": float(np.linalg.norm(env.cup_position - cup_start)),
            "steps": env.steps, "failure": None if info["success"] else failure_type(env),
        }))
    env.close()


def run(controller: str, seeds: list[int], act: ActController | None = None, workers: int = 5, worker=_worker) -> list[dict]:
    context = mp.get_context("spawn")
    queue, results, pipes = list(seeds), [], []
    for _ in range(min(workers, len(seeds))):
        ours, theirs = context.Pipe()
        process = context.Process(target=worker, args=(theirs, controller), daemon=True)
        process.start()
        ours.send(queue.pop(0))
        pipes.append((ours, process))
    active = list(pipes)
    while active:
        waiting = []
        for pipe, process in list(active):
            kind, message = pipe.recv()
            while kind == "done":
                results.append(message)
                if not queue:
                    pipe.send(None)
                    process.join()
                    active.remove((pipe, process))
                    break
                pipe.send(queue.pop(0))
                kind, message = pipe.recv()
            else:
                waiting.append((pipe, message))
        if waiting:
            for (pipe, _), actions in zip(waiting, act.plan([obs for _, obs in waiting])):
                pipe.send(actions)
    return sorted(results, key=lambda r: r["seed"])


def summarise(results: list[dict]) -> dict:
    n, caught = len(results), sum(r["success"] for r in results)
    low, high = wilson(caught, n)
    errors = [r["cup_error"] for r in results if r["cup_error"] is not None]
    return {
        "throws": n, "caught": caught, "success_rate": caught / n, "ci95": [round(low, 4), round(high, 4)],
        "cup_error_median_m": round(float(np.median(errors)), 4) if errors else None,
        "cup_error_p90_m": round(float(np.percentile(errors, 90)), 4) if errors else None,
        "failures": dict(Counter(r["failure"] for r in results if r["failure"])),
    }


def write_log(path: Path, results: list[dict], header: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write(json.dumps({"type": "header", "version": 1, "task": "juggling_catch", **header}) + "\n")
        for i, r in enumerate(results):
            f.write(json.dumps({
                "type": "episode", "episode": i, "status": "succeeded" if r["success"] else "failed", "seed": r["seed"],
                "factors": {"throw": {"ball": r["throw"]}, "object_position": {"ball": r["release"]}, "lighting": {"key_light": r["light"]}},
                "cell": cell_of(r["throw"]), **{k: r[k] for k in ("cup_error", "cup_travel", "steps", "failure")},
            }) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=("still", "expert", "act"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seeds", choices=tuple(SEED_SETS), default="evaluation")
    parser.add_argument("--replan", type=int, default=5, help="Control steps between two looks (50 steps = 1 s).")
    parser.add_argument("--single-image", action="store_true", help="Show the policy only the newest image, three times.")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if (args.controller == "act") != (args.checkpoint is not None):
        parser.error("--checkpoint goes with --controller act")

    start = time.time()
    act = ActController(args.checkpoint, args.replan, args.single_image) if args.controller == "act" else None
    results = run(args.controller, list(SEED_SETS[args.seeds]), act, args.workers)
    summary = {
        "name": args.name, "controller": args.controller, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "seeds": args.seeds, "replan": args.replan if act else None, "single_image": args.single_image, **summarise(results),
        "seconds": round(time.time() - start, 1),
    }
    out = WORK_DIR / "results"
    write_log(out / f"{args.name}.jsonl", results, {
        "controller": args.controller, "checkpoint": summary["checkpoint"] or args.controller, "seed": SEED_SETS[args.seeds].start,
        "control_hz": DEFAULT.sim.control_hz, "replan": summary["replan"],
    })
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
