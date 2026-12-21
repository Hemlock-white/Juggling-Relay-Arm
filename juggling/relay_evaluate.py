"""Run the relay for up to 60 s and count the full cycles.

    python -m juggling.relay_evaluate --controller expert --name relay_expert
    python -m juggling.relay_evaluate --controller still  --name relay_still   # the cup does not move to the ball
    python -m juggling.relay_evaluate --controller act --checkpoint <pretrained_model dir> --name relay_act

``--gust 0`` turns the gusts off. Success: at least 3 full cycles (toss, catch, back into the box) in 60 s.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .relay3_env import VARIANTS
from .config import DEFAULT, WORK_DIR
from .evaluate import ActController, run, wilson

SEEDS = {"evaluation": range(10000, 10030), "selection": range(20000, 20010), "selection30": range(20000, 20030)}


def _worker(connection, controller: str, gust: float, stop_after: int, variant: str = "relay") -> None:
    from .relay3_env import classes

    RelayEnv, RelayExpert = classes(variant)
    env = RelayEnv(render=controller == "act")
    expert = None if controller == "act" else RelayExpert(env, catch=controller == "expert")
    while (seed := connection.recv()) is not None:
        obs, done = env.reset(seed, gust=gust), False
        if expert:
            expert.reset()
        while not done and env.cycles < stop_after:
            if controller == "act":
                connection.send(("observe", obs))
                actions = connection.recv()
            else:
                actions = [expert.action()]
            for action in actions:
                obs, done, _ = env.step(action)
                if done or env.cycles >= stop_after:
                    break
        connection.send(("done", {
            "seed": seed, "success": env.cycles >= env.cfg.relay.cycles_needed, "cycles": env.cycles, "failure": env.failure, "time": round(env.time, 2),
            "ball": [float(env.cfg.toss.box_centre[0] + env.ball_x), 0.0, 0.0], "light": env.light.tolist(), "pushes": [p.tolist() for p in env.pushes[: env.cycles + 1]], "log": env.log,
        }))
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=("expert", "still", "act"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seeds", choices=tuple(SEEDS), default="evaluation")
    parser.add_argument("--gust", type=float, default=DEFAULT.relay.gust)
    parser.add_argument("--stop-after", type=int, default=99, help="End an episode after this many cycles (saves time when only success matters).")
    parser.add_argument("--replan", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--variant", choices=VARIANTS, default="relay", help="relay3 and the relay v3 rounds v3r1-v3r3b: see relay3_env.CONFIGS.")
    args = parser.parse_args()
    if (WORK_DIR / "results" / f"{args.name}.json").exists():
        parser.error(f"results/{args.name}.json exists; choose another --name")
    if (args.controller == "act") != (args.checkpoint is not None):
        parser.error("--checkpoint goes with --controller act")

    from functools import partial

    start = time.time()
    act = ActController(args.checkpoint, args.replan, False) if args.controller == "act" else None
    worker = partial(_worker, gust=args.gust, stop_after=args.stop_after, variant=args.variant)
    results = run(args.controller, list(SEEDS[args.seeds]), act, args.workers, worker=worker)
    n, wins = len(results), sum(r["success"] for r in results)
    cycles = [r["cycles"] for r in results]
    summary = {
        "name": args.name, "variant": args.variant, "controller": args.controller, "checkpoint": str(args.checkpoint) if args.checkpoint else None, "seeds": args.seeds, "gust": args.gust,
        "replan": args.replan if act else None, "episodes": n, "three_cycles": wins, "success_rate": wins / n, "ci95": [round(v, 4) for v in wilson(wins, n)],
        "cycles_mean": round(float(np.mean(cycles)), 2), "cycles": dict(sorted(Counter(cycles).items())),
        # A run can also end at the time limit without a detected failure, e.g. a ball that slipped out of the hand below
        # the cup's height and left the table (Stage 3's script on seed 20006): counted as "time limit".
        "failures": dict(Counter(r["failure"] or "time limit" for r in results if r["failure"] or not r["success"])), "seconds": round(time.time() - start, 1),
    }
    out = WORK_DIR / "results"
    (out / f"{args.name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
