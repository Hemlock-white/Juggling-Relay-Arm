"""Let a controller toss 100 balls and measure where they land.

    python -m juggling.toss_evaluate --controller blind  --name toss_blind
    python -m juggling.toss_evaluate --controller expert --name toss_expert
    python -m juggling.toss_evaluate --controller act --checkpoint <pretrained_model dir> --name toss_act

``blind`` picks the ball up properly but always throws at the centre of the target area: what a policy scores that
ignores where the cup is. Success: the ball passes within 6 cm of the target at the target height.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from .config import DEFAULT, WORK_DIR
from .evaluate import SEED_SETS, ActController, run, wilson


def _worker(connection, controller: str) -> None:
    from .toss_env import TossEnv, failure_type
    from .toss_expert import TossExpert

    env = TossEnv(render=controller == "act")
    expert = TossExpert(env) if controller != "act" else None
    while (seed := connection.recv()) is not None:
        obs, done, info = env.reset(seed), False, {}
        if controller == "expert":
            expert.reset()
        elif controller == "blind":
            goal, env.target = env.target, np.array(env.cfg.toss.target_centre)
            expert.reset()  # practises and aims at the centre
            env.target = goal
        while not done:
            if controller == "act":
                connection.send(("observe", obs))
                actions = connection.recv()
            else:
                actions = [expert.action()]
            for action in actions:
                obs, done, info = env.step(action)
                if done:
                    break
        connection.send(("done", {
            "seed": seed, "success": bool(info["success"]), "in_cup": bool(info["in_cup"]), "ball": env.ball_rest().tolist(), "cup": env.target.tolist(),
            "light": env.light.tolist(), "error": None if env.landing is None else env.landing_error,
            "miss": None if env.landing is None else (env.landing - env.target)[:2].tolist(), "steps": env.steps, "failure": None if info["success"] else failure_type(env),
        }))
    env.close()


def summarise(results: list[dict]) -> dict:
    n, hits = len(results), sum(r["success"] for r in results)
    errors = [r["error"] for r in results if r["error"] is not None]
    return {
        "tosses": n, "on_target": hits, "success_rate": hits / n, "ci95": [round(v, 4) for v in wilson(hits, n)], "in_cup": sum(r["in_cup"] for r in results),
        "error_median_m": round(float(np.median(errors)), 4) if errors else None, "error_p90_m": round(float(np.percentile(errors, 90)), 4) if errors else None,
        "failures": dict(Counter(r["failure"] for r in results if r["failure"])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--controller", choices=("blind", "expert", "act"), required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--seeds", choices=tuple(SEED_SETS), default="evaluation")
    parser.add_argument("--replan", type=int, default=5)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if (args.controller == "act") != (args.checkpoint is not None):
        parser.error("--checkpoint goes with --controller act")

    start = time.time()
    act = ActController(args.checkpoint, args.replan, False) if args.controller == "act" else None
    results = run(args.controller, list(SEED_SETS[args.seeds]), act, args.workers, worker=_worker)
    summary = {
        "name": args.name, "controller": args.controller, "checkpoint": str(args.checkpoint) if args.checkpoint else None, "seeds": args.seeds,
        "replan": args.replan if act else None, **summarise(results), "seconds": round(time.time() - start, 1),
    }
    out = WORK_DIR / "results"
    with (out / f"{args.name}.jsonl").open("w") as f:
        f.write(json.dumps({
            "type": "header", "version": 1, "task": "juggling_toss", "controller": args.controller, "checkpoint": summary["checkpoint"] or args.controller,
            "seed": SEED_SETS[args.seeds].start, "control_hz": DEFAULT.sim.control_hz, "replan": summary["replan"],
        }) + "\n")
        for k, r in enumerate(results):
            f.write(json.dumps({
                "type": "episode", "episode": k, "status": "succeeded" if r["success"] else "failed", "seed": r["seed"],
                "factors": {"object_position": {"ball": r["ball"], "cup": r["cup"]}, "lighting": {"key_light": r["light"]}},
                **{key: r[key] for key in ("in_cup", "error", "miss", "steps", "failure")},
            }) + "\n")
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
