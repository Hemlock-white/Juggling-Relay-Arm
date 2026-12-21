"""Relay v2: every pick attempt of an evaluation as a rollout log, for ``store.py compare`` per ball cell.

    python -m juggling.relay_picks v2c_act_gust0.08        # writes results/v2c_act_gust0.08_picks.jsonl

One "episode" of the log is one pick attempt: where the ball lay when its cycle started, and whether the ball was lifted
(5 cm above the pad). A pick counts as failed when the run ended during it with a pick-up failure; picks cut off by the
time limit or by ``--stop-after`` are "aborted" and not counted. Prints the attempts per cycle and the failures.
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from .config import DEFAULT, WORK_DIR

PICK_FAILURES = ("failed pick", "ball left the trough", "ball fell out of the trough", "ball fell off the table")


def main() -> None:
    name = sys.argv[1]
    runs = [json.loads(line) for line in (WORK_DIR / "results" / f"{name}.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((WORK_DIR / "results" / f"{name}.json").read_text())
    out = WORK_DIR / "results" / f"{name}_picks.jsonl"
    lines = [json.dumps({
        "type": "header", "version": 1, "task": "juggling_relay2_picks", "controller": summary["controller"],
        "checkpoint": summary["checkpoint"] or summary["controller"], "seed": runs[0]["seed"] if runs else 0,
        "control_hz": DEFAULT.sim.control_hz, "replan": summary.get("replan"),
    })]
    status_by_cycle: dict[str, Counter] = {}
    k = 0
    for run in runs:
        picks = run.get("picks") or []
        for n, pick in enumerate(picks):
            last = n == len(picks) - 1
            if pick["lifted"] is not None:
                status = "succeeded"
            elif last and run["failure"] in PICK_FAILURES:
                status = "failed"
            else:
                status = "aborted"
            status_by_cycle.setdefault(f"cycle {pick['cycle'] + 1}", Counter())[status] += 1
            lines.append(json.dumps({
                "type": "episode", "episode": k, "status": status, "seed": run["seed"], "cycle": pick["cycle"] + 1,
                "factors": {"object_position": {"ball": [float(v) for v in pick["ball"]]}}, "failure": run["failure"] if status == "failed" else None,
            }))
            k += 1
    out.write_text("\n".join(lines) + "\n")
    print(f"{k} pick attempts written to {out}")
    for cycle, counts in sorted(status_by_cycle.items()):
        print(f"  {cycle}: {dict(counts)}")


if __name__ == "__main__":
    main()
