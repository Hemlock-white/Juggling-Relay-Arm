"""Catches after a push, by how far the push moved the landing point.

    python -m juggling.relay_catches relay_act_gust0.08 relay_still_gust0.08 relay_expert_gust0.08

A toss counts once it reached the cup: caught if its cycle was completed, missed if the run ended with "missed the
catch". Tosses that never happened (failed pick, dropped ball) or were cut off by the time limit are left out.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from .config import WORK_DIR

BUCKETS = (("under 4 cm", 0.0, 0.04), ("4 to 8 cm", 0.04, 0.08), ("over 8 cm", 0.08, 1.0))


def count(name: str) -> dict[str, tuple[int, int]]:
    caught = {b[0]: 0 for b in BUCKETS}
    total = {b[0]: 0 for b in BUCKETS}
    for line in (WORK_DIR / "results" / f"{name}.jsonl").read_text().splitlines():
        run = json.loads(line)
        tosses = [(p, True) for p in run["pushes"][: run["cycles"]]]
        if run["failure"] == "missed the catch":
            tosses.append((run["pushes"][run["cycles"]], False))
        for push, ok in tosses:
            d = float(np.hypot(*push))
            label = next(b[0] for b in BUCKETS if b[1] <= d < b[2])
            total[label] += 1
            caught[label] += ok
    out = {k: (caught[k], total[k]) for k in total}
    out["all"] = (sum(caught.values()), sum(total.values()))
    return out


def main() -> None:
    names = sys.argv[1:]
    rows = {n: count(n) for n in names}
    print("| Push | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")
    for label in [b[0] for b in BUCKETS] + ["all"]:
        print(f"| {label} | " + " | ".join(f"{rows[n][label][0]}/{rows[n][label][1]}" for n in names) + " |")


if __name__ == "__main__":
    main()
