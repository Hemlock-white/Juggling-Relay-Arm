"""Relay v2 round 3/4: pick attempts per ball cell, first-pick failures, and how first-pick success relates to the light
and the ball's position.  python juggling/brev/pick_cells.py v2c_act_gust0.08_picks ... sel30_v2c_024000_r5 v2c_act_gust0.08

Arguments ending in _picks are rollout logs of relay_picks.py (lifted / attempts per cell); the others are evaluation
logs (first pick per run). The correlations are over all evaluation logs given.
"""
import json, sys
from pathlib import Path
import numpy as np
R = Path.home() / "juggling/results"
X0, X1, Y0, Y1 = 0.615, 0.685, -0.21, -0.16


def cell(b):
    i = min(max(int((b[0] - X0) / ((X1 - X0) / 3)), 0), 2)
    j = min(max(int((b[1] - Y0) / ((Y1 - Y0) / 3)), 0), 2)
    return j * 3 + i


def table(grid):
    for j in range(3):
        print("   ", "  ".join(f"{grid.get(j * 3 + i, [0, 0])[0]:2d}/{grid.get(j * 3 + i, [0, 0])[1]:2d}" for i in range(3)))


rows = []
for name in sys.argv[1:]:
    grid = {}
    if name.endswith("_picks"):
        for line in (R / f"{name}.jsonl").read_text().splitlines()[1:]:
            e = json.loads(line)
            if e["status"] != "aborted":
                g = grid.setdefault(cell(e["factors"]["object_position"]["ball"]), [0, 0]); g[0] += e["status"] == "succeeded"; g[1] += 1
        print(name, "- every pick, lifted/attempts per cell (rows: from the end wall, columns: x):")
    else:
        for line in (R / f"{name}.jsonl").read_text().splitlines():
            r = json.loads(line); p = r["picks"][0]
            g = grid.setdefault(cell(p["ball"]), [0, 0]); g[0] += p["lifted"] is not None; g[1] += 1
            rows.append((p["lifted"] is not None, r["light"][0], r["light"][1], p["ball"][0], p["ball"][1]))
        print(name, f"- first pick not lifted in {sum(n - k for k, n in grid.values())} of {sum(n for _, n in grid.values())} runs; lifted/attempts per cell:")
    table(grid)
if rows:
    a = np.array(rows, float)
    print(f"first picks of the evaluation logs above: {len(a)}")
    for k, label in ((1, "light intensity"), (2, "light temperature"), (3, "ball x"), (4, "ball y")):
        print(f"  correlation of lifted with {label}: {np.corrcoef(a[:, 0], a[:, k])[0, 1]:+.2f}")
