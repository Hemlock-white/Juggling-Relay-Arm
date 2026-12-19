"""Merge the 15 parts of the relay v2 gate (2 seeds each) into results/v2_gate.json, as relay2_check would write it."""
import json
import sys
from pathlib import Path

import numpy as np

R = Path.home() / "juggling" / "results"
P = sys.argv[1] if len(sys.argv) > 1 else "v2"
parts = [json.loads((R / f"{P}_gate_part{k}.json").read_text()) for k in range(15)]
runs = [r for p in parts for r in p["runs"]]
arcs = [a for p in parts for a in p["arcs"]]
vis = [p["summary"]["visibility"] for p in parts]


def count(share: str, frames: str) -> tuple[int, int]:
    return sum(round(v[share] * v[frames]) for v in vis), sum(v[frames] for v in vis)


side, flight = count("side_in_flight", "flight_frames")
front, _ = count("front_in_flight", "flight_frames")
seen_out, out = count("any_camera_out_of_cup", "out_of_cup_frames")
seen_all, frames = count("any_camera_all_frames", "frames")
unseen: dict[str, int] = {}
for v in vis:
    for phase, n in v["out_of_cup_unseen_by_phase"].items():
        unseen[phase] = unseen.get(phase, 0) + n
a = {k: np.array([x[k] for x in arcs]) for k in ("rise", "sideways", "flight_time")}
summary = {
    "toss": "relay2", "runs": len(runs), "reached": sum(r["cycles"] >= 3 for r in runs), "gust": 0.08,
    "failures": [r["failure"] for r in runs if r["failure"]], "peak_hand_speed": max(r["peak_hand_speed"] for r in runs),
    "arc": {k: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max())} for k, v in a.items()}, "throws": len(arcs),
    "visibility": {
        "side_in_flight": side / flight, "front_in_flight": front / flight, "any_camera_out_of_cup": seen_out / out,
        "out_of_cup_frames": out, "any_camera_all_frames": seen_all / frames, "frames": frames, "flight_frames": flight,
        "out_of_cup_unseen_by_phase": unseen, "pixels": vis[0]["pixels"],
    },
    "parts": len(parts),
}
if all("rests" in p["summary"] for p in parts):  # round 3: where the arms stand still
    rests: dict = {}
    for part in parts:
        for arm, labels in part["summary"]["rests"].items():
            for label, r in labels.items():
                m = rests.setdefault(arm, {}).setdefault(label, {"count": 0, "total_s": 0.0, "max_s": 0.0})
                m["count"] += r["count"]; m["total_s"] = round(m["total_s"] + r["total_s"], 3); m["max_s"] = max(m["max_s"], r["max_s"])
    summary["rests"] = rests
(R / f"{P}_gate.json").write_text(json.dumps({"summary": summary, "runs": runs, "arcs": arcs}, indent=1))
print(json.dumps(summary, indent=1))
