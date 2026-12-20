"""Compare two relay3_check result files run by run (laptop against instance). Exit code 1 if anything but the camera
counts differs. The script steers from the simulator's state, so cycles, failures, times, speeds and contacts should be
identical on every machine, and the arcs and where the balls stopped the same within TOLERANCE: two processors round
the last digits differently (the first laptop/instance comparison, 20 December 2026, differed by at most 3e-10 m).

    python juggling/brev/check_compare.py results/check30_v3r2.json results/v3r2_check_30.json
"""
import json
import sys

TOLERANCE = 1e-6
"""m or s."""


def key_runs(data: dict) -> dict:
    return {r["seed"]: {k: v for k, v in r.items() if k != "cameras"} for r in data["runs"]}


def largest_difference(a: list, b: list) -> float:
    """Largest difference between matching numbers of two lists of arcs or stops (inf if they do not match up)."""
    if len(a) != len(b):
        return float("inf")
    worst = 0.0
    for x, y in zip(a, b):
        if (x["seed"], x["cycle"]) != (y["seed"], y["cycle"]) or x.keys() != y.keys():
            return float("inf")
        for k, v in x.items():
            if isinstance(v, float):
                worst = max(worst, abs(v - y[k]))
            elif isinstance(v, list):
                worst = max(worst, max((abs(u - w) for u, w in zip(v, y[k])), default=0.0))
            elif v != y[k]:
                return float("inf")
    return worst


def main() -> None:
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    differences = []
    ra, rb = key_runs(a), key_runs(b)
    if ra.keys() != rb.keys():
        differences.append(f"different seeds: {sorted(ra.keys() ^ rb.keys())}")
    for seed in sorted(ra.keys() & rb.keys()):
        if ra[seed] != rb[seed]:
            differences.append(f"run {seed}: {ra[seed]} vs {rb[seed]}")
    worst = {name: largest_difference(a[name], b[name]) for name in ("arcs", "stops")}
    for name, value in worst.items():
        if value > TOLERANCE:
            differences.append(f"{name} differ: {len(a[name])} vs {len(b[name])} entries, largest difference {value:.2e}")
    if a["summary"]["contacts"] != b["summary"]["contacts"]:
        differences.append(f"contacts: {a['summary']['contacts']} vs {b['summary']['contacts']}")
    va, vb = a["summary"]["visibility"], b["summary"]["visibility"]
    camera = "camera counts the same" if va == vb else f"camera counts differ (renderer): {va} vs {vb}"
    if differences:
        print(f"DIFFERENT: {len(differences)} differences; {camera}")
        print("\n".join(differences[:40]))
        sys.exit(1)
    s = b["summary"]
    print(f"same as the laptop run by run: {s['reached']}/{s['runs']} reached 3 cycles; arcs and stops within "
          f"{max(worst.values()):.1e}; {camera}")


if __name__ == "__main__":
    main()
