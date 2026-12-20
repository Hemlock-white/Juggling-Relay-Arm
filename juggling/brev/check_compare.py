"""Compare two relay3_check result files run by run (laptop against instance). Exit code 1 if anything but the camera
counts differs. The script steers from the simulator's state, so cycles, failures, times, speeds, arcs, where the balls
stopped and the contacts should be identical on every machine.

    python juggling/brev/check_compare.py results/relay3_check_30.json results/v3a_check_30.json
"""
import json
import sys


def key_runs(data: dict) -> dict:
    return {r["seed"]: {k: v for k, v in r.items() if k != "cameras"} for r in data["runs"]}


def main() -> None:
    a, b = (json.load(open(p)) for p in sys.argv[1:3])
    differences = []
    ra, rb = key_runs(a), key_runs(b)
    if ra.keys() != rb.keys():
        differences.append(f"different seeds: {sorted(ra.keys() ^ rb.keys())}")
    for seed in sorted(ra.keys() & rb.keys()):
        if ra[seed] != rb[seed]:
            differences.append(f"run {seed}: {ra[seed]} vs {rb[seed]}")
    for name in ("arcs", "stops"):
        if a[name] != b[name]:
            differences.append(f"{name} differ ({len(a[name])} vs {len(b[name])} entries)")
    if a["summary"]["contacts"] != b["summary"]["contacts"]:
        differences.append(f"contacts: {a['summary']['contacts']} vs {b['summary']['contacts']}")
    va, vb = a["summary"]["visibility"], b["summary"]["visibility"]
    camera = "camera counts the same" if va == vb else f"camera counts differ (renderer): {va} vs {vb}"
    if differences:
        print(f"DIFFERENT: {len(differences)} differences; {camera}")
        print("\n".join(differences[:40]))
        sys.exit(1)
    s = b["summary"]
    print(f"identical to the laptop run by run: {s['reached']}/{s['runs']} reached 3 cycles; {camera}")


if __name__ == "__main__":
    main()
