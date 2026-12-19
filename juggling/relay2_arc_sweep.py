"""Relay v2: which juggling arcs can the FR3 throw? (Used to choose the arc; results in docs/juggling_relay.md, section 9.)

    python -m juggling.relay2_arc_sweep OUT.json 90

For each (rise above the release, sideways distance), sample random release poses as the relay v2 toss search does, and
count those that pass the full check (pick-up reachable, plannable for the centre and corners of the target area, inside
joint limits, no collision). The flight time is left free (0.25-0.80 s). The second argument is seconds per arc.
"""
import json, os, sys, time
import multiprocessing as mp
import numpy as np

def job(args):
    rise, side, seconds, seed = args
    os.environ["JUGGLING_TOSS_VARIANT"] = "relay2"
    import juggling.toss_search as ts
    from scipy.optimize import linprog
    ts.RISE, ts.SIDEWAYS, ts.FLIGHT = rise, side, (0.25, 0.80)
    s = ts.Scorer(); arm = s.arm
    rng = np.random.default_rng(seed); lo, hi = arm.lo + 0.3, arm.hi - 0.3
    n_pre, shares, usable, start = 0, [], [], time.time()
    while time.time() - start < seconds:
        q = rng.uniform(lo, hi)
        p, r = arm.pose(q)
        if not (0.40 < p[0] < 0.85 and -0.40 < p[1] < 0.10 and 0.60 < p[2] < 1.2) or not s.arc_ok(q):
            continue
        v = s.velocity(q); sp = np.linalg.norm(v)
        if sp > 2.0 or r[:, 2] @ v / sp < -0.3:
            continue
        q = s.turn_fingers(q, v)
        if q is None:
            continue
        n_pre += 1
        jr, jp = arm.jacobian(q)[::-1]
        y = arm.pose(q)[1][:, 1]
        tilt = (np.eye(3) - np.outer(y, y)) @ jr
        a_ub = np.vstack([np.c_[np.diag(1 / ts.SPEED), -np.ones(7)], np.c_[-np.diag(1 / ts.SPEED), -np.ones(7)], np.c_[tilt, np.zeros(3)], np.c_[-tilt, np.zeros(3)]])
        best = linprog(np.r_[np.zeros(7), 1], A_ub=a_ub, b_ub=np.r_[np.zeros(14), 2.0 * np.ones(6)], A_eq=np.c_[jp, np.zeros(3)], b_eq=v, bounds=[(None, None)] * 7 + [(0, None)], method="highs")
        if not best.success:
            continue
        shares.append(float(best.x[7]))
        if best.x[7] < 0.95 and (good := s(q, best.x[:7], limit=0.95)):
            good["speed_at_release"] = float(sp)
            usable.append(good)
    usable.sort(key=ts.cost)
    keep = ("share", "hand_speed", "speed_at_release", "flight_time", "release", "torque")
    return {"rise": rise, "side": side, "candidates": n_pre,
            "share_q": [round(float(x), 2) for x in np.quantile(shares, [0, 0.05, 0.5])] if shares else None,
            "under85_at_release": int(sum(x < 0.85 for x in shares)),
            "usable95": len(usable), "usable85": sum(u["share"] <= 0.85 for u in usable),
            "best": [{k: (np.round(u[k], 3).tolist() if k == "release" else round(u[k], 3)) for k in keep} for u in usable[:3]]}

if __name__ == "__main__":
    rises, sides, seconds = [0.08, 0.10, 0.12, 0.14], [0.25, 0.30, 0.35], float(sys.argv[2])
    jobs = [(h, d, seconds, 7 + i) for i, (h, d) in enumerate((h, d) for h in rises for d in sides)]
    out = []
    with mp.get_context("spawn").Pool(3) as pool:
        for res in pool.imap_unordered(job, jobs):
            out.append(res)
            print(json.dumps({k: res[k] for k in ("rise", "side", "candidates", "share_q", "under85_at_release", "usable95", "usable85")}), flush=True)
    out.sort(key=lambda r: (r["rise"], r["side"]))
    open(sys.argv[1], "w").write(json.dumps(out, indent=1))
