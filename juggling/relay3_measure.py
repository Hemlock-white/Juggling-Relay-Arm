"""Relay v2 round 3: the measurements behind the pick area and the continuous pick-up (script only, no policy).

    python -m juggling.relay3_measure --out relay3_measure.json --workers 15

1. Where rolled balls stop: pushed scripted runs of 60 s (seeds 30000-30029, outside every other seed set); the ball's
   position at the start of every cycle after the first, relative to the pick spot.
2. When the fingers reach the ball: in the same runs, the time from the start of "close" until the finger joints stop
   moving (less than 0.05 mm per control step).
3. Joint speeds of the planned pick-up and toss, continuous and with stops, for balls on a 5 x 5 grid over the pick area:
   the largest share of the FR3 joint speed limits anywhere in the motion.
4. Script picks per cell: one cycle from the start with the ball in each of the 9 cells (3 seeds each).
"""
import argparse, json, multiprocessing as mp
import numpy as np
from juggling.config import JOINT_SPEED_LIMIT, WORK_DIR


def rolled(seed):
    from juggling.relay2_env import RelayEnv2, pick_spot
    from juggling.relay2_expert import RelayExpert2
    env = RelayEnv2(render=False); expert = RelayExpert2(env)
    env.reset(seed, gust=0.08); expert.reset()
    spot, d, i = pick_spot(env.cfg), env.data, env.ids
    stops, closes, done = [], [], False
    close_at, last_q, still_since, cycle = None, None, None, -1
    while not done:
        if expert.cycle != cycle:  # a new cycle has started: where is the ball?
            cycle = expert.cycle
            if cycle >= 1:
                stops.append((d.xpos[i.ball_body] - spot).round(4).tolist())
            close_at, still_since = expert.t0 + expert.motion.start_of("close"), None
        q = float(d.qpos[i.finger_q].mean())
        if close_at is not None and env.time >= close_at - 1e-9 and still_since is None and last_q is not None:
            if abs(q - last_q) < 5e-5 and env.time > close_at + 0.04:
                still_since = env.time
                closes.append(round(env.time - close_at, 3))
        last_q = q
        _, done, _ = env.step(expert.action())
    return {"seed": seed, "cycles": env.cycles, "failure": env.failure, "stops": stops, "fingers_stop_after": closes}


def speeds():
    from juggling.relay2_env import REST_AREA, RELAY2, pick_spot, resting_pose2
    from juggling.relay_env import relay_plan_config
    from juggling.toss_env import _toss_model
    from juggling.toss_plan import TossArm, plan_toss
    cfg = relay_plan_config(RELAY2)
    model, _ = _toss_model(RELAY2, "relay2")
    arm, limit = TossArm(model), np.array(JOINT_SPEED_LIMIT)
    start, ready, target = resting_pose2(RELAY2), np.array(RELAY2.toss_plan.q_ready), np.array(RELAY2.toss.target_centre)
    (x0, x1), (y0, y1) = REST_AREA
    rows = []
    for x in np.linspace(x0, x1, 5):
        for y in np.linspace(y0, y1, 5):
            ball = pick_spot(RELAY2) + [x, y, 0]
            row = {"ball": [round(float(x), 3), round(float(y), 3)]}
            for name, continuous in (("continuous", True), ("with stops", False)):
                try:
                    motion = plan_toss(arm, start, ball, target, cfg, via=ready, grasp_from=ready, through_via=True, continuous=continuous)
                except RuntimeError as exc:
                    row[name] = str(exc); continue
                ts = np.arange(0, motion.duration, 0.002)
                v = np.array([motion(t)[1] for t in ts])
                share = np.abs(v) / limit
                pick = ts < motion.start_of("swing")  # the pick-up and wind-up, before the swing
                row[name] = {"max_share": round(float(share.max()), 3), "pick_up_max_share": round(float(share[pick].max()), 3),
                             "joint": int(share.max(0).argmax()) + 1, "duration": round(motion.duration, 3)}
            rows.append(row)
    return rows


def cell_pick(job):
    seed, cell = job
    from juggling.relay2_env import RelayEnv2
    from juggling.relay2_expert import RelayExpert2
    env = RelayEnv2(render=False); expert = RelayExpert2(env)
    env.reset(seed, gust=0.0, ball_cell=cell); expert.reset()
    done = False
    while not done and env.picks[0]["lifted"] is None:
        _, done, _ = env.step(expert.action())
    return {"seed": seed, "cell": cell, "ball": env.picks[0]["ball"], "lifted": env.picks[0]["lifted"], "failure": env.failure}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        runs = pool.map(rolled, range(30000, 30000 + args.runs))
        cells = pool.map(cell_pick, [(31000 + 10 * c + k, c) for c in range(9) for k in range(3)])
    stops = np.array([s for r in runs for s in r["stops"]])
    closes = np.array([c for r in runs for c in r["fingers_stop_after"]])
    out = {
        "runs": [{k: r[k] for k in ("seed", "cycles", "failure")} for r in runs],
        "stops": {"n": len(stops), "x": [float(stops[:, 0].min()), float(np.median(stops[:, 0])), float(stops[:, 0].max())],
                  "y": [float(stops[:, 1].min()), float(np.median(stops[:, 1])), float(stops[:, 1].max())], "all": stops.tolist()},
        "fingers_stop_after": {"n": len(closes), "min": float(closes.min()), "median": float(np.median(closes)), "max": float(closes.max())},
        "speeds": speeds(), "cell_picks": cells,
    }
    (WORK_DIR / "results" / args.out).write_text(json.dumps(out, indent=1) + "\n")
    print("runs:", [(r["seed"], r["cycles"], r["failure"]) for r in runs])
    print("stops (relative to the pick spot, m):", {k: out["stops"][k] for k in ("n", "x", "y")})
    print("fingers stop after (s):", out["fingers_stop_after"])
    worst = {name: max(r[name]["max_share"] for r in out["speeds"] if isinstance(r.get(name), dict)) for name in ("continuous", "with stops")}
    failed = [(r["ball"], r[n]) for r in out["speeds"] for n in ("continuous", "with stops") if not isinstance(r.get(n), dict)]
    print("largest share of the joint speed limits:", worst, "plan failures:", failed)
    print("cell picks:", [(c["cell"], c["lifted"], c["failure"]) for c in cells])


if __name__ == "__main__":
    main()
