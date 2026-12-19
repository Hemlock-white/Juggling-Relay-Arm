"""Where is the hand when the policy starts closing the fingers on the first pick? Hand minus ball (cm), per run."""
import sys, numpy as np
from pathlib import Path
from juggling.evaluate import ActController
from juggling.relay2_env import RelayEnv2, pick_spot
ckpt, replan = Path(sys.argv[1]), int(sys.argv[2])
act = ActController(ckpt, replan, False)
env = RelayEnv2(render=True); d, i = env.data, env.ids; tcp = env.model.site("toss_tcp").id
rows = []
for seed in range(20000, 20010):
    obs, queue, opened, closed_at = env.reset(seed, gust=0.08), [], False, None
    ball0 = d.xpos[i.ball_body].copy()
    while env.time < 4.0 and env.failure is None and closed_at is None:
        if not queue:
            queue = list(act.plan([obs])[0])
        a = queue.pop(0)
        if a[14] < 0.5 and env.time > 0.5:
            closed_at = (env.time, (d.site_xpos[tcp] - d.xpos[i.ball_body]) * 100, d.xpos[i.ball_body].copy())
            break
        obs, done, _ = env.step(a)
    rel = (ball0 - pick_spot(env.cfg)) * 100
    if closed_at:
        t, off, b = closed_at
        rows.append((rel[0], rel[1], off[0], off[1], off[2]))
        print(f"seed {seed}: ball at x {rel[0]:+.1f} y {rel[1]:+.1f} cm from the pick spot; closes at {t:.2f} s with the hand {off[0]:+.1f}, {off[1]:+.1f}, {off[2]:+.1f} cm from the ball", flush=True)
    else:
        print(f"seed {seed}: ball at x {rel[0]:+.1f} y {rel[1]:+.1f}; no close before 4 s", flush=True)
r = np.array(rows)
if len(r):
    print("mean offset x %.1f y %.1f z %.1f cm; |offset| x %.1f y %.1f" % (*r[:, 2:].mean(0), *np.abs(r[:, 2:4]).mean(0)))
    print("corr(ball x, hand x - ball x) %.2f ; corr(ball y, hand y - ball y) %.2f" % (np.corrcoef(r[:, 0], r[:, 2])[0, 1], np.corrcoef(r[:, 1], r[:, 3])[0, 1]))
