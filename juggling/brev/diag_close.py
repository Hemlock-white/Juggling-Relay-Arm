"""The first close and lift of the policy, every 2 steps for 1.1 s: hand - ball (cm), finger opening, grip command, held, ball height."""
import sys, numpy as np
from pathlib import Path
from juggling.evaluate import ActController
from juggling.relay2_env import RelayEnv2
ckpt, replan, seeds = Path(sys.argv[1]), int(sys.argv[2]), [int(s) for s in sys.argv[3].split(",")]
act = ActController(ckpt, replan, False)
env = RelayEnv2(render=True); d, i = env.data, env.ids; tcp = env.model.site("toss_tcp").id
for seed in seeds:
    obs, queue, start = env.reset(seed, gust=0.08), [], None
    print("seed", seed, "replan", replan)
    while env.time < 4.5 and env.failure is None:
        if not queue:
            queue = list(act.plan([obs])[0])
        a = queue.pop(0)
        if start is None and a[14] < 0.5 and env.time > 0.5:
            start = env.time
        if start is not None and env.steps % 2 == 0:
            off = (d.site_xpos[tcp] - d.xpos[i.ball_body]) * 100
            print(f"  t+{env.time - start:4.2f} hand-ball {off[0]:+5.1f} {off[1]:+5.1f} {off[2]:+5.1f} cm  finger {d.qpos[i.finger_q].mean():.4f}  grip cmd {a[14]:+.2f}  held {int(env._held())}  ball z {d.xpos[i.ball_body][2]:.3f}  phase {env.phase}")
        obs, done, _ = env.step(a)
        if start is not None and env.time - start > 1.1:
            break
