"""One policy run: print each phase change and, while stuck, where the hand, cup and ball are."""
import sys
from pathlib import Path

import numpy as np

from juggling.evaluate import ActController
from juggling.relay2_env import RelayEnv2

ckpt, seed, replan, until = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
act = ActController(ckpt, replan, False)
env = RelayEnv2(render=True)
obs, done, queue, phase, last = env.reset(seed, gust=0.08), False, [], None, -9.0
m, d, i = env.model, env.data, env.ids
tcp = m.site("toss_tcp").id
while not done and env.time < until:
    if not queue:
        queue = list(act.plan([obs])[0])
    obs, done, _ = env.step(queue.pop(0))
    if env.phase != phase or env.time - last >= 0.5:
        phase, last = env.phase, env.time
        print(f"t={env.time:5.2f} cycles={env.cycles} phase={env.phase:9s} hand={np.round(d.site_xpos[tcp], 3).tolist()} "
              f"fingers={d.qpos[i.finger_q].mean():.3f} ball={np.round(d.xpos[i.ball_body], 3).tolist()} cup={np.round(d.site_xpos[i.cup_site], 3).tolist()}")
print("end", env.cycles, env.failure, round(env.time, 2))
