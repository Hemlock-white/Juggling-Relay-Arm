"""Where does the toss hand go during the pick? Script vs policy, one seed, every 0.5 s until the ball is held or 8 s."""
import sys
from pathlib import Path

import numpy as np

from juggling.evaluate import ActController
from juggling.relay2_env import RelayEnv2
from juggling.relay2_expert import RelayExpert2

ckpt, seed, replan = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
act = ActController(ckpt, replan, False)
for who in ("policy",):
    env = RelayEnv2(render=who == "policy")
    obs = env.reset(seed, gust=0.08)
    expert = RelayExpert2(env) if who == "script" else None
    if expert:
        expert.reset()
    m, d, i = env.model, env.data, env.ids
    site, k = m.site("toss_tcp").id, 0
    print(who, "ball at", np.round(d.xpos[i.ball_body], 3).tolist())
    while env.time < 8.0:
        queue = getattr(env, "_q", [])
        if not queue:
            queue = list(act.plan([obs])[0])
        action = queue.pop(0); env._q = queue
        obs, done, _ = env.step(action)
        k += 1
        if k % 25 == 0 or env.phase != "box" or done:
            tcp, ball = d.site_xpos[site], d.xpos[i.ball_body]
            print(f"  t={env.time:4.1f} tcp={np.round(tcp, 3).tolist()} gap={np.linalg.norm(tcp - ball):.3f} fingers={d.qpos[i.finger_q].mean():.3f} "
                  f"grip_cmd={action[-1]:.3f} phase={env.phase}")
        if env.phase != "box" or done:
            break
    print(who, "->", env.phase, env.failure)
