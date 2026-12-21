"""Where does the ball rest when each cycle starts? Script, pushes on, 3 cycles per seed."""
import sys

import numpy as np

from juggling.relay2_env import RelayEnv2, pick_spot
from juggling.relay2_expert import RelayExpert2

env = RelayEnv2(render=False)
expert = RelayExpert2(env)
print("pick spot", np.round(pick_spot(env.cfg), 4).tolist())
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    env.reset(seed, gust=0.08)
    expert.reset()
    rests, cycle, done = [], -1, False
    while not done and env.cycles < 3:
        if env.cycles != cycle:
            cycle = env.cycles
            rests.append(np.round(env.data.xpos[env.ids.ball_body], 4).tolist())
        _, done, _ = env.step(expert.action())
    print(seed, "cycles", env.cycles, "ball at cycle starts (y):", [r[1] for r in rests], "x:", [r[0] for r in rests])
