"""Same moment, two renderings: the policy's planned actions from the recorded (Brev-rendered) images vs from the laptop re-render.

Replays the script from each episode's seed (deterministic before the release), so the laptop renders the exact recorded state.
Prints, every 10 frames up to frame 150 (3 s, past the pick), the largest difference between the two 25-step plans: per arm (radians),
the gripper command (0-1, above 0.5 = open) and in how many of the 25 steps the open/close decision differs.
Action layout: cup (left) arm 0-6, toss (right) arm 7-13, gripper 14.
"""
import io, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from PIL import Image
from juggling.relay2_env import RelayEnv2
from juggling.relay2_expert import RelayExpert2
from juggling.evaluate import ActController

ckpt = Path.home() / "juggling/train/act_v2b/checkpoints/016000/pretrained_model"
root = Path.home() / "juggling/datasets/v2b_catch"
seeds = json.loads((root / "recording.json").read_text())["seeds"]
table = pq.read_table(sorted((root / "data").rglob("*.parquet"))[0], columns=["episode_index", "frame_index", "observation.state", "observation.images.front", "observation.images.side"]).to_pandas()
act = ActController(ckpt, 25, False)
env = RelayEnv2(render=True)
expert = RelayExpert2(env)
png = lambda b: np.asarray(Image.open(io.BytesIO(b["bytes"])))
report = {}
for ep in map(int, sys.argv[1:]):
    rows = table[table.episode_index == ep].set_index("frame_index")
    obs = env.reset(seeds[ep]); expert.reset()
    lines = []
    for k in range(151):
        if k % 10 == 0:
            rec = rows.loc[k]
            recorded = {"state": np.asarray(rec["observation.state"], dtype=np.float32), "front": png(rec["observation.images.front"]), "side": png(rec["observation.images.side"])}
            a_rec, a_here, a_again = act.plan([recorded])[0], act.plan([obs])[0], act.plan([obs])[0]
            lines.append({"frame": k, "state_diff": float(np.abs(recorded["state"] - obs["state"]).max()),
                          "cup_arm_max_rad": round(float(np.abs(a_rec - a_here)[:, :7].max()), 4),
                          "toss_arm_max_rad": round(float(np.abs(a_rec - a_here)[:, 7:14].max()), 4),
                          "grip_max": round(float(np.abs(a_rec - a_here)[:, 14].max()), 3),
                          "grip_rec_min_max": [round(float(a_rec[:, 14].min()), 2), round(float(a_rec[:, 14].max()), 2)],
                          "grip_here_min_max": [round(float(a_here[:, 14].min()), 2), round(float(a_here[:, 14].max()), 2)],
                          "grip_flips": int(((a_rec[:, 14] > 0.5) != (a_here[:, 14] > 0.5)).sum()),
                          "same_input_twice": float(np.abs(a_here - a_again).max()),
                          "toss_plan_span_rad": round(float(np.ptp(a_rec[:, 7:14], axis=0).max()), 4)})
        obs, done, _ = env.step(expert.action().astype(np.float32))
    report[ep] = lines
    for l in lines: print(ep, l, flush=True)
(Path.home() / "juggling/results/action_diff.json").write_text(json.dumps(report, indent=1))
