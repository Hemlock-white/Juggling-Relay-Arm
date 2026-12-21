"""Compare the first recorded frame of v2b_catch episodes (rendered on the Brev L4) with the same frame rendered here.

    python juggling/brev/render_diff.py 0 1 2 3   (writes results/render_diff.json, and render_diff_front.png and _side.png: recorded | here | difference x 8)
"""
import io, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from PIL import Image
from juggling.relay2_env import RelayEnv2

root = Path.home() / "juggling/datasets/v2b_catch"
seeds = json.loads((root / "recording.json").read_text())["seeds"]
table = pq.read_table(sorted((root / "data").rglob("*.parquet"))[0], columns=["episode_index", "frame_index", "observation.state", "observation.images.front", "observation.images.side"]).to_pandas()
env = RelayEnv2(render=True)
out = {}
for ep in map(int, sys.argv[1:]):
    rows = table[table.episode_index == ep]
    first = rows[rows.frame_index == 0].iloc[0]
    obs = env.reset(seeds[ep])
    res = {"frames": len(rows), "state_diff": float(np.abs(np.asarray(first["observation.state"]) - obs["state"]).max())}
    for cam in ("front", "side"):
        rec = np.asarray(Image.open(io.BytesIO(first[f"observation.images.{cam}"]["bytes"]))).astype(int)
        here = np.asarray(obs[cam]).astype(int)
        d = np.abs(rec - here)
        res[cam] = {"shape": list(here.shape), "mean_abs": round(float(d.mean()), 3), "max": int(d.max()), "share_over_8": round(float((d > 8).mean()), 4), "share_any": round(float((d > 0).mean()), 4)}
        if ep == int(sys.argv[1]):
            Image.fromarray(np.concatenate([rec[..., 0], here[..., 0], np.clip(d[..., 0] * 8, 0, 255)], 1).astype(np.uint8)).save(str(Path.home() / f"juggling/results/render_diff_{cam}.png"))
    out[ep] = res
print(json.dumps(out, indent=1))
(Path.home() / "juggling/results/render_diff.json").write_text(json.dumps(out, indent=1) + "\n")
