"""Size of pure arithmetic differences: the same recorded inputs (v2b_catch episode 0, every 10 frames to 150) planned on this
GPU and on the CPU. Run once with the GPU, once with CUDA_VISIBLE_DEVICES= ; the second run compares against the first."""
import io, json, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from PIL import Image
from juggling.evaluate import ActController

ckpt = Path.home() / "juggling/train/act_v2b/checkpoints/016000/pretrained_model"
root = Path.home() / "juggling/datasets/v2b_catch"
table = pq.read_table(sorted((root / "data").rglob("*.parquet"))[0], columns=["episode_index", "frame_index", "observation.state", "observation.images.front", "observation.images.side"]).to_pandas()
rows = table[table.episode_index == 0].set_index("frame_index")
png = lambda b: np.asarray(Image.open(io.BytesIO(b["bytes"])))
import torch
if torch.cuda.is_available():
    act = ActController(ckpt, 25, False)
else:  # the saved processors name cuda as their device; override it
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors
    act = ActController.__new__(ActController)
    act.torch, act.replan, act.single_image, act.device = torch, 25, False, "cpu"
    act.policy = ACTPolicy.from_pretrained(ckpt).to("cpu").eval()
    over = {"device_processor": {"device": "cpu"}}
    act.pre, act.post = make_pre_post_processors(act.policy.config, pretrained_path=str(ckpt), preprocessor_overrides=over, postprocessor_overrides=over)
    act.cameras = [k.removeprefix("observation.images.") for k in act.policy.config.input_features if k.startswith("observation.images.")]
plans = np.stack([act.plan([{"state": np.asarray(rows.loc[k]["observation.state"], dtype=np.float32), "front": png(rows.loc[k]["observation.images.front"]), "side": png(rows.loc[k]["observation.images.side"])}])[0] for k in range(0, 151, 10)])
out = Path.home() / f"juggling/results/numerics_{act.device}.npy"; np.save(out, plans)
other = out.with_name("numerics_cuda.npy")
if act.device == "cpu" and other.exists():
    d = np.abs(np.load(other) - plans)
    print(json.dumps({"device": act.device, "toss_arm_max_rad": float(d[:, :, 7:14].max()), "toss_arm_median_of_max": float(np.median(d[:, :, 7:14].max(axis=(1, 2)))), "grip_max": float(d[:, :, 14].max())}))
else:
    print("saved", out, act.device)
