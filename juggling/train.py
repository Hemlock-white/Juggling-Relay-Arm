"""Train LeRobot's ACT policy on a recorded dataset.

    python -m juggling.train --dataset catch_round1 --name act_round1

Same model, loss and checkpoint format as ``lerobot-train``. The difference is the data path: the images are kept in GPU
memory instead of being read from disk, which is what makes training practical on a laptop. Each grey frame is stored
once; the 3-channel images (now, 40 ms ago, 80 ms ago) are put together on the fly exactly as the environment does.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from .config import DEFAULT, WORK_DIR

VALIDATION_SHARE = 0.1


def cameras(root: Path) -> list[str]:
    """Camera names, read from the dataset: ("front", "overhead") up to Stage 3, ("front", "side") for relay v2."""
    import json

    features = json.loads((root / "meta" / "info.json").read_text())["features"]
    return [k.removeprefix("observation.images.") for k in features if k.startswith("observation.images.")]


def _decode(batch: list[bytes]) -> np.ndarray:
    from PIL import Image

    return np.stack([np.asarray(Image.open(io.BytesIO(b))) for b in batch])


class FrameStore:
    """A whole dataset in GPU memory."""

    def __init__(self, root: Path, device: str, check: int = 200, frames_device: str | None = None):
        shards = sorted((root / "data").glob("**/*.parquet"))
        self.cameras = names = cameras(root)
        columns = ["episode_index", "frame_index", "observation.state", "action"]
        numbers = {c: [] for c in columns}
        # Images go to the GPU a few rows at a time, so the whole dataset is never held in the laptop's shared RAM.
        rows, filled = sum(pq.ParquetFile(s).metadata.num_rows for s in shards), dict.fromkeys(names, 0)
        shape = (rows, DEFAULT.camera.height, DEFAULT.camera.width)
        # "png": keep the recorded (already stacked) images compressed in memory and decode each batch; about a fifth of the
        # memory of the decoded frames, for datasets too big for the GPU and the laptop's shared RAM.
        self.png = frames_device == "png"
        self.frames_device = None if self.png else frames_device or device
        if self.png:
            self.frames, self._pool = {c: [] for c in names}, ThreadPoolExecutor(max_workers=6)
        else:
            self.frames = {c: torch.empty(shape, dtype=torch.uint8, device=self.frames_device) for c in names}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for shard in shards:
                for table in pq.ParquetFile(shard).iter_batches(batch_size=256, columns=columns + [f"observation.images.{c}" for c in names]):
                    for c in columns:
                        values = table.column(c).to_numpy(zero_copy_only=False)
                        numbers[c].append(np.stack(values) if c in columns[2:] else values)
                    for camera in names:
                        data = [row["bytes"] for row in table.column(f"observation.images.{camera}").to_pylist()]
                        if self.png:
                            self.frames[camera].extend(data)
                            filled[camera] += len(data)
                            continue
                        for images in pool.map(_decode, [data[i : i + 64] for i in range(0, len(data), 64)]):
                            at = filled[camera]
                            self.frames[camera][at : at + len(images)] = torch.from_numpy(images[..., 0].copy()).to(self.frames_device)
                            filled[camera] += len(images)
        merged = {c: np.concatenate(v) for c, v in numbers.items()}
        episode = merged["episode_index"]
        assert (np.diff(episode) >= 0).all(), "episodes must be stored in order"
        starts = np.flatnonzero(np.r_[True, np.diff(episode) > 0])
        lengths = np.diff(np.r_[starts, len(episode)])
        to = lambda a, t=None: torch.as_tensor(a, dtype=t, device=device)  # noqa: E731
        self.device, self.episodes = device, len(starts)
        self.episode = to(episode.copy(), torch.long)
        self.start = to(np.repeat(starts, lengths), torch.long)
        self.end = to(np.repeat(starts + lengths - 1, lengths), torch.long)
        self.state = to(merged["observation.state"].astype(np.float32))
        self.action = to(merged["action"].astype(np.float32))
        assert all(n == rows for n in filled.values()), "some frames were not loaded"
        self.ages = to(DEFAULT.camera.stack_steps, torch.long)
        self._check_stacking(shards, check)

    def __len__(self) -> int:
        return len(self.episode)

    def images(self, index: torch.Tensor, camera: str) -> torch.Tensor:
        if self.png:
            rows, data = index.cpu().numpy(), self.frames[camera]
            parts = self._pool.map(_decode, [[data[i] for i in rows[k : k + 8]] for k in range(0, len(rows), 8)])
            return torch.from_numpy(np.concatenate(list(parts))).permute(0, 3, 1, 2).to(self.device)
        history = torch.maximum(index[:, None] - self.ages, self.start[index][:, None])
        return self.frames[camera][history.to(self.frames_device)].to(self.device)

    def _check_stacking(self, shards: list[Path], n: int) -> None:
        """The images built here must equal the recorded ones."""
        table = next(pq.ParquetFile(shards[0]).iter_batches(batch_size=1000, columns=[f"observation.images.{c}" for c in self.cameras]))
        rows = np.unique(np.linspace(0, table.num_rows - 1, n).astype(int))
        for camera in self.cameras:
            recorded = _decode([table.column(f"observation.images.{camera}")[int(i)].as_py()["bytes"] for i in rows])
            built = self.images(torch.as_tensor(rows, device=self.device), camera).permute(0, 2, 3, 1).cpu().numpy()
            if not np.array_equal(recorded, built):
                raise RuntimeError(f"Rebuilt {camera} images differ from the recorded ones")

    def batch(self, index: torch.Tensor, chunk: int, single_image: bool, brightness: float = 0.0) -> dict[str, torch.Tensor]:
        ahead = index[:, None] + torch.arange(chunk, device=self.device)
        end = self.end[index][:, None]
        batch = {"observation.state": self.state[index], "action": self.action[torch.minimum(ahead, end)], "action_is_pad": ahead > end}
        for camera in self.cameras:
            images = self.images(index, camera).float() / 255.0
            if single_image:
                images = images[:, :1].expand(-1, 3, -1, -1)
            if brightness:
                gain = 1.0 + brightness * (2 * torch.rand(len(index), 1, 1, 1, device=self.device) - 1)
                images = (images * gain).clamp(0, 1)
            batch[f"observation.images.{camera}"] = images
        return batch


def make_policy(root: Path, chunk: int, replan: int, device: str, state_size: int = 7, action_size: int = 7):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cam, names = DEFAULT.camera, cameras(root)
    visual = PolicyFeature(type=FeatureType.VISUAL, shape=(3, cam.height, cam.width))
    config = ACTConfig(
        chunk_size=chunk, n_action_steps=replan, device=device, push_to_hub=False,
        input_features={
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(state_size,)), **{f"observation.images.{c}": visual for c in names},
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(action_size,))},
    )
    stats = {k: {s: torch.as_tensor(np.asarray(v), dtype=torch.float32) for s, v in d.items()} for k, d in LeRobotDatasetMetadata(f"juggling/{root.name}", root=root).stats.items()}
    for camera in names:  # ImageNet statistics, the lerobot-train default
        stats[f"observation.images.{camera}"] = {
            "mean": torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), "std": torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1),
        }
    pre, post = make_pre_post_processors(config, dataset_stats=stats)
    return ACTPolicy(config).to(device), pre, post


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=5e-5)
    parser.add_argument("--chunk", type=int, default=25, help="Actions predicted at once (25 = 0.5 s).")
    parser.add_argument("--replan", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--single-image", action="store_true", help="Show only the newest image (motion is not visible).")
    parser.add_argument("--brightness", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--frames-on", choices=("gpu", "cpu", "png"), default="gpu",
                        help="cpu: decoded images in the laptop's memory; png: compressed images in memory, decoded per batch (for datasets over about 21,000 frames)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = "cuda"
    root, out = WORK_DIR / "datasets" / args.dataset, WORK_DIR / "train" / args.name
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    store = FrameStore(root, device, frames_device=None if args.frames_on == "gpu" else args.frames_on)
    rng = np.random.default_rng(args.seed)
    held_out = np.sort(rng.choice(store.episodes, max(1, round(VALIDATION_SHARE * store.episodes)), replace=False))
    is_val = torch.isin(store.episode, torch.as_tensor(held_out, device=device))
    train_index, val_index = torch.nonzero(~is_val).squeeze(1), torch.nonzero(is_val).squeeze(1)
    print(f"{args.dataset}: {store.episodes} episodes, {len(train_index)} training and {len(val_index)} validation frames, loaded in {time.time() - start:.0f} s", flush=True)

    policy, pre, post = make_policy(root, args.chunk, args.replan, device, store.state.shape[1], store.action.shape[1])
    backbone = [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad]
    others = [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": others, "lr": args.lr}, {"params": backbone, "lr": args.backbone_lr}], weight_decay=1e-4, fused=True)
    warmup = min(500, args.steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps))))
    )
    (out / "config.json").write_text(json.dumps({**vars(args), "validation_episodes": held_out.tolist()}, indent=2) + "\n")
    log = (out / "log.jsonl").open("w")

    def save(step: int) -> None:
        target = out / "checkpoints" / f"{step:06d}" / "pretrained_model"
        policy.save_pretrained(target)
        pre.save_pretrained(target)
        post.save_pretrained(target)

    @torch.no_grad()
    def validation_loss() -> float:
        policy.eval()
        total = weight = 0.0
        for part in val_index.split(64):
            batch = pre(store.batch(part, args.chunk, args.single_image))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predicted = policy.predict_action_chunk(batch)
            error = (predicted.float() - batch["action"]).abs().mean(-1)
            mask = ~batch["action_is_pad"]
            total, weight = total + float((error * mask).sum()), weight + float(mask.sum())
        policy.train()
        return total / weight

    policy.train()
    running, clock = [], time.time()
    for step in range(1, args.steps + 1):
        index = train_index[torch.randint(len(train_index), (args.batch_size,), device=device)]
        batch = pre(store.batch(index, args.chunk, args.single_image, args.brightness))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = policy.forward(batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        if step % 10 == 0:
            running.append(parts["l1_loss"])
        if step % 500 == 0 or step == args.steps:
            record = {
                "step": step, "train_l1": float(np.mean(running)), "val_l1": validation_loss(), "kl": parts.get("kld_loss"),
                "steps_per_s": round((500 if step % 500 == 0 else step % 500) / (time.time() - clock), 2), "minutes": round((time.time() - start) / 60, 1),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)
            running, clock = [], time.time()
        if step % args.save_every == 0 or step == args.steps:
            save(step)
    print(f"Finished in {(time.time() - start) / 60:.1f} min: {out}")


if __name__ == "__main__":
    main()
