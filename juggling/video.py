"""Film controllers side by side on the same throws.

    python -m juggling.video --out demo.mp4 --seeds 10003 10017 \
        --panel "Scripted expert" expert --panel "Round 0 data" <checkpoint> --panel "Round 1 data" <checkpoint>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import WORK_DIR
from .env import CatchEnv
from .evaluate import ActController
from .expert import CatchExpert

SIZE = (480, 400)  # width, height of one panel
SLOW = 2  # shown at half speed; the flight lasts only half a second
COLOURS = {"caught": (70, 190, 90), "missed": (225, 80, 70), "": (235, 235, 235)}


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def film(env: CatchEnv, controller, seed: int) -> tuple[list[np.ndarray], bool]:
    camera = mujoco.Renderer(env.model, SIZE[1], SIZE[0])
    obs, frames, done, info = env.reset(seed), [], False, {"success": False}
    expert = CatchExpert(env)
    expert.reset()
    while not done:
        if controller == "expert":
            actions = [expert.action()]
        elif controller == "still":
            actions = [env.home]
        else:
            actions = controller.plan([obs])[0]
        for action in actions:
            camera.update_scene(env.data, "video")
            frames.append(camera.render().copy())
            obs, done, info = env.step(action)
            if done:
                break
    camera.update_scene(env.data, "video")
    frames.append(camera.render().copy())
    camera.close()
    return frames, info["success"]


def label(frame: np.ndarray, title: str, verdict: str) -> np.ndarray:
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    draw.text((12, 10), title, font=_font(20), fill=(255, 255, 255))
    if verdict:
        draw.text((12, 36), verdict, font=_font(20), fill=COLOURS[verdict])
    return np.asarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--panel", nargs=2, action="append", metavar=("TITLE", "CONTROLLER"), required=True, help="CONTROLLER is expert, still or a checkpoint directory")
    parser.add_argument("--replan", type=int, default=5)
    args = parser.parse_args()

    controllers = [(t, c if c in ("expert", "still") else ActController(Path(c), args.replan, False)) for t, c in args.panel]
    env = CatchEnv(render=True)
    out = Path(args.out) if Path(args.out).is_absolute() else WORK_DIR / "results" / args.out
    with imageio.get_writer(out, fps=50 // SLOW, quality=8, macro_block_size=None) as writer:
        for seed in args.seeds:
            clips = [(title, *film(env, controller, seed)) for title, controller in controllers]
            length = max(len(frames) for _, frames, _ in clips) + 15
            for i in range(length):
                panels = []
                for title, frames, success in clips:
                    over = i >= len(frames) - 1
                    panels.append(label(frames[min(i, len(frames) - 1)], title, ("caught" if success else "missed") if over else ""))
                writer.append_data(np.hstack(panels))
            print(seed, {title: success for title, _, success in clips}, flush=True)
    print(out)


if __name__ == "__main__":
    main()
