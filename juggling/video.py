"""Film controllers side by side on the same throws.

    python -m juggling.video --out demo.mp4 --seeds 10003 10017 \
        --panel "Scripted expert" expert --panel "Round 0 data" <checkpoint> --panel "Round 1 data" <checkpoint>

Add ``--task toss`` for Stage 2 (controllers: expert, blind or a checkpoint) or ``--task relay`` for Stage 3 (expert, still
or a checkpoint; the clip ends after ``--cycles`` cycles).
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

SIZE = (480, 400)  # width, height of one panel
SLOW = 2  # shown at half speed; the flight lasts only half a second
COLOURS = {"caught": (70, 190, 90), "missed": (225, 80, 70), "": (235, 235, 235)}


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def film(env: CatchEnv, expert, controller, seed: int, cycles: int = 3) -> tuple[list[np.ndarray], bool]:
    camera = mujoco.Renderer(env.model, SIZE[1], SIZE[0])
    obs, frames, done, info = env.reset(seed), [], False, {"success": False}
    relay = hasattr(env, "cycles")
    if controller == "blind":
        goal, env.target = env.target, np.array(env.cfg.toss.target_centre)
        expert.reset()
        env.target = goal
    elif controller == "expert" or (relay and controller == "still"):
        expert.reset()
    while not done and not (relay and env.cycles >= cycles):
        if controller in ("expert", "blind") or (relay and controller == "still"):
            actions = [expert.action()]
        elif controller == "still":
            actions = [env.home]
        else:
            actions = controller.plan([obs])[0]
        for action in actions:
            camera.update_scene(env.data, "video")
            frames.append(camera.render().copy())
            obs, done, info = env.step(action)
            if done or (relay and env.cycles >= cycles):
                break
    if relay:
        info = {"success": env.cycles >= cycles}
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
    parser.add_argument("--panel", nargs=2, action="append", metavar=("TITLE", "CONTROLLER"), required=True, help="CONTROLLER is expert, still (catch), blind (toss) or a checkpoint directory")
    parser.add_argument("--task", choices=("catch", "toss", "relay"), default="catch")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--gust", type=float, help="Relay only: largest push (default from the config, 0 = calm).")
    parser.add_argument("--slow", type=int, default=SLOW, help="1 = real time, 2 = half speed")
    parser.add_argument("--replan", type=int, default=5)
    args = parser.parse_args()

    controllers = [(t, c if c in ("expert", "still", "blind") else ActController(Path(c), args.replan, False)) for t, c in args.panel]
    if args.task == "relay":
        from .relay_env import RelayEnv as Env
        from .relay_expert import RelayExpert as Expert
    elif args.task == "toss":
        from .toss_env import TossEnv as Env
        from .toss_expert import TossExpert as Expert
    else:
        from .env import CatchEnv as Env
        from .expert import CatchExpert as Expert
    env = Env(render=True)
    expert = Expert(env)
    experts = {"still": Expert(env, catch=False)} if args.task == "relay" else {}
    if args.task == "relay" and args.gust is not None:
        reset = env.reset
        env.reset = lambda seed: reset(seed, gust=args.gust)
    out = Path(args.out) if Path(args.out).is_absolute() else WORK_DIR / "results" / args.out
    with imageio.get_writer(out, fps=50 // args.slow, quality=8, macro_block_size=None) as writer:
        for seed in args.seeds:
            clips = [(title, *film(env, experts.get(controller, expert), controller, seed, args.cycles)) for title, controller in controllers]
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
