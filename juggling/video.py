"""Film controllers side by side on the same throws.

    python -m juggling.video --out demo.mp4 --seeds 10003 10017 \
        --panel "Scripted expert" expert --panel "Round 0 data" <checkpoint> --panel "Round 1 data" <checkpoint>

Add ``--task toss`` for Stage 2 (controllers: expert, blind or a checkpoint) or ``--task relay`` for Stage 3 (expert, still
or a checkpoint; the clip ends after ``--cycles`` cycles).

``--views video front top`` films the same runs from several angles in one pass and writes one file per angle
(``demo.mp4``, ``demo_front.mp4``, ``demo_top.mp4``): "video" is the scene's three-quarter camera, "front" looks at the
robot from the far end of the table and "top" looks straight down, with the robot at the top of the picture.
"""

from __future__ import annotations

import argparse
import zlib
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
# Free cameras for --views: (look-at point, distance, azimuth, elevation). Azimuth 180 puts the camera on the far side of
# the table looking back at the robot, so the cup arm is on the right in both views.
VIEWS = {
    "catch": {"front": ((0.45, 0.02, 0.75), 1.95, 180, -8), "top": ((0.40, 0.04, 0.45), 1.6, 180, -89.9)},
    "toss": {"front": ((0.42, 0.04, 0.50), 1.75, 180, -12), "top": ((0.40, 0.02, 0.30), 1.6, 180, -89.9)},
}
VIEWS["relay"] = VIEWS["relay2"] = VIEWS["toss"]


def cameras(task: str, views: list[str]) -> dict:
    """The camera for each view: the scene's own "video" camera, or a free camera from VIEWS."""
    out = {}
    for view in views:
        if view == "video":
            out[view] = "video"
            continue
        lookat, distance, azimuth, elevation = VIEWS[task][view]
        camera = mujoco.MjvCamera()
        camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:] = lookat
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
        out[view] = camera
    return out


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def unpack(shot: bytes) -> np.ndarray:
    return np.frombuffer(zlib.decompress(shot), np.uint8).reshape(SIZE[1], SIZE[0], 3)


def film(env: CatchEnv, expert, controller, seed: int, cycles: int = 3, views: dict | None = None) -> tuple[dict[str, list[bytes]], bool]:
    """Run one controller on one seed and keep a frame per control step from each camera in ``views``, compressed
    (``unpack`` gives the image back): raw frames of three panels and three views took about 6 GB per seed."""
    views = views or {"video": "video"}
    renderer = mujoco.Renderer(env.model, SIZE[1], SIZE[0])
    frames = {view: [] for view in views}

    def shoot() -> None:
        for view, camera in views.items():
            renderer.update_scene(env.data, camera)
            frames[view].append(zlib.compress(renderer.render().tobytes(), 1))

    obs, done, info = env.reset(seed), False, {"success": False}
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
            shoot()
            obs, done, info = env.step(action)
            if done or (relay and env.cycles >= cycles):
                break
    if relay:
        info = {"success": env.cycles >= cycles}
    shoot()
    renderer.close()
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
    parser.add_argument("--task", choices=("catch", "toss", "relay", "relay2"), default="catch")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--gust", type=float, help="Relay only: largest push (default from the config, 0 = calm).")
    parser.add_argument("--slow", type=int, default=SLOW, help="1 = real time, 2 = half speed")
    parser.add_argument("--replan", type=int, default=5)
    parser.add_argument("--views", nargs="+", choices=("video", "front", "top"), default=["video"], help="Camera angles, one file each")
    args = parser.parse_args()

    controllers = [(t, c if c in ("expert", "still", "blind") else ActController(Path(c), args.replan, False)) for t, c in args.panel]
    relay = args.task in ("relay", "relay2")
    if args.task == "relay2":
        from .relay2_env import RelayEnv2 as Env
        from .relay2_expert import RelayExpert2 as Expert
    elif args.task == "relay":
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
    experts = {"still": Expert(env, catch=False)} if relay else {}
    if relay and args.gust is not None:
        reset = env.reset
        env.reset = lambda seed: reset(seed, gust=args.gust)
    out = Path(args.out) if Path(args.out).is_absolute() else WORK_DIR / "results" / args.out
    views = cameras(args.task, args.views)
    paths = {view: out if view == "video" else out.with_name(f"{out.stem}_{view}{out.suffix}") for view in views}
    writers = {view: imageio.get_writer(path, fps=50 // args.slow, quality=8, macro_block_size=None) for view, path in paths.items()}
    try:
        for seed in args.seeds:
            clips = [(title, *film(env, experts.get(controller, expert), controller, seed, args.cycles, views)) for title, controller in controllers]
            length = max(len(next(iter(frames.values()))) for _, frames, _ in clips) + 15  # every view has the same frame count
            for view, writer in writers.items():
                for i in range(length):
                    panels = []
                    for title, frames, success in clips:
                        shots = frames[view]
                        over = i >= len(shots) - 1
                        panels.append(label(unpack(shots[min(i, len(shots) - 1)]), title, ("caught" if success else "missed") if over else ""))
                    writer.append_data(np.hstack(panels))
            print(seed, {title: success for title, _, success in clips}, flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
