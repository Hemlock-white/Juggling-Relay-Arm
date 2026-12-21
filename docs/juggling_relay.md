# Juggling Relay Arm

Advanced Level project: two robot arms that toss, catch and repeat. This guide covers **Stage 1, the catch**: the
simulator throws a ball and one arm has to catch it in a cup, seeing only camera images and its own joint angles.

## 1. The task

| | |
|---|---|
| Robot | Franka FR3 Duo in MuJoCo (model from MuJoCo Menagerie). The left arm holds a cup; the right arm is parked |
| Ball | 4 cm wide, 40 g, little bounce |
| Cup | Funnel, 12 cm wide at the rim, 10 cm deep |
| Throw | Released 40 cm above and about 37 cm to the side of the cup. Lands within ±12 cm of the waiting cup after 0.45-0.65 s |
| Success | The ball stays inside the cup for 0.5 s |
| Policy input | Front and overhead image (320 x 240) and seven joint angles, 50 times per second |
| Policy output | Seven joint targets |
| Random per episode | Landing point, flight time, release point, waiting time before the throw, light intensity and colour, small joint offsets |

**Showing motion.** ACT looks at one moment at a time, and one picture does not show how fast a ball moves. Each image
therefore combines three grey pictures (now, 40 ms ago, 80 ms ago) in its three colour channels.

All settings are in [`juggling/config.py`](../juggling/config.py).

## 2. Setup

Linux or WSL with an NVIDIA GPU (tested on an RTX 5060 laptop GPU with 8 GB, WSL Ubuntu 24.04). Isaac Sim is not needed.

```bash
mkdir -p ~/juggling && uv venv -p 3.11 ~/juggling/.venv && . ~/juggling/.venv/bin/activate
uv pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -r juggling/requirements.txt -e packages/data_verification
bash juggling/get_assets.sh        # robot models, fixed version
. juggling/env.sh                  # in every new terminal
python -m pytest tests/test_juggling_catch.py tests/test_throw_coverage.py
```

Datasets, checkpoints and results go to `~/juggling` (change it with `JUGGLING_HOME`), never into git.

## 3. Run the experiment

```bash
# Record: round 0 (narrow throws) and round 1 (the full range)
python -m juggling.record --name catch_round0 --throws narrow --episodes 150 --first-seed 0
python -m juggling.record --name catch_round1 --throws full   --episodes 150 --first-seed 1000

# Verify: do the demonstrations cover the throws the robot will face?
for r in 0 1; do
  python scripts/store.py ingest --dataset ~/juggling/datasets/catch_round$r --task juggling_catch
  python scripts/store.py verify --store stores/catch_round$r --spec my_specs/juggling_catch/throw_coverage.ttl
done

# Train one policy per dataset
python -m juggling.train --dataset catch_round0 --name act_round0
python -m juggling.train --dataset catch_round1 --name act_round1

# Evaluate on the same 100 throws, then compare with the dataset's coverage
python -m juggling.evaluate --controller still  --name still
python -m juggling.evaluate --controller expert --name expert
python -m juggling.evaluate --controller act --checkpoint <checkpoint> --name act_round1
python scripts/store.py compare --store stores/catch_round1 --spec my_specs/juggling_catch/throw_coverage.ttl \
    --rollout-log ~/juggling/results/act_round1.jsonl

# Film it
python -m juggling.video --out demo.mp4 --seeds 10000 10001 --panel "Script" expert --panel "Round 1" <checkpoint>
```

A checkpoint is `~/juggling/train/<name>/checkpoints/<step>/pretrained_model`, in LeRobot's format.

## Stage 1 results (18 December 2026)

| Condition (same 100 throws) | Caught | 95% interval |
|---|---|---|
| Cup does not move | 28 | 20–38% |
| ACT, round 0 data (narrow: 1 of 27 cells covered) | **47** | 38–57% |
| ACT, round 1 data (full: 27 of 27 cells covered) | **97** | 92–99% |
| ACT, round 1 data, single image (motion not visible) | **35** | 26–45% |
| Scripted expert | 100 | 96–100% |

All 53 misses of the round 0 policy are in cells with no demonstrations (`store.py compare`). One training run per
condition. All three policies are the 16,000-step checkpoint of a 20,000-step schedule: it was chosen for round 1 on the
selection seeds, and round 0 was stopped shortly after that step.

![Round 0](juggling_results/round0_coverage_and_catches.png)
![Round 1](juggling_results/round1_coverage_and_catches.png)

## 4. Throw Coverage, the new verification axis

The course's three axes describe the scene when an episode starts. For a thrown ball, the start says little. What the
robot has to handle is the arrival: **where** the ball comes down and **how much time** it leaves. The recorder writes
both to the column `throw.ball` = `[landing_x, landing_y, flight_time]`.

The spec splits the landing area into 3 x 3 cells and the flight time into 3 ranges, 27 cells in all, and asks for at
least 4 demonstrations in each. `verify` lists the cells with too few. `compare` reports the success rate inside and
outside the covered cells and says which throws to record next.

| File | Content |
|---|---|
| `packages/data_verification/src/data_verification/axes/throw_coverage/` | Vocabulary, SHACL rules, counting and comparison |
| `specs/juggling_catch/throw_coverage.ttl` | Empty spec, values `TODO` |
| `my_specs/juggling_catch/throw_coverage.ttl` | Our values |

## 5. Evaluation protocol

- **Seeds:** demonstrations use 0-9999, choosing a checkpoint uses 20000-20049, reported numbers use 10000-10099. Nothing
  is ever chosen on the last set.
- **Split:** 90% of the episodes train the policy, 10% (chosen with seed 1000) measure the validation loss.
- **Uncertainty:** success rates come with a 95% Wilson interval.
- **Reference points:** a cup that does not move, and the scripted catch, which knows the true flight of the ball.

## 6. Files

| File | What it does |
|---|---|
| `juggling/config.py` | Every setting |
| `juggling/scene.py`, `throws.py`, `kinematics.py` | The scene, the ball's flight, the arm's inverse kinematics |
| `juggling/env.py` | The episode: reset, step, success check, images |
| `juggling/expert.py` | The scripted catch |
| `juggling/record.py`, `train.py`, `evaluate.py`, `video.py` | The four steps above |

The bounce calibration in `throws.py` and the confidence interval in `evaluate.py` are adapted from Mini PAC-MAN, an
earlier group course project (ICT PAI, November 2026).
