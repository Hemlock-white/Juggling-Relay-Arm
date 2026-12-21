# Juggling Relay Arm

Advanced Level project: two robot arms that toss, catch and repeat. Sections 1 to 6 cover
**Stage 1, the catch**: the simulator throws a ball and one arm has to catch it in a cup, seeing only camera images and
its own joint angles. Section 7 covers **Stage 2, the toss**: the other arm picks the ball up and throws it into the cup. Section 8 covers
**Stage 3, the relay**: toss, catch, tip the ball back into the box, and again.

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

## 7. Stage 2: the toss

| | |
|---|---|
| Task | The right arm picks the ball out of a box and throws it at the cup, which the left arm holds still |
| Success | The ball passes within 6 cm of the cup's centre at the height of its rim |
| Policy input | Front and overhead image, seven joint angles and the finger opening, 50 times per second |
| Policy output | Seven joint targets and a gripper command (above 0.5 = open) |
| Random per episode | Ball place in the box (12 cm), cup position (16 x 16 cm), light, small joint offsets |

**The release.** Throwing with a gripper is hard because the fingers take time to open. Our hand moves like a falling
ball from 20 ms before to 100 ms after the release. During that time the ball floats between the opening fingers, so it
keeps the same flight even if they open one control step early or late (`tests/test_juggling_toss.py`).

**The script** plans the whole motion (pick up, wind up, swing, release, brake), tries it up to three times in a private
copy of the simulation and corrects its aim. `juggling/toss_search.py` found the release pose. It keeps the joints below
their speed limits, the hand below 2 m/s and the fingers clear of the leaving ball. The fastest joint acceleration is
about 20 rad/s^2, more than a real FR3 is normally allowed, so this exact swing is for simulation only.

```bash
python -m juggling.toss_evaluate --controller expert --name toss_expert
python -m juggling.toss_evaluate --controller blind  --name toss_blind     # always throws at the centre of the area
python -m juggling.toss_record --name toss_full --episodes 108 --workers 3
python scripts/store.py ingest --dataset ~/juggling/datasets/toss_full --task juggling_toss
python scripts/store.py verify --store stores/toss_full --spec my_specs/juggling_toss/object_pose.ttl
python -m juggling.train --dataset toss_full --name act_toss
python -m juggling.toss_evaluate --controller act --checkpoint <checkpoint> --name toss_act
```

Coverage is checked with the course's own Object Poses axis: 3 places of the ball and 3 x 3 cup cells.

### Stage 2 results (18 December 2026)

| Condition (same 100 tosses) | On target | 95% interval | Median miss |
|---|---|---|---|
| Blind throw: good pick-up, always aims at the centre of the area | 44 | 35–54% | 8.8 cm |
| ACT, 108 demonstrations | **100** | 96–100% | 1.3 cm |
| Scripted expert | 100 | 96–100% | under 0.1 cm |

Every ball on target also stayed in the cup. The policy is the 16,000-step checkpoint, chosen on the selection seeds (50
of 50; the 20,000-step checkpoint got 45 of 50).

- **The pick-up has a thin margin.** The policy places the hand up to 2 cm beside the ball, which is about all the grasp
  tolerates: the hand hides the ball from the overhead camera, and the front camera looks along that direction. The
  20,000-step checkpoint missed 5 of 50; in the three we replayed, the hand closed 11 to 20 mm beside the ball.
- **It is a short toss:** 23 cm to the side and 17 cm down in 0.37 s, and the hand moves along for the first 0.1 s. A relay
  needs a catch policy trained on such throws.
- One training run, in simulation only.

![Stage 2](juggling_results/stage2_cup_coverage_and_hits.png)

| File | What it does |
|---|---|
| `juggling/toss_env.py` | The episode, with a gripper that moves at the real hand's 5 cm/s |
| `juggling/toss_plan.py`, `toss_expert.py` | The motion plan and the script that follows it |
| `juggling/toss_search.py` | Finds the release pose (run once, stored in `config.py`) |
| `juggling/toss_record.py`, `toss_evaluate.py` | Demonstrations and evaluation |

## 8. Stage 3: the relay

| | |
|---|---|
| Cycle | The right arm picks the ball out of the box and throws it; the left arm catches it in the cup, tips it back into the box and returns; the right arm waits until the cup has left the box |
| Policy | One ACT policy for both arms: 15 actions (7 + 7 joint targets and the gripper), 15 state values |
| Push | At the release, a random push can move the landing point up to 8 cm in x and in y, as if the throw came out wrong. The ball passes through the toss arm for 0.3 s instead of bouncing off it |
| Success | At least 3 full cycles within 60 s |
| Demonstrations | 50 single cycles, the push aimed at each of 3 x 3 landing cells in turn |
| Cameras | As in Stage 2, but the second camera looks from the side (it keeps the name `overhead`), where the ball's place in the box is easy to see |

**What the data check caught.** In the first recording, the push came 0.12 s after the release, while the ball was
still between the opening fingers, which absorbed part of it. `store.py verify` showed 4 of the 9 landing cells below
the minimum of 4 demonstrations, one of them empty, and most balls bunched in the middle column. After the fix (push at
the release), all 9 cells were covered.

![First recording](juggling_results/stage3_first_recording_coverage.png)

### Stage 3 results (18 December 2026)

30 runs of 60 s each, the same seeds for every controller.

| Controller | With pushes: 3 cycles reached | Mean cycles | Calm: 3 cycles reached | Mean cycles |
|---|---|---|---|---|
| Script, cup held still | 0 / 30 (0–11%) | 0.6 | 30 / 30 | 6.0 |
| **ACT, one policy for both arms** | **5 / 30** (7–34%) | 1.1 | **16 / 30** (36–70%) | 3.6 |
| Script | 30 / 30 (89–100%) | 6.0 | 30 / 30 | 6.0 |

With pushes, by how far the push moved the ball (catches / tosses that reached the cup):

| Push | ACT | Cup held still | Script |
|---|---|---|---|
| under 4 cm | 9/10 | 7/7 | 31/31 |
| 4 to 8 cm | 21/33 | 12/29 | 110/110 |
| over 8 cm | 3/13 | 0/13 | 39/39 |
| all | **33/56** | 19/49 | 180/180 |

- **The policy does follow the ball**, catching 59% of pushed tosses against 39% for a still cup, but it is far from the
  script. Its failures: 23 missed catches and 6 failed pick-ups with pushes; 8 missed catches and 9 failed pick-ups when
  calm. When it works, it is quick: 12 calm runs reached 7 cycles in 60 s.
- **Choosing the checkpoint:** 20,000 steps, re-planning after every control step (not every 5), chosen on 10 selection
  runs where it finished 6 of 10. On the 30 evaluation runs it finished 5. The selection was too small to be reliable.
- **First attempt:** a policy trained on the first 45 cycles finished 0 of 10 selection runs. It stopped for seconds with
  the ball in the cup, because the script had held still there for 0.5 s, and in a replayed run the ball slipped out of
  the closed gripper during the swing (in Stage 2, such grips were 1 to 2 cm off). Removing the pause, a side camera and
  50 new demonstrations gave the policy above.
- One training run per dataset, in simulation only.

![Stage 3 coverage](juggling_results/stage3_coverage.png)

| File | What it does |
|---|---|
| `juggling/relay_env.py` | Both arms, the push, the cycle counter and failure checks |
| `juggling/relay_expert.py` | The scripted relay: toss, a catch that follows the ball, tip, return |
| `juggling/relay_record.py`, `relay_evaluate.py` | Demonstrations and the 60 s evaluation |
| `my_specs/juggling_relay/` | Throw Coverage (where the push sends the ball) and Object Poses (ball in the box) |

### Second try: more catch practice (19 December 2026)

The first policy's main failure was the catch: 23 of its 56 pushed tosses were missed, and only 3 of 13 pushes over
8 cm were caught. So the second dataset adds short clips that practise only the catch.

| | |
|---|---|
| Dataset `relay_catch` | 50 full cycles as before, plus 150 catch clips. A clip runs from 0.3 s before the release to 0.6 s after the cup starts back, with the push aimed at one of the 8 outer landing cells in turn (the centre cell is already the easiest). 200 episodes, 31,550 frames, recorded in 34 min (205 attempts) |
| Check | `store.py verify`: all 9 landing cells covered (the centre has 6 episodes, the outer cells 23–25), ball in the box 3 of 3 cells: coverage spec met |
| Training | Same network and settings as before, on a 32,000-step schedule (the first policy: 20,000). 31,550 frames do not fit on the GPU, so the images stay compressed in the laptop's memory (`train.py --frames-on png`) |
| Choosing | 30 pushed selection runs per checkpoint (seeds 20000–20029, `relay_evaluate --seeds selection30`), instead of 10 |

![Catch-practice coverage](juggling_results/stage3_catch_practice_coverage.png)

**The training run was cut short.** The laptop ran low on memory twice and the run was stopped, the second time at
about step 23,500. The last checkpoint is at 20,000 steps, the same number as the first policy, but with the learning
rate still at about a third of its peak. So the gain below comes from the data, not from longer training.

| Checkpoint | Pushed selection runs reaching 3 cycles | Failures |
|---|---|---|
| 8,000 | 0 / 30 | 30 failed picks |
| 12,000 | 18 / 30 | 5 missed catches, 1 failed pick |
| 16,000 | 0 / 30 | 25 failed picks, 4 missed catches |
| **20,000** | **27 / 30** | 2 failed picks, 1 missed catch |

The checkpoints are very uneven: two of them fail the first pick-up from the box almost every time. The 20,000-step
checkpoint was chosen.

The same 30 evaluation runs of 60 s as before (re-planning after every control step):

| Controller | With pushes: 3 cycles reached | Mean cycles | Calm: 3 cycles reached | Mean cycles |
|---|---|---|---|---|
| Script, cup held still | 0 / 30 (0–11%) | 0.6 | 30 / 30 | 6.0 |
| First policy (Stage 3) | 5 / 30 (7–34%) | 1.1 | 16 / 30 (36–70%) | 3.6 |
| **Policy with catch practice** | **24 / 30** (63–91%) | 5.2 | **24 / 30** (63–91%) | 5.1 |
| Script | 30 / 30 (89–100%) | 6.0 | 30 / 30 | 6.0 |

Catches with pushes, by how far the push moved the ball (`python -m juggling.relay_catches`):

| Push | First policy | Policy with catch practice | Cup held still | Script |
|---|---|---|---|---|
| under 4 cm | 9/10 | 31/31 | 7/7 | 31/31 |
| 4 to 8 cm | 21/33 | 89/90 | 12/29 | 110/110 |
| over 8 cm | 3/13 | 36/36 | 0/13 | 39/39 |
| all | 33/56 | **156/157** | 19/49 | 180/180 |

- **The catch is solved here:** 156 of 157 pushed tosses caught, including all 36 pushes over 8 cm.
- **All 12 failed runs are the very first pick-up**, by the same 6 seeds (10004, 10005, 10008, 10021, 10027, 10028)
  with and without pushes: the hand did not lift the ball within 8 s of the start. Pushes only come after the release,
  so the two conditions are identical until then. The clips do not include pick-ups, so the pick-up still has only the
  50 full cycles. In 4 of those 6 runs the ball started 2.8–4.0 cm from the box centre in −x; runs with the ball 4.3–5.7 cm
  in −x succeeded, so the start position alone does not explain it. Not looked into further.
- One training run, in simulation only; the result depends on the checkpoint (0 / 30 at 16,000 steps).

Videos: `juggling_stage3_catch_calm.mp4` and `juggling_stage3_catch_pushes.mp4` (also `_front`, `_top`) in
`final/juggling_results/`.

| File | What it does |
|---|---|
| `juggling/relay_record.py --clips 150` | Catch-practice clips added to the full cycles |
| `juggling/train.py --frames-on png` | Images kept compressed in memory, for datasets that do not fit on the GPU |
| `juggling/relay_catches.py` | Catches by push distance from the result logs |
| `juggling/video.py` | Frames now kept compressed in memory (7-15 times smaller, exact): three views of three panels took about 6 GB per seed |

A third version with a sloped trough, a high juggling toss and a new side camera was tried on branch `stage3-relay-v2`.
Its first toss could not be planned within the FR3 joint speed limits; a smaller arc (10 cm up, 30 cm sideways) works
by script, but its policy is not finished (section 9).

The bounce calibration in `throws.py` and the confidence interval in `evaluate.py` are adapted from Mini PAC-MAN, an
earlier group course project (ICT PAI, November 2026).

## 9. Relay v2: an attempt to make it look like juggling (19 December 2026, not finished)

Branch `stage3-relay-v2`. Three changes were planned; the push at the release, the 0.3 s pass-through and the
no-pause catch stay as in Stage 3.

| Change | Target | Result |
|---|---|---|
| a) Sloped trough instead of the box: the cup tips where it waits, the ball rolls down to the pick spot | the relay still works | Works in a short trial: with the Stage 3 toss, 5 of 5 pushed selection runs (seeds 20000-20004) reached 3 cycles, in 20.6-21.2 s each. A ball dropped at three points of the trough stopped at the pick spot after 1.0-1.15 s |
| b) A high juggling toss | flight 0.45-0.65 s, rise of at least 15 cm above the release, at least 35 cm sideways, hand speed reported | **Not met**: no release pose found within the FR3 joint speed limits (below) |
| c) One camera layout: front as before, `side` on the cup arm's side (+y), high | ball seen by `side` in at least 90% of flight frames, and by some camera in every frame | **Partly met** in the same 5 runs: `side` saw the ball in 100% of 270 flight frames, `front` in 99.6%. Some camera saw it in 93.3% of all 5,197 frames, not 100%: unseen while it sat in the cup (318 frames), on the pad or being picked (22) and held (9) |

The 04:00 gate (scripted relay reaching 3 cycles in at least 28 of 30 pushed selection runs, with a, b and c met)
therefore failed, and the night went to improving Stage 3 instead (branch `stage3-relay`).

**Why the toss failed.** A ball that rises 15 cm needs 1.72 m/s upwards at the release; 35 cm sideways in 0.45-0.65 s
adds 0.54-0.78 m/s, so the hand has to move at about 1.8-1.9 m/s (computed from the flight, not measured). Making the
hand fall with the ball for 20 ms before the release as well, as in Stage 2, would push that to about 2.0 m/s, so v2
plans the falling motion only after the release. The toss search (`python -m juggling.toss_search --variant relay2`)
then found no usable pose in three runs:

- First run: flight time fixed at 0.50 s. Together with the rise and a hand speed under 1.95 m/s, that leaves a band of
  release heights only about 2 cm tall, and random poses almost never fall in it.
- Second run: the flight time follows from the release height (0.47-0.62 s), for a planned rise of 16.5 cm and 36 cm
  sideways (a margin over 15 cm and 35 cm).
- Third run: the joint speed margin was relaxed from 85% to 95% of the limits.

A count over 18,827 candidate release poses that passed the cheap checks (arc, hand speed at most 2.0 m/s, finger
direction) shows why. Even the best of them needs 88% of the joint speed limits at the release, the median 211%. Only 24
needed less than 95%:

- 18 could not reach the pick spot from their release posture.
- 4 gave no plan.
- 2 needed 99% and 135% of the limits over the whole swing.

**Hand speed in the simulation.** With the Stage 3 toss, the tool point's measured peak speed was 2.20-2.21 m/s in all
5 runs, although the planned toss peaks at 1.95 m/s (from the Stage 2 search). That toss rises only 7.7 cm above the point where the ball leaves the
fingers, travels 15-32 cm sideways (with pushes) and flies 0.36 s.

**What might work next:** a toss arm mounted farther from the cup, a lower rise, or accepting the joint speed overrun.
For c), a camera position that looks into the cup.

| File | What it does |
|---|---|
| `juggling/relay2_env.py`, `relay2_expert.py` | Relay v2 environment (trough, side camera) and script (tip in place) |
| `juggling/scene.py` (`_add_trough`) | The trough: 10 degree slope, closed top end under the cup, flat pad without side walls at the pick spot |
| `juggling/relay2_check.py` | Gate check: cycles, toss arc, hand speed, segmentation visibility per camera |
| `juggling/toss_search.py --variant relay2` | Release pose search with the arc constraints |
| `my_specs/juggling_relay_v2/` | Copies of the Stage 3 specs: flight time 0.30-0.50 s (0.45-0.65 s in the first try); ball area 2 x 2 cells where the ball stops (round 2; one cell at the pick spot before) |
| `juggling/brev/` | The cloud jobs: `pipeline.sh` (setup to training, round 1), `stage2.sh` and `sel_early.sh` (round 1 selection), `pipeline2.sh` and `gate2.sh` (round 2), `gate_merge.py`, `check.sh`, `copyback.sh`, and the traces `diag_*.py`. The laptop re-run of the lost files: `laptop_rerun.sh`, `laptop_gate.sh`, and the rendering checks `render_diff.py`, `action_diff.py`, `numerics_diff.py` |
| `juggling/relay2_cameras.py` | Second try: camera candidates, how often each sees the ball, picture sheet |
| `juggling/relay2_arc_sweep.py` | Second try: which arcs (rise x sideways) the toss arm can throw |
| `juggling/relay3_measure.py` | Round 3: where rolled balls stop, when the fingers reach the ball, joint speeds of the planned pick-up over the pick area, script picks per cell |
| `juggling/relay_picks.py` | Round 3: every pick attempt of an evaluation as a rollout log, for `store.py compare` per ball cell |
| `juggling/brev/pipeline3.sh`, `hf_sync.py` | Round 3 (and 4) cloud job; uploads every file to the private Hugging Face repos as it is written |
| `tests/test_relay2_round3.py` | Round 3: the pick-up rests only while the fingers close, joint speeds within 95% over the pick area, cell starts |

Camera names now come from the environment (`RelayEnv2.CAMERAS = ("front", "side")`), the dataset (training) and the
checkpoint (evaluation), so Stage 1-3 datasets and checkpoints keep `overhead`. Results: `~/juggling/results/relay2_trial_oldtoss_5b.json`.

### Second try: a corner camera and a smaller arc (19 December 2026, afternoon)

Three changes to the first try:

- The `side` camera moves to the front, top corner on the cup arm's side (the viewer's right, facing the robots).
- The ball needs to be seen only while it is out of the cup. Once it is caught, the cup arm only has to tip it out, and
  the policy knows its own arm's position.
- The toss is a smaller arc that the arm can throw.

**Camera.** Four candidates over one pushed scripted run (seed 20000, Stage 3 toss, 3 cycles; `relay2_cameras.py`).
Each cell is the share of frames in which the camera sees the ball:

| Camera (position -> target, fovy) | Trough / pad (507 frames) | Held (315) | Flight (45) | In the cup (174) |
|---|---|---|---|---|
| A: Stage 3 side camera, left: (0.62, -1.45, 1.30) -> (0.58, 0.02, 0.32), 48 | 100% | 98% | 7% (the toss arm is in the way) | 21% |
| B: first-try `side`, right, high: (0.66, 1.00, 1.90) -> (0.62, 0.02, 0.50), 55 | 87% | 82% | 100% | 56% |
| C: A mirrored to the right: (0.62, 1.45, 1.30) -> (0.58, -0.02, 0.32), 48 | 12% (the cup arm is in the way) | 59% | 100% | 11% |
| **D: front, top, right corner: (1.55, 1.15, 1.45) -> (0.60, 0.00, 0.45), 50** | **100%** | **100%** | **100%** | 11% |

D is now `side`. Picture sheet: `final/juggling_results/relay2_camera_candidates.png` (outside the repository).

**Arc.** `relay2_arc_sweep.py` sampled release poses for 90 s per arc, with the flight time left free. Each cell gives:

- the number of poses that pass the full check (within 95% of the joint speed limits);
- in brackets, how many of those stay within 85%;
- the planned peak hand speed of the best pose.

| Rise above the release | 25 cm sideways | 30 cm | 35 cm |
|---|---|---|---|
| 8 cm | 10 (3), 1.90 m/s | 11 (2), 2.00 m/s | 20 (8), 2.11 m/s |
| 10 cm | 12 (5), 2.09 m/s | 7 (2), 1.95 m/s | 14 (3), 1.98 m/s |
| 12 cm | 6 (1), 2.25 m/s | 10 (5), 2.22 m/s | 7 (1), 2.30 m/s |
| 14 cm | 2 (1), 2.22-2.34 m/s | 2 (0) | 2 (0) |

All usable releases are 0.61-0.75 m high (the cup waits at 0.55 m) and fly 0.31-0.41 s. A longer flight needs a
higher release, and there the arm runs out of joint speed. The chosen arc is a **10 cm rise and at least 30 cm
sideways**, with flight time 0.32-0.45 s (`RISE, SIDEWAYS, FLIGHT` in `toss_search.py`).

**Toss search for a planned 10 cm rise** (240 s with 3 workers, then 6 refinements): 33 usable poses. The best one:

- release at (0.665, -0.02, 0.642), flight 0.34 s;
- planned peak hand speed 1.95 m/s;
- at most 84% of the joint speed limits.

In the check below, its ball left the fingers 2.2 cm above the planned release point, about 18 ms late: the measured
flight, 0.322 s, is 18 ms shorter than the planned 0.340 s. The ball was already slowing by then, so it rose only 7.6 cm
above the fingers, no higher than with the Stage 3 toss. The top of its arc was where planned: 0.740 m, against 0.742 m.

**Toss search for a planned 12.5 cm rise**, for about 10 cm as seen (same settings, `--out
toss_search_relay2_r125.json`): 22 usable poses. The best one is stored in `RELAY2`:

- release at (0.69, -0.017, 0.675), flight 0.39 s;
- planned peak hand speed 2.05 m/s;
- at most 95% of the joint speed limits.

The first check with it stopped at once: from the arm's resting pose after this toss, the grasp search got stuck ("The
toss arm cannot reach the ball"). The v2 script now starts the grasp search from the ready pose, which the arm passes
through anyway and from which the toss search checks the grasp (`RelayExpert2.GRASP_FROM_READY`). Stage 3 keeps the old
way, and its relay and toss tests pass (9 of 9).

**Check** (`relay2_check.py`, 5 pushed selection runs, seeds 20000-20004, pushes up to 8 cm; script, not a policy):

| | Planned rise 12.5 cm (now) | Planned rise 10 cm | Stage 3 toss (first try, same scene) |
|---|---|---|---|
| Runs reaching 3 cycles | 5/5, in 20.5-21.0 s | 5/5, in 20.4-21.3 s | 5/5 |
| Rise above where the ball leaves the fingers | 9.9-10.2 cm | 7.6 cm | 7.7 cm |
| Sideways, release to landing (with pushes) | 20-38 cm, median 30.1 | 20-38 cm, median 29.8 | 15-32 cm, median 23.1 |
| Flight time | 0.37 s | 0.32 s | 0.36 s |
| Measured peak hand speed | 1.95 m/s | 1.82 m/s | 2.20 m/s |
| `side` sees the ball in flight | 100% of 285 frames | 100% of 243 | 100% of 270 (camera B) |
| Some camera sees the ball while it is out of the cup | 100% of 4,330 frames | 100% of 4,308 | not measured |

Results in `~/juggling/results/`: `arc_sweep_relay2.json`, `toss_search_relay2.json`, `relay2b_check_5.json` (10 cm),
`toss_search_relay2_r125.json` and `relay2c_check_5.json` (12.5 cm).

### Training on Brev: rounds 1 and 2 (19 December 2026, evening)

Recording, training and evaluation ran on a Brev cloud instance (GCP g2-standard-16: one NVIDIA L4 with 24 GB, 16
vCPUs, 64 GB RAM), inside tmux. The laptop only watched the jobs and copied the results back. The job scripts are in
`juggling/brev/`; times in their logs are UTC. Before this, `stage3-relay` was merged into this branch (b63873c), so
relay v2 has the Stage 3 second-try tools: catch-practice clips, the 30 selection seeds, `relay_catches.py` and
compressed video frames.

**Gate.** 30 pushed scripted runs on the selection seeds, run as 15 processes of 2 seeds and merged by
`brev/gate_merge.py`:

- 30/30 reached 3 cycles.
- 90 throws: rise 9.9-10.2 cm (median 10.2), sideways 20-38 cm (median 30.5), flight 0.37 s.
- Measured peak hand speed: 1.95 m/s.
- `side` saw the ball in all 1,710 flight frames, and some camera saw it in all 25,889 frames while it was out of the
  cup.

#### Round 1: the Stage 3 recipe

| | |
|---|---|
| Dataset `v2_catch` | 50 full cycles and 150 catch clips: 200 episodes, 27,370 frames, recorded in 6 min. Both specs met |
| Training `act_v2` | 32,000 steps at 6.3 steps/s, 94 min (with selection runs alongside) |

Selection: 30 pushed selection runs per checkpoint, each stopped at 3 cycles.

| Checkpoint | Re-planning after every step | After every 5 steps |
|---|---|---|
| 12k | 0/30: 30 failed picks | 0/30: 15 missed catches, 7 failed picks |
| 16k | 0/30: 30 failed picks | 2/30: 16 failed picks, 5 missed catches |
| 20k | 0/30: 30 failed picks | 1/30: 11 missed catches, 1 failed pick, 17 runs still going at 60 s |
| 24k | 0/30: 30 failed picks | 0/30: 16 failed picks, 8 missed catches |

28k and 32k were not run. One run of each kind, traced with `brev/diag_*.py`, shows three causes:

1. **The policy stops where the script stops.** The script brings the hand to rest for an instant at the ready pose,
   18 cm above the ball, and the first step of any plan made there is almost no motion. Re-planning after every step,
   the policy stayed there until the 8 s pick limit. Re-planning every 5 steps, the same 16k policy went down and
   picked the ball up (at 2.8 s; the script at 2.5 s).
2. **The recordings never showed where the ball really stops.** Every recording started with the ball at the pick
   spot. After rolling back down the trough, though, the ball stops 3-19 mm short of the end wall and up to 19 mm to
   the side (16 cycle starts of the script). The policy reached for the pick spot, gripped the ball off-centre and lost
   it, so only the first cycle went well.
3. **A lost ball did not end the run.** There is no floor, so a ball pushed over the table's edge falls forever. Those
   runs went on to 60 s without a failure.

#### Round 2: four fixes

Commits 94186b0 and 5e769fd:

- **Random start.** Episodes start with the ball anywhere in the area where it really stops: x -20 to +5 mm and y 0 to
  +20 mm from the pick spot (`REST_AREA`). The Object Poses spec now has 2 x 2 cells. Picks happen only in full
  cycles, so the dataset has 100 of them instead of 50.
- **No stop above the ball.** The script passes the ready pose already moving down (`plan_toss(..., through_via=True)`).
- **Lost ball.** A ball below the table top ends the run as "ball fell off the table".
- **Picked up means lifted.** A ball touching the hand now counts as picked up only once it is 5 cm above the pad.
  Stage 3's threshold is 0.15 m, but the pad is 0.20 m high. So a ball counted as picked up at the first touch, and a
  break in the touch while the fingers closed counted as the release: the push and the see-through fingers came at the
  pad. 4 of the 250 round 2 recordings show this as a 2.5 s "flight".

The gate ran again with these fixes, before and after the last one: 30/30 both times, with the same arcs and
visibility as above.

| | |
|---|---|
| Dataset `v2b_catch` | 100 full cycles and 150 catch clips: 250 episodes, 44,781 frames, recorded in 8.5 min. Both specs met: 9/9 landing cells and 4/4 ball cells. 5 throws do not count towards coverage: 1 landed 0.4 mm outside the area and 4 are the false releases |
| Training `act_v2b` | 32,000 steps at 6.1 steps/s, 99 min |

Selection: 30 pushed selection runs per checkpoint and re-planning setting, each stopped at 3 cycles.

| Checkpoint | Re-planning after every step | After every 5 steps |
|---|---|---|
| 12k | 0/30: 16 failed picks | 0/30: 25 failed picks |
| **16k** | 2/30: 6 failed picks, 5 missed catches | **4/30**: 12 failed picks, 9 missed catches |
| 20k | 0/30: 28 failed picks | 1/30: 21 failed picks, 6 missed catches |
| 24k | 1/30: 25 failed picks | 0/30: 29 failed picks |
| 28k | 0/30: 30 failed picks | 1/30: 23 failed picks, 4 missed catches |
| 32k | 0/30: 30 failed picks | 2/30: 20 failed picks, 7 missed catches |

Chosen: 16k, re-planning every 5 steps (most runs reaching 3 cycles).

Evaluation: the same 30 evaluation runs of 60 s as Stage 3 (seeds 10000-10029).

| Controller | Pushes up to 8 cm | Calm |
|---|---|---|
| Policy `act_v2b` 16k | **5/30**, mean 1.6 cycles: 13 missed catches, 12 failed picks, 3 left the trough, 2 fell off the table | **6/30**, mean 1.7 cycles: 18 missed catches, 8 failed picks, 2 left the trough, 1 fell off the table |
| Script | 30/30, mean 8.0 cycles | 30/30, mean 8.0 cycles |
| Cup held still | 0/30, mean 0.6 cycles: 30 missed catches | 30/30, mean 8.0 cycles (without a push the ball lands in the cup where it waits) |

Catches with pushes (tosses that reached the cup):

| Push | Policy | Cup held still | Script |
|---|---|---|---|
| under 4 cm | 8/11 | 7/7 | 47/47 |
| 4 to 8 cm | 29/35 | 11/28 | 136/136 |
| over 8 cm | 10/14 | 0/13 | 57/57 |
| all | 47/60 | 18/48 | 240/240 |

So the round 2 policy does follow pushed throws: it caught 10 of 14 pushes over 8 cm, and the still cup caught none.
Its main failure is picking the ball up.

Two traced runs show how the picks go wrong:

- At 20k, the hand now goes straight down to within 5 mm of the ball. It then closes the fingers and lifts before they
  hold the ball, tries again, and finally swings without it.
- At 12k, it picked the ball up and then stopped at the top of the lift, which is the script's next stop.

The 2 cm spread of the ball across the fingers is about 3 pixels in the 320 x 240 images (computed from the front
camera's distance and field of view).

**Tried and dropped.** An end wall that takes the ball's speed without a bounce (higher contact priority, damped), so
that the ball would always stop against it. In 8 scripted runs (3 cycles each) the ball then stopped 12-14 mm short
instead, sometimes 35 mm.

**Next.**

- A pick spot that leaves the ball in the same place every time, for example a notch.
- The script also passing its other stops (the top of the lift) without stopping.
- Running the policy with ACT's temporal ensembling, which averages the overlapping plans so that the arm keeps moving
  through those stops.

**What came back.** The copy back to the laptop was still running when the instance disappeared (22:28 Taiwan
time; `brev ls` no longer listed it), so only part of the files came back:

- **Kept:** both datasets (`~/juggling/datasets/v2_catch`, `v2b_catch`), their stores (`~/juggling/stores/`), all of
  `act_v2`, and `act_v2b` up to 16k (the chosen checkpoint) with its training log (`~/juggling/train/`).
- **Lost:**
  - the result files (gate, selection, evaluation, catches, spec checks);
  - the six videos (`juggling_v2b_calm*.mp4`, `juggling_v2b_pushes*.mp4`; seeds 10000-10001, views video, front and
    top);
  - the instance's job logs;
  - `act_v2b` 20k-32k (their folders hold only `config.json`).

The numbers in this section were read from the jobs' status log while they ran. The job scripts are in
`juggling/brev/`, so every number can be produced again from the kept datasets and checkpoints.

#### The lost files, made again on the laptop (20 December 2026, night)

The evaluation, catches, spec check, gate and videos were run again on the laptop from the kept 16k checkpoint
(re-planning every 5 steps), with the commands of `brev/pipeline2.sh` and 6 processes instead of 14
(`brev/laptop_rerun.sh`, `brev/laptop_gate.sh`). The files are in `~/juggling/results/` under the old names:
`v2b_{act,expert,still}_gust{0.08,0}.json(l)`, `v2b_catches.txt`, `v2b_catch_verify.json`, `v2b2_gate.json` and
`juggling_v2b_{calm,pushes}{,_front,_top}.mp4`.

| Controller | Pushes, cloud | Pushes, laptop | Calm, cloud | Calm, laptop |
|---|---|---|---|---|
| Policy `act_v2b` 16k | 5/30, mean 1.6 cycles | **0/30** (0-11%), mean 0.7: 22 failed picks (8 first, 14 later), 6 missed catches, 1 left the trough | 6/30, mean 1.7 cycles | **4/30** (5-30%), mean 0.9: 20 failed picks (7 first, 13 later), 7 missed catches, 1 left the trough |
| Script | 30/30, mean 8.0 | 30/30, mean 8.0 | 30/30, mean 8.0 | 30/30, mean 8.0 |
| Cup held still | 0/30, mean 0.6: 30 missed catches | 0/30, mean 0.6: 30 missed catches | 30/30, mean 8.0 | 30/30, mean 8.0 |

Catches with pushes on the laptop: policy 22/28 (under 4 cm 3/3, 4 to 8 cm 15/19, over 8 cm 4/6); cup held still
18/48 and script 240/240, the same as on the cloud. The spec check gave the same result as on the cloud: 9/9 landing
cells (the centre has 12 episodes, the others 28-30), 4/4 ball cells, and the same 5 throws not counted.
The gate (`v2b2_gate.json`, 30 pushed scripted runs, current code) came out exactly as on the cloud: 30/30 reached
3 cycles; 90 throws rose 9.9-10.2 cm (median 10.2), went 20-38 cm sideways (median 30.5) and flew 0.37 s; peak hand
speed 1.95 m/s; `side` saw the ball in all 1,710 flight frames, and some camera in all 25,899 frames while it was out of
the cup. So even the segmentation counts are the same with the laptop's renderer. The gate took 40 min with 6
processes (about 6.5 min per run, mostly the segmentation rendering).

The videos show seeds 10000 and 10001, and the policy fails both, calm and with pushes. In the evaluation, those runs
ended the same way with and without pushes: on seed 10000 one cycle and then a failed second pick, on seed 10001 a
failed first pick.

**Why the policy does worse on the laptop.** Everything that does not look at the camera images came out exactly the
same: the script and the still cup in all four evaluations, and their catches. The policy still catches as well (22 of
28 tosses that reached the cup, against 47 of 60 on the cloud), but many more of its picks fail. The images are what
changed: the training images were drawn on the cloud's NVIDIA L4, while the laptop draws through WSL's d3d12 layer.

- **Same state, two pictures** (`brev/render_diff.py`, first frame of episodes 0-3): the robot state is identical, but
  3.5-5.7% of the pixels differ, 0.35-0.40% by more than 8 grey levels (at most 104 of 255). The differences sit along
  the robot's edges and in faint shading on the floor (`results/render_diff.json`, `render_diff_front.png`, `_side.png`).
- **Same moment, two plans** (`brev/action_diff.py`, episodes 0, 2, 4 and 6, every 10 frames through the pick, 64
  plans): from the laptop's picture, the toss arm's planned joint targets differ by 0.0005-0.020 rad (median 0.003),
  and the gripper command by up to 0.19 while it closes. It never crossed the open/close line in these plans
  (`results/action_diff.json`).
- **Arithmetic alone** (`brev/numerics_diff.py`: the same recorded inputs, laptop GPU against CPU): at most 0.0003 rad
  and 0.03, about ten times less (`results/numerics_cuda.npy`, `numerics_cpu.npy`).

`action_diff.py` and `numerics_diff.py` ran as scratch copies that wrote their output elsewhere; the files were then
copied into `results/`. The copies in `brev/` differ from them only in where they write.

So with the laptop's pictures every plan is slightly off, and the pick, with its few millimetres of room, is where that
shows. This is the same kind of gap as between simulation and a real camera, only much smaller: the policy has learnt
the exact look of its training images. Stages 1-3 recorded and evaluated on the laptop, so they did not meet it. The
cloud numbers above remain the result for round 2, because they are measured with the renderer the policy was trained
on; their files are lost. The laptop numbers have their files and show how fragile the pick is.

### Round 3: a pick area, pick practice, a pick-up without stops, a front-top camera (20 December 2026, night)

Rounds 1 and 2 failed at the pick-up. The reasoning for round 3 is in the report draft (section 6.8): the ball's
position barely varied (2 x 2 cm, about 3 pixels), the script's pick-up stopped where nothing the policy sees says when
to go on, and the front camera showed the pad at 1.0-1.6 pixels per cm. Round 3 changes these three. The arc (12.5 cm
plan), the push, the lost-ball rule, the 5 cm pick-up rule and the landing-cell spec stay as in round 2. Everything that
renders or simulates ran on the cloud instance; the files are in `~/juggling/results/` (and in the private Hugging Face
repo `Physical-AI-G3-2026-Fall/juggling-v2-round3-work`).

**The pick area.** The flat end of the trough is now 9 cm long (end wall at y = -0.23 m instead of -0.20 m, so the pick
spot, a ball against the end wall, is at (0.65, -0.21, 0.20)) and 14 cm wide instead of 8.2 cm. Where rolled balls stop
(`relay3_measure.py`: 30 pushed scripted runs of 60 s, seeds 30000-30029, the ball at the start of every cycle after the
first):

| Measurement | Stops | Across (x) | Along the pad, from the end wall (y) |
|---|---|---|---|
| `relay3_measure_b.json` | 239 | -3.49 to +2.46 cm | 0.16 to 2.16 cm (median 0.74) |
| `relay3_measure.json` (first run, see "Two bugs") | 199 | -3.3 to +3.4 cm | 0.15 to 2.4 cm (median 0.74) |

So the area (`relay2_env.REST_AREA`) is x -3.5 to +3.5 cm and y 0 to +5 cm from the pick spot: it contains every measured
stop, and it reaches 2.6 cm further along the pad than any, so that the ball's place varies by several centimetres both
ways. Episodes start with the ball anywhere in it. The Object Poses spec covers it with 3 x 3 cells (x 0.615-0.685,
y -0.21 to -0.16), at least 20 episodes per cell. With the ball in each cell, the script lifted it in 27 of 27 single
picks (3 per cell, `relay3_measure_b.json`).

**No stops in the pick-up.** The rule from now on: the script may pause only where whatever ends the pause is visible
to the policy. `plan_toss(..., continuous=True)` (relay v2 only):

- The arm passes the pose 8 cm above the ball already moving down, and comes to rest only at the ball while the fingers
  close. The fingers reach the ball 0.46 s after they start closing (all 269 picks of `relay3_measure_b.json`), so the
  lift now starts at 0.48 s instead of after a fixed 0.5 s.
- It lifts straight up without stopping and passes the wind-up pose moving into the swing, at 30% of the joint speeds it
  has at the release. It passes the same wind-up pose as before: a pose moved back so that the swing keeps its average
  speed hid the ball in the hand (below).
- The cup no longer holds its tipped pose for a fixed 0.4 s; it tips back as soon as the ball has dropped out (at most
  1.5 s).
- Joint speeds: the move from the resting pose to the ready pose needed 102-107% of joint 4's limit in round 2's plan
  (`relay3_measure.json`, the plan with stops). It now gets 1.0 of the 1.6 s to the ball instead of 0.8 s, and the whole
  planned motion stays within 85.2% of the limits over the area (`relay3_measure_b.json`, 5 x 5 balls, both plans).

The wind-up pass, 5 pushed scripted runs each (3 cycles, 15 throws; `relay3_check_5_pass*.json`, `_keep*.json`):

| Wind-up | Rise | Some camera sees the ball out of the cup | Joint speed share | Toss arm at rest at the wind-up |
|---|---|---|---|---|
| Stop there (round 2) | 9.9-10.2 cm | 100% | 0.85 | 15 times, up to 0.08 s |
| Pass at 30%, pose moved back | 8.9-10.2 cm | 96.7% (142 frames in the hand unseen) | 0.85 | no |
| Pass at 80% / 100%, moved back | 9.7-10.2 / 9.9 cm | 91.3% / 93.6% | 1.00 / 1.13 | no |
| **Pass at 30%, same pose** | **9.9 cm** | **100%** | **0.85** | **no** |
| Pass at 20% / 45%, same pose | 10.2 / 9.9 cm | 100% | 0.85 | no |

Where the arms still come to rest (all joints under 0.05 rad/s for at least 2 control steps), from the 5-run check
below (`relay3_check_5b.json`), and what ends each rest:

| Arm | Where | Count, longest | Ends when (visible to the policy) |
|---|---|---|---|
| Toss | at the start of an episode | 5, 0.04 s | the arm starts at once (cup at its waiting point, ball still) |
| Toss | at the ball: end of the descent, fingers closing | 15, 0.58 s | the finger joints stop on the ball |
| Toss | after the throw, waiting for the next cycle | 15, 2.18 s | the cup is back at its waiting point and the ball lies still on the pad |
| Cup | at its waiting point until the ball is thrown: at the start of a run, and after tipping back | 20, 5.2 s | the ball leaves the toss hand |
| Cup | at the catch | 15, 0.16 s | the ball is in the cup |
| Cup | back at its waiting point, about to tip | 14, 0.08 s | the cup has arrived |
| Cup | tipped, ball still in the cup | 5, 0.06 s | the ball drops out |
| Cup | tipped, about to tip back | 10, 0.18 s | the ball is out of the cup |

**The front camera.** `side` (camera D) stays. Candidates for `front`, compared with `relay2_cameras.py --set front-top`
over 5 pushed scripted runs (`relay3_cameras.json`; the ball counts as seen with at least 5 pixels at 320 x 240):

| Camera | Pick (hand within 12 cm of the ball) | Flight | Trough and pad | Pixels per cm at the pad (x, y) | Workspace spans |
|---|---|---|---|---|---|
| `front` until now: 34 degrees down, 1.8 m | 97% (the toss arm hides 41 frames) | 229/230 | 100% | 0.97, 1.64 | 37% x 41% |
| E: 50 degrees, fovy 26.5 | 100% | 100% | 100% | 2.59, 3.25 | 74% x 72% |
| **F: 58 degrees, fovy 24.5** | **100%** | **100%** | **100%** | **3.04, 3.46** | **80% x 64%** |
| G: 66 degrees, fovy 24.5 | 100% | 100% | 1686/1693 | 3.21, 3.42 | 79% x 51% |
| H: 58 degrees from the toss arm's side | 31% | 97% | 100% | 2.93, 3.37 | 74% x 82% |

F is the new `front`: position (1.45, 0.10, 1.59), looking at (0.65, 0.10, 0.44), fovy 24.5. It has about 3 times the
pixels per cm of the old front camera towards the camera (the direction Stage 2's pick-ups were off by up to 2 cm) and 2
times along the trough, it saw the ball in every pick and flight frame, and the workspace fills most of the image. E sees
less detail towards the camera, G missed the ball on the pad in 7 frames and leaves more of the image to the robots, H
looks at the pick from behind the toss arm. Seen from above, the ball in flight passes in front of the white robot links,
which is less contrast in the grey images; `side` still sees the flight against the dark backdrop. Picture sheet:
`final/juggling_results/relay3_front_candidates.png`. (With `side`, every candidate, the old `front` included, saw the ball
in the same 1,113 of 1,255 frames in the hand: those 142 frames came from the wind-up pose moved back, not from the
camera.)

**Two bugs found on the way.**

- All environments in one process share the MuJoCo model. An environment made after a run that ended while the fingers
  were see-through (right after a push) took the see-through contacts as the solid ones, so its fingers never gripped.
  Only scripts that make several environments in one process were hit (the first `relay3_measure.py` run: 5 runs failed
  their first pick, and 13 of 27 cell picks); evaluation, recording and the gate make one per process. Each model's solid
  contacts are now taken once, from the first environment that uses it.
- The camera checks compared every segmentation image with `mujoco.mjtObj.mjOBJ_GEOM`, an enum, which numpy does pixel by
  pixel in Python: about 80 ms per camera image. That is why the laptop gate took 6.5 min per run. Now an int; same
  results.

**5-run check** (`relay3_check_5b.json`; seeds 20000-20004, pushes up to 8 cm, 3 cycles, the script with all of the
above): 5/5 reached 3 cycles in 20.6-21.3 s; 15 throws rose 9.9 cm, went 20-38 cm sideways (median 29.9) and flew 0.37 s;
peak hand speed 1.91 m/s; `side` and `front` both saw the ball in all 285 flight frames, and some camera saw it in all
4,345 frames while it was out of the cup. Tests: 30 passed (`tests/test_relay2_round3.py` and the 26 before).

**The recording plan** (`v2c_catch`, `brev/pipeline3.sh`):

| Kind | Episodes | Frames each (trial) | Picks |
|---|---|---|---|
| Full cycles, ball cells in turn (8 per cell), landing cells balanced | 72 | 351-361 | 72 |
| Three full cycles, ball cells in turn, random pushes | 18 | 1026-1036 | 54, of which 36 of balls that rolled down the trough |
| Pick practice: a calm relay runs unrecorded to cycle 2 or 3 (in turn), the ball is moved to a cell (in turn, 18 per cell), only the pick-up is kept until the ball is lifted | 162 | 147 | 162 |
| Catch practice, as in round 2 | 150 | 67 | 0 |

The trial (`relay3_trial`, 12 episodes of all four kinds) gave the frame counts above, so the dataset should have about
72 x 356 + 18 x 1031 + 162 x 147 + 150 x 67 = 78,000 frames (round 2: 44,781) and 288 pick-ups (round 2: 100). That is
12 GB of images on the GPU (training keeps only the newest grey frame of each camera), so training keeps them there. Pick
clips have no throw: `throw.ball` is NaN, which the Throw Coverage check now skips (it was an error).

#### Round 3 on the cloud (20 December 2026)

Instance: GCP g2-standard-16 (one NVIDIA L4, 16 vCPUs, 64 GB RAM). The job started from commit b463075; the Throw
Coverage fix (68be746) was copied over before the second spec check (tests on that code: 30 passed). The job
is `brev/pipeline3.sh v2c 7200` in tmux; `brev/hf_sync.py` uploads every result file, log, video and checkpoint to the
private repo as it is written, and the dataset after its spec check. Times below are the instance's (UTC).

**Gate** (`v2c_gate.json`, 30 pushed selection runs, the ball anywhere in the pick area): **30/30** reached 3 cycles. 90
throws rose 9.9 cm, went 20-38 cm sideways (median 30.4) and flew 0.37 s; peak hand speed 1.91 m/s. `side` and `front`
both saw the ball in all 1,710 flight frames, and some camera saw it in all 25,884 frames while it was out of the cup. The
arms came to rest only where the table of rests above says (toss arm: at the start, at the ball for at most 0.58 s, after
the throw; cup arm: at the catch for at most 0.22 s, tipped for at most 0.18 s, at its waiting point).

**Recording** (`v2c_catch`): 402 episodes, **77,596 frames** (planned about 78,000): 72 full cycles, 18 three-cycle
episodes, 162 pick clips, 150 catch clips, from 421 attempts in 14.8 min.

**Spec check.** The first check (`v2c_catch_verify.json`) failed: 9/9 landing cells were covered, but the Throw Coverage
rule still asked every episode for a throw, and the 162 pick clips have none by design (162 violations). An episode
whose throw is NaN is now marked `cp:withoutThrow` and the rule leaves it out (commit 68be746; an episode that is simply
missing its throw still fails). Checked again from a new store (`v2c_catch_b`, `v2c_catch_verify_b.json`): **both specs
met**. Landing cells: 27-31 episodes each, the centre 10 (the catch clips aim at the outer cells). Ball cells: 39-49
episodes each (at least 20 asked). Figures: `results/v2c_landing_coverage.png`, `v2c_ball_coverage.png`.

**Training** (`act_v2c`): 32,000 steps, checkpoints every 4,000, images on the GPU (15.3 GB in use), 5.3 steps/s.
It finished at 21:44 (106 min, with selection runs alongside).

**Selection** (30 pushed selection runs per checkpoint and re-planning setting, each stopped at 3 cycles;
`sel30_v2c_*.json`):

| Checkpoint | Re-planning after every step | After every 5 steps |
|---|---|---|
| 12k | 0/30: 28 failed picks, 1 missed catch | 0/30: 30 failed picks |
| 16k | 0/30: 27 failed picks, 2 missed catches, 1 off the table | 0/30: 21 failed picks, 6 missed catches, 3 off the table |
| 20k | 0/30: 29 failed picks, 1 missed catch | 0/30: 22 failed picks, 5 missed catches, 1 off the table |
| **24k** | 0/30: 28 failed picks | **2/30**: 25 failed picks, 1 missed catch, 2 off the table |
| 28k | 0/30: 29 failed picks, 1 off the table | 0/30: 22 failed picks, 4 off the table, 3 missed catches, 1 left the trough |
| 32k | 0/30: 28 failed picks, 2 off the table | 1/30: 21 failed picks, 6 missed catches, 1 off the table |

Chosen: 24k, re-planning every 5 steps. Re-planning after every step was never better.

**Evaluation** (seeds 10000-10029, the same 30 runs of 60 s as before; `v2c_*_gust{0.08,0}.json`):

| Controller | Pushes up to 8 cm | Calm |
|---|---|---|
| Policy `act_v2c` 24k, round 3 | **1/30** (1-17%), mean 0.47 cycles: 16 failed picks, 5 missed catches, 5 off the table | **2/30** (2-21%), mean 0.53 cycles: 16 failed picks, 5 missed catches, 5 off the table |
| Policy `act_v2b` 16k, round 2 (cloud, from the status log) | 5/30, mean 1.6 cycles | 6/30, mean 1.7 cycles |
| Stage 3 with catch practice (`stage3-relay`) | 24/30 | 24/30 |
| Script | 30/30, mean 8.0 cycles | 30/30, mean 8.0 cycles |
| Cup held still | 0/30, mean 0.63 cycles: 30 missed catches | 30/30, mean 8.0 cycles |

Catches with pushes (`v2c_catches.txt`): policy 14/19 (under 4 cm 0/1, 4-8 cm 11/14, over 8 cm 3/4), cup held still
19/49, script 240/240. So the catch is as good as in round 2 (47/60); the pick-up is what fails.

**Pick attempts** (`relay_picks.py`, `v2c_act_*_picks.jsonl`): the first pick was lifted in 22 of 30 runs, pushed and
calm; the second (a ball that rolled down the trough) in 4 of 11 pushed and 6 of 10 calm. `store.py compare`
(`v2c_picks_compare.txt`): every pick started in a covered ball cell (44/44 and 46/46), so the failures are not a coverage
gap. Lifted / attempts per ball cell, pushed (rows: distance from the end wall; columns: x, towards the front):

| From the end wall | x 0.615-0.638 | 0.638-0.662 | 0.662-0.685 |
|---|---|---|---|
| 0-1.7 cm (where rolled balls stop) | 1/5 | 3/10 | 5/6 |
| 1.7-3.3 cm | 1/2 | 0/1 | 4/4 |
| 3.3-5 cm | 6/6 | 4/5 | 4/5 |

Over the 60 evaluation runs and the 30 selection runs of 24k (`brev/pick_cells.py` -> `v2c_pick_cells.txt`), the first pick was lifted more often the farther the ball
lay from the end wall (correlation 0.34) and from the robots (0.24), and not at all in relation to the light (-0.04 and
0.01). The selection seeds were harder: the first pick failed in 19 of 30 there and in 8 of 30 in the evaluation, and a
repeat of the selection run gave the same outcome on 29 of 30 seeds (`sel30_v2c_024000_r5_again.json`).

**What the traces show** (16k, re-planning every 5 steps: `brev/diag_offset.py` -> `results/relay3_trace_offset_016000.txt`,
`brev/diag_close.py` -> `relay3_trace_close_016000.txt`; and `brev/diag_run.py` on 12k):

- **No more stalls.** The policy now moves through the whole pick-up without stopping, re-planning after every step too:
  down to the ball, close, up, swing; after a miss it swings without the ball and comes back for another try.
- **It finds the ball.** When it starts closing the fingers, its hand is 0.4 cm from the ball on average in x and in y
  (at most 0.8 cm, 10 runs of 16k), for balls anywhere in the area. It starts closing at 2.04-2.16 s (the script at 2.1 s).
- **It lifts too early.** In the 3 traced failures the hand started rising while the fingers were still closing: 0.9 cm
  above the ball's centre when they were at 2.3 cm and 2.7 cm above when they were at 1.7 cm (they meet the ball at 2.0
  cm), so they closed above the ball or gripped its top and lost it. In the 2 traced successes the hand stayed within
  0.5 cm during the whole close. This is round 2's "closes and lifts too early", now without the stalls and the misplaced
  hand around it.
- Near the end wall the hand also has less room: a finger 0.5 cm off towards the wall meets the wall's top (2.2 cm above
  the pad). Not checked in a trace.

**Round 4.** The early lift is a timing error of 0.1-0.2 s that the script can be made tolerant of, without a pause and
without changing the area, the cameras or the continuous pick-up: the lift now takes 1.0 s instead of 0.5 s, so it
starts gently (commit daf5051). Scripted check (`relay3_check_5_lift10.json`): 5/5, same arc (9.9 cm), the ball seen in
every frame out of the cup, no new rests (the rest at the ball lasts up to 0.66 s). Round 4 (`v2d_*`) runs the same job
from its own checkout, from 21:44, while round 3 finished its evaluation and videos (done 22:15; videos
`juggling_v2c_{calm,pushes}{,_front,_top}.mp4`).

### Round 4: the gentler lift (20 December 2026, early morning)

Same job as round 3 (`brev/pipeline3.sh v2d 7700`, from its own checkout at commit daf5051), with one change: the lift
takes 1.0 s instead of 0.5 s. New seeds for the recording (7700 on), new names (`v2d_*`).

**Gate** (`v2d_gate.json`): 30/30 reached 3 cycles; 90 throws rose 9.9 cm, went 20-38 cm sideways (median 30.4), flew
0.37 s; peak hand speed 1.91 m/s; `side` saw the ball in all 1,710 flight frames, some camera in all 28,138 frames out of
the cup; the toss arm rested at the start (0.04 s), at the ball (at most 0.66 s) and after the throw.

**Recording** (`v2d_catch`): 402 episodes, 83,371 frames (the slower lift makes picks and cycles longer), 426 attempts,
20 min. Spec check (`v2d_catch_verify.json`): both met; landing cells 26-31 episodes, the centre 11; ball cells 38-51.

**Training** (`act_v2d`): 32,000 steps, from 22:07 to 23:55, with round 3's evaluation and the round 4 selection runs
alongside.

**Selection** (`sel30_v2d_*.json`):

| Checkpoint | Re-planning after every step | After every 5 steps |
|---|---|---|
| 12k | 0/30: 24 failed picks, 3 missed catches | 1/30: 20 failed picks, 8 missed catches |
| **16k** | 0/30: 27 failed picks, 3 missed catches | **3/30**: 17 failed picks, 6 missed catches, 1 off the table |
| 20k | 0/30: 18 failed picks, 8 missed catches, 2 off the table | 0/30: 15 failed picks, 9 missed catches, 2 off the table |
| 24k | 0/30: 25 failed picks, 3 missed catches, 1 off the table, 1 left the trough | 0/30: 17 failed picks, 11 missed catches, 1 off the table |
| 28k | 0/30: 28 failed picks, 1 missed catch | 0/30: 17 failed picks, 6 missed catches, 4 off the table |
| 32k | 0/30: 28 failed picks, 1 missed catch, 1 off the table | 1/30: 13 failed picks, 12 missed catches, 1 off the table |

Chosen: 16k, re-planning every 5 steps. First picks failed on the selection seeds, round 3 against round 4 (re-planning
every 5 steps): 12k 30 against 15, 16k 17 against 15.

**Evaluation** (seeds 10000-10029; `v2d_*_gust{0.08,0}.json`):

| Controller | Pushes up to 8 cm | Calm |
|---|---|---|
| Policy `act_v2d` 16k, round 4 | **5/30** (7-34%), mean 0.97 cycles: 19 failed picks, 5 missed catches, 3 off the table | **2/30** (2-21%), mean 0.47 cycles: 17 failed picks, 9 missed catches, 2 off the table |
| Script | 30/30, mean 7.97 cycles | 30/30, mean 8.0 cycles |
| Cup held still | 0/30, mean 0.63 cycles: 30 missed catches | 30/30, mean 7.77 cycles |

Catches with pushes (`v2d_catches.txt`): policy **29/34** (under 4 cm 4/6, 4-8 cm 16/18, over 8 cm 9/10), cup held still
19/49, script 239/239.

Pick attempts (`v2d_act_*_picks.jsonl`, `v2d_pick_cells.txt`): the first pick was lifted in 16 of 30 runs, pushed and
calm (round 3: 22); every later pick, of a ball that rolled down the trough, in 24 of 29 pushed and 11 of 14 calm (round
3: 6 of 14 and 8 of 16). All picks started in covered cells (`v2d_picks_compare.txt`: 59/59 and 44/44). Every pick,
pushed, lifted / attempts per cell:

| From the end wall | x 0.615-0.638 | 0.638-0.662 | 0.662-0.685 |
|---|---|---|---|
| 0-1.7 cm (where rolled balls stop) | 4/8 | 18/18 | 5/7 |
| 1.7-3.3 cm | 1/2 | 4/4 | 1/4 |
| 3.3-5 cm | 4/6 | 2/5 | 1/5 |

Over the 60 evaluation runs and the 30 selection runs of 16k, first-pick success now went with the ball's x (towards the
front: correlation -0.37) more than with its distance from the end wall (-0.13); the light again made no difference
(-0.08, +0.05).

### Rounds 2-4 side by side

| | Round 2 (cloud) | Round 3 | Round 4 | Stage 3 with catch practice |
|---|---|---|---|---|
| Change | random start in 2 x 2 cm, no stop above the ball | pick area 7 x 5 cm, pick practice, continuous pick-up, front-top camera | + gentler lift | (no trough, short toss) |
| Chosen | 16k, every 5 steps | 24k, every 5 steps | 16k, every 5 steps | 20k, every step |
| Relays with pushes | 5/30 | 1/30 | **5/30** | 24/30 |
| Calm | 6/30 | 2/30 | 2/30 | 24/30 |
| Catches with pushes | 47/60 | 14/19 | 29/34 | 156/157 |
| First pick lifted (evaluation, pushed) | not logged (12 failed picks in all) | 22/30 | 16/30 | 24/30 |
| Later picks lifted (pushed) | not logged | 6/14 | 24/29 | none failed |

Re-planning after every step: 0/30 at every checkpoint of rounds 3 and 4 (24 selection runs). The policy no longer
stalls (it moves through the whole pick-up, traced at round 3's 12k), but it fails more picks than with re-planning every
5 steps.

**What still fails.** The first pick: 14 of 30 in round 4. The policy finds the ball (round 3: 0.4 cm off on average when it
closes) but does not yet grip it reliably; in round 3 it lifted before the fingers held the ball, and round 4's gentler
lift made the later picks more reliable (24 of 29) but not the first. Not traced for round 4. The catch is no longer the
problem (29/34 with pushes, 9 of 10 over 8 cm). 3 to 5 runs per evaluation lose the ball off the table.

**Possible next steps** (each would need a decision): a lower end wall (now 2.2 cm, above the ball's centre), so that a
finger slightly off towards it does not land on it; tracing round 4's first picks, which start from the episode's start
pose rather than after a throw; more pick practice from the start pose.

**Videos** (`juggling_v2c_*`, `juggling_v2d_*`, three angles each; seeds 10000 and 10001, as before). The policy's runs
in a video do not always end as in the evaluation of the same seed: round 4's policy completes 3 cycles of seed 10000 in
the calm video but 1 in the calm evaluation, and 4 cycles with pushes in the evaluation but fewer than 3 in the pushed
video. The script and the still cup end the same way in both. Not looked into.

### End of the cloud run (20 December 2026, morning)

Every file went to the private Hugging Face repo `Physical-AI-G3-2026-Fall/juggling-v2-round3-work` (model repo:
checkpoints, results, videos, job logs; dataset repo: `v2c_catch`, `v2d_catch` and their stores) while it was written:
483 files, 10.6 GB. Both repos were then downloaded to the laptop's `~/juggling` (same layout: `train/`, `results/`,
`datasets/`, `stores/`, `jobs/`) and every file's sha256 was compared with the instance: 482 of 483 the same; the
uploader's own log had gained lines after its last upload (`jobs/hf_sync_final.log` is the instance's last version).
Ledger and manifest: `~/juggling/jobs/hf_uploaded.json`, `final_manifest.json`. Then `hf auth logout` on the instance
(token file gone, "Not logged in") and the instance was deleted. The repos stay private.
