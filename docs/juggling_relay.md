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

A third version with a sloped trough, a bigger toss and a corner camera was tried on branch `stage3-relay-v2` (that
branch's guide, section 9). In four training rounds its policy finished at most 5 of 30 pushed relays; the pick-up from
the trough's pad kept failing. Relay v3 (section 9 below) goes back to this second try instead.

## 9. Relay v3: the bigger throw and a longer box, on top of catch practice (20 December 2026)

Branch `stage3-relay-v3`, made from `stage3-relay` (the catch-practice policy above, 24 of 30 pushed relays). Catch
practice changed only the skill that had been measured failing, on top of a pick-up that already worked; relay v2 changed
the pick-up and lost its rounds to it. So v3 keeps everything of catch practice and changes two things:

| | Stage 3, catch practice | Relay v3 |
|---|---|---|
| Throw | Rises 7.7 cm above where the ball leaves the fingers, 22 cm sideways to the cup (calm), 0.36 s | Relay v2's arc: rises 9.9 cm, 29 cm sideways (calm), 0.36 s. A new release pose, planned from the box |
| Box | 26 x 16 cm inside, floor sloping 0.10 rad towards the low wall, four walls 5.4 cm high | 26 x 30 cm: the high end moves from y = -0.14 to 0.00 m. Same low wall, slope and width; the walls' tops follow the floor 4.6 cm above it (Stage 3's height at the low end), so the high wall is 8.4 cm high. Four walls |
| Where the cup tips | 3 cm inside the high wall (y = -0.17 m) | 5 cm inside the new high wall (y = -0.05 m), 12 cm closer to where it catches; the ball rolls down to the low wall |
| Kept | | The ball's place against the low wall (x within ±6 cm at the start), the pick-up and its stops (ready pose to the ball 0.8 s, lowering, closing, lifting), both cameras, the push at the release, the 0.3 s pass-through, no pause after the catch, the data recipe and the specs (`my_specs/juggling_relay/`) |

![Stage 3 and relay v3 at the top of the first throw](juggling_results/relay3_scene_vs_stage3.png)

**Why a new release pose.** Relay v2's pose cannot be thrown from the box: picking the ball at the low wall and swinging
to that release needs 95–116% of the FR3 joint speed limits, depending on where the ball lies; leaving the arm's resting
pose after the throw needs 181% in 0.8 s, and on the way the fingers touch the waiting cup. The release search
(`toss_search.py --variant relay3`) uses v2's arc targets (planned rise 12.5 cm, at least 30 cm sideways, flight
0.32–0.45 s) and checks the whole cycle the script runs: from the resting pose through the ready pose to the ball at
−6, 0 and +6 cm along the low wall, then the throw, within 95% of the joint speed limits and without touching the cup.
Two non-pick-up moves get more time: resting pose to ready pose 1.2 s (was 0.8 s) and the wind-up after the lift 1.2 s
(was 1.0 s). With 2 workers on the laptop for 6 min plus refining: 10 usable poses. The best (stored in `RELAY3`):
release at (0.609, −0.018, 0.656), flight 0.377 s, at most 94% of the joint speed limits, planned peak hand speed
2.02 m/s (relay v2's pose: 2.05 m/s planned).

**Where the check runs.** The script steers from the simulator's state, not from the camera images, so its check does
not depend on the machine: the laptop re-run of relay v2's gate came out exactly as on the cloud, camera counts included
(that branch's guide, section 9). The release search and the check therefore ran on the laptop. Everything the policy
sees or is judged on (recording, training, selection, evaluation) runs on one cloud instance, because the two renderers
differ in 3.5–5.7% of the pixels and that changed relay v2's policy (5 of 30 on the cloud, 0 of 30 on the laptop). The
cloud job runs the check again first and stops if any run differs from the laptop's (`brev/check_compare.py`).

**Script check** (`python -m juggling.relay3_check --seeds 20000-20029 --gust 0.08 --workers 2 --out relay3_check_30.json`,
laptop, 4.5 min; 30 pushed selection runs with pushes up to 8 cm):

| | Relay v3 | Target |
|---|---|---|
| Runs reaching 3 cycles | **30 / 30**, in 26.4–26.5 s each | at least 28 |
| Rise above where the ball leaves the fingers | 9.9 cm in all 90 throws | at least 9 cm |
| Sideways, release to the cup's height (with pushes) | 21–39 cm, median 30.1 cm | median at least 28 cm |
| Flight time | 0.36 s | |
| Measured peak hand speed | 1.92 m/s | |
| Toss arm joint speeds | at most 94.5% of the limits | within 95% |
| Where the 90 tipped balls stopped | against the low wall, within 0.23 cm of the box's middle, at most 0.72 s after leaving the cup | inside the ±6 cm where episodes start |
| Arms touching each other or the box | never | never |
| Cameras (seeds 20000–20004) | `front` saw the ball in all 270 flight frames, the side camera in 17%; some camera saw it in all 5,287 frames while it was out of the cup | `front` sees the flight |

The cup tips at the box's middle in x, as in Stage 3, so every ball after the first is picked within a few millimetres of
the middle; only the first ball starts anywhere within ±6 cm.

Calm throws (seeds 20000–20001, 6 throws each, `--gust 0`):

| | Rise above where the ball leaves the fingers | Sideways | Flight | Top of the arc |
|---|---|---|---|---|
| Stage 3 (catch practice) | 7.7 cm | 21.7–22.5 cm | 0.36 s | 0.81 m |
| **Relay v3** | **9.9 cm** | **28.5–29.2 cm** | 0.36 s | 0.78 m |
| Relay v2 (its gate, with pushes) | 9.9–10.2 cm | median 30.5 cm | 0.37 s | |

The v3 throw rises about 30% more above the hand and goes about 30% farther sideways, like relay v2's. Its top is 3 cm
lower than Stage 3's because it is released 6 cm lower (0.656 m against 0.719 m).

**Joint speeds.** The check also measures how fast the joints really turn in the simulation; the simulator does not
enforce the limits by itself. A real FR3 does: going over a joint's velocity, acceleration or jerk limit aborts the motion
at once ([Franka: robot limits](https://frankarobotics.github.io/docs/robot_specifications.html); FR3: 2.62 rad/s for
joints 1–4, 5.26, 4.18 and 5.26 rad/s for joints 5–7, 10 rad/s² and 5000 rad/s³ for every joint). On the same two pushed
runs (seeds 20000–20001), Stage 3's script went over the speed limits: its toss arm reached 163% (joint 4, leaving the
resting pose in 0.8 s) and its cup arm 157–210%. In v3 as above, the toss arm stays at 94%, but the cup arm still goes
over (10 pushed runs, by phase):

| Cup arm | Share of the speed limit | Joint |
|---|---|---|
| Catch | 23–79% for most pushes; 108–121% for the two largest (9.8 cm and more) | 2 |
| Move to the tip point (1.0 s) | 179% | 2 |
| Tip and tip back (0.5 s each) | 157% | 7 |
| Move back (1.0 s) | 129% | 2 |

Accelerations, estimated from the measured speeds at 50 Hz, are over the 10 rad/s² limit as well: about 12–13 rad/s² in
the throw's swing and brake (the planned throw peaks at 17), up to about 53 rad/s² while tipping and 46 in hard catches.
Rounds 1–3 below enforce the speed limits; the acceleration limits are not enforced yet.

### Rounds: one change at a time

Each round differs from the one before in one thing, and all rounds are recorded, trained and evaluated on the same
cloud instance (the laptop's renderer differs). Round 0 is catch practice exactly as it was (the same 200 episode seeds
from 6400, the same training settings), so every later round has a reference on the same machine. Each round trains on
the 32,000-step schedule and stops at 24,000 steps, as the catch-practice run did (it ended at about 23,500).

| Round | Variant | Change from the round before |
|---|---|---|
| 0 | `relay` | none: catch practice on the cloud |
| 1 | `v3r1` | the speed limits: the environment holds back any joint target that would move faster than the FR3 allows (`relay.speed_limit`, for the script and the policy alike); the script plans within 95% (the cup's moves to and from the tip point are stretched as needed, `relay.plan_speed`; tipping 0.85 s; resting pose to ready pose 1.4 s) |
| 2 | `v3r2` | the bigger throw (relay v3's release pose and timings) |
| 3 | `v3r3` or `v3r3b` | the longer box and the tip point in it; with the bigger throw if round 2's policy finishes at least 20 of 30 pushed runs, otherwise without (`brev/rounds_v3.sh`) |

**Script check of every round** (laptop, `relay3_check.py --variant <round> --seeds 20000-20029 --gust 0.08 --workers 3`,
results `check30_<variant>.json`; the cloud job runs it again and compares run by run):

| Round | Runs reaching 3 cycles | Time for 3 cycles | Highest joint speed, cup arm / toss arm | Rise, sideways (median) |
|---|---|---|---|---|
| 0 (`relay`) | 29 / 30 | 24.3–24.6 s | 213% / 164% | 7.7 cm, 23.3 cm |
| 1 (`v3r1`) | 29 / 30 | 30.4–32.3 s | 93% / 94% | 7.7 cm, 23.3 cm |
| 2 (`v3r2`) | **30 / 30** | 30.4–32.3 s | 93% / 95% | 9.9 cm, 30.1 cm |
| 3 (`v3r3`) | **30 / 30** | 29.4–31.1 s | 93% / 95% | 9.9 cm, 30.1 cm |
| 3b (`v3r3b`) | 29 / 30 | 29.5–31.1 s | 93% / 94% | 7.7 cm, 23.3 cm |

In every round the tipped balls stopped against the low wall within 0.3 cm of the box's middle, the arms never touched
each other or the box, and the `front` camera saw the ball in 99.6–100% of the flight frames.

- **The miss with Stage 3's throw is one seed, 20006, in rounds 0, 1 and 3b:** the ball, gripped about 2 cm off its
  centre, slips out of the hand during the swing (as in Stage 3's first try), leaves below the cup's height and falls off
  the table. The environment has no failure for that, so the run ends at the 60 s limit; `relay_evaluate.py` now counts
  such runs as "time limit". Failed demonstrations are recorded again with new seeds, so the datasets are not affected.
  With the bigger throw the grasp is found from the ready pose and the ball does not slip on that seed.
- **The speed limiter** held back the cup arm in about 2.5% of the control steps (rounds 1 and 2, seeds 20000–20004:
  202 and 196 of about 7,800): mostly while tipping and tipping back, where the script's targets lead the planned motion
  by 0.1 s of speed, plus hard catches and the start of the move to the tip point. The toss arm was never held back.

### The cloud run (20–21 December 2026)

Brev instance (GCP g2-standard-32: one NVIDIA L4 with 22 GB usable, 32 vCPUs, 128 GB RAM), two rounds at a time, 15
processes each. Every file is uploaded to the private Hugging Face repo `Physical-AI-G3-2026-Fall/juggling-v3-work` as it
is written (`brev/hf_sync.py`). Times below are local (UTC+8).

- **Script check on the instance:** in every round the same as the laptop's, run by run (cycles, failures, times, joint
  speeds, contacts). The arc and stop numbers differed only in the last digits (at most 3e-10 m), which the first,
  exact comparison counted as a difference and stopped both rounds at 20:13; the comparison now allows 1e-6
  (`brev/check_compare.py`). The camera counts differ, as expected from the renderer: the side camera saw the ball in
  21% of the flight frames on the instance against 11% on the laptop (round 0).
- **Out of GPU memory once:** the two trainings hold 9.0 and 9.9 GB; both rounds started their 8,000-step selection at the
  same moment and the second one did not fit. Only the selections crashed; they ran again after training. Since then
  policy evaluations take turns on the GPU (`flock` in `pipeline_v3.sh`).
- **Training:** about 2.8 steps/s per round with two at a time, 2 h 20 min to 24,000 steps.
- **Files:** 518 files (10.66 GB: datasets, checkpoints, results, videos, job logs) are in the Hugging Face repo and on
  the laptop in `~/juggling/`, checked by sha256 against the instance (job logs in `~/juggling/v3_jobs/jobs/`). The spec
  check stores (`stores/v3r*_catch`) were not uploaded, because `hf_sync.py` looked for the stores folder only when it
  started, before the first check made it; they were copied to the laptop over ssh (35 files, sha256 checked), and
  `hf_sync.py` now looks on every pass. Videos: `juggling_v3r{0,1,2,3}_{calm,pushes}{,_front,_top}.mp4` (seeds 10000 and
  10001) in `final/juggling_results/`. The instance was gone a few minutes after the download was checked (not deleted
  from the laptop), before `hf auth logout` could run there.

| Round | Episodes (full + catch clips) | Frames | Attempts | Specs (landing 3 x 3, ball 3 cells) |
|---|---|---|---|---|
| 0 | 50 + 150 | 31,550 | 205 | met |
| 1 | 50 + 150 | 38,041 | 205 | met |
| 2 | 50 + 150 | 37,997 | 200 | met |
| 3 | 50 + 150 | 36,822 | 200 | met |

Round 0's dataset has the same counts as `relay_catch` on the laptop (200 episodes, 31,550 frames, 205 attempts): the
same episodes, drawn by the instance's renderer. Its training is the same as well: the validation error was 0.0452,
0.0411, 0.0303, 0.0289 and 0.0283 at 4,000 to 20,000 steps, against 0.0458, 0.0405, 0.0320, 0.0289 and 0.0283 on the
laptop.

**Choosing the checkpoint** (30 pushed selection runs reaching 3 cycles, seeds 20000–20029):

| Checkpoint | Round 0, replan 1 | Round 0, replan 5 | Round 2, replan 1 | Round 2, replan 5 |
|---|---|---|---|---|
| 8,000 | 0 | 0 | 0 | 2 |
| 12,000 | 1 | 5 | 3 | 2 |
| 16,000 | 0 | 16 | 0 | 6 |
| 20,000 | 8 | 3 | 0 | **15** |
| 24,000 | 16 | **21** | 2 | 8 |

On the laptop, catch practice's checkpoints at replan 1 gave 0, 18, 0 and 27 of 30 at 8,000–20,000 steps. With the same
data and the same validation error, the instance's 20,000-step checkpoint finishes 8.

**Evaluation** (30 runs of 60 s, seeds 10000–10029, the same as every earlier round):

| Controller | With pushes: 3 cycles reached | Mean cycles | Calm: 3 cycles reached | Mean cycles | Pushed catches |
|---|---|---|---|---|---|
| Catch practice on the laptop (19 December, for reference) | 24 / 30 (63–91%) | 5.2 | 24 / 30 (63–91%) | 5.1 | 156/157 |
| **Round 0**: catch practice on the instance (24,000 steps, replan 5) | **12 / 30** (25–58%) | 2.3 | **17 / 30** (39–73%) | 4.2 | 68/87 |
| **Round 2**: + speed limits + bigger throw (20,000 steps, replan 5) | **14 / 30** (30–64%) | 2.5 | **11 / 30** (22–54%) | 2.1 | 74/96 |
| Script, rounds 0 / 2 | 30 / 30 | 7.0 / 5.0 | 30 / 30 | 7.0 / 5.0 | 210/210, 150/150 |
| Cup held still, rounds 0 / 2 | 0 / 30 | 0.6 | 30 / 30 | 7.0 / 5.0 | 19/49, 18/48 |

The failures that ended the runs (a run that has reached 3 cycles goes on until a failure or 60 s): round 0 with pushes
19 missed catches and 7 failed pick-ups, calm 2 and 12; round 2 with pushes 22 missed catches, calm 25, and no failed
pick-up in either.

| Push | Round 0 | Round 2 | Cup held still (round 0) |
|---|---|---|---|
| under 4 cm | 16/17 | 14/18 | 7/7 |
| 4 to 8 cm | 41/51 | 44/54 | 12/29 |
| over 8 cm | 11/19 | 16/24 | 0/13 |

- **The same recipe catches worse on the instance.** The script and the still cup came out the same on both machines (the
  still cup caught 19 of 49 pushed tosses on both); the policy did not: 68 of 87 pushed catches against 156 of 157. The
  difference is in the images (another renderer) and the training run, not in the data or the validation error. So
  catch practice's 24 of 30 depended on the machine and the run, and round 0 is the reference for rounds 1–3.
- **Round 2 is level with round 0 with pushes and lower calm**, within each other's intervals. Its policy never failed a
  pick-up; every failure is a missed catch. Round 1 (speed limits without the bigger throw) separates the two changes.
- **Round 3 keeps the bigger throw.** The rule was that round 3 keeps it if round 2 finishes at least 20 of 30 pushed runs,
  a bar set against the laptop's 24 of 30 before round 0 was known. Round 2 finished 14, so the job started round 3
  without it (`v3r3b`; it recorded 200 episodes and trained for 2 minutes). Against round 0 on the same machine (12 of 30)
  the bigger throw did not make the pushed relay worse, so round 3 was restarted with the throw and the box (`v3r3`), at
  23:42 on 20 December, by the user's decision.

**Rounds 1 and 3.** Their 8,000-step selections hung: with the two trainings holding 20.2 of the 22 GB, one rendering
process of the selection could not be created (`Offscreen framebuffer is not complete`), and `evaluate.run` waits for
answers from every process, so it waited for the dead one. Both selections were stopped at 01:04 on 21 December; the
trainings went on, and the full selection ran after training. `evaluate.run` should stop when a process dies; not
changed during the run.

| Checkpoint | Round 1, replan 1 | Round 1, replan 5 | Round 3, replan 1 | Round 3, replan 5 |
|---|---|---|---|---|
| 8,000 | 0 | 0 | 0 | 0 |
| 12,000 | 2 | 0 | 0 | 7 |
| 16,000 | 0 | 0 | 2 | 13 |
| 20,000 | 1 | 14 | 0 | **23** |
| 24,000 | 10 | **23** | 0 | 17 |

In all four cloud rounds re-planning every 5 steps chose better than every step (catch practice on the laptop: every
step, 27 of 30).

**All rounds** (evaluation seeds 10000–10029; the script finished 30 of 30 and the still cup 0 of 30 with pushes in every
round):

| Round | Change | Checkpoint | With pushes: 3 cycles reached | Calm | Pushed catches | Failures with pushes |
|---|---|---|---|---|---|---|
| 0 | none (catch practice on the instance) | 24,000, replan 5 | 12 / 30 (25–58%) | 17 / 30 (39–73%) | 68/87 | 19 missed catches, 7 failed picks |
| 1 | + FR3 speed limits | 24,000, replan 5 | **25 / 30** (66–93%) | **29 / 30** (83–99%) | 127/132 | 5 missed catches, 3 failed picks |
| 2 | + bigger throw | 20,000, replan 5 | 14 / 30 (30–64%) | 11 / 30 (22–54%) | 74/96 | 22 missed catches |
| 3 | + longer box | 20,000, replan 5 | **22 / 30** (56–86%) | **29 / 30** (83–99%) | 109/124 | 15 missed catches |

| Push | Round 0 | Round 1 | Round 2 | Round 3 |
|---|---|---|---|---|
| under 4 cm | 16/17 | 23/23 | 14/18 | 19/22 |
| 4 to 8 cm | 41/51 | 78/80 | 44/54 | 66/73 |
| over 8 cm | 11/19 | 26/29 | 16/24 | 24/29 |

- **Goals 1 and 2 are met with the speed limits on.** Round 3 has the bigger throw (9.9 cm rise, 30 cm sideways) and the
  30 cm box with four walls, keeps every joint within the FR3 speed limits, and its policy finished 22 of 30 pushed
  relays (the agreed bar: 20) and 29 of 30 calm ones; the script finished 30 of 30.
- **The speed limits did not make it harder.** Round 1 finished 25 of 30 against round 0's 12; the intervals do not
  overlap. Why it is better is not known. Its cycles are slower (30–32 s for 3 cycles against 24 s), so its datasets have
  20% more frames, and the cup's moves after the catch, which the policy has to copy, are slower.
- **Differences between rounds are not reliable below about 12 of 30.** Round 0 and catch practice on the laptop had the
  same episodes and the same validation error and finished 12 and 24. Round 3 (round 2 plus the box) finished 22 against
  round 2's 14. So the throw and the box cost at most a few runs (round 3 against round 1: 22 against 25), but one
  training run per round cannot say more. Rounds 0 and 2 were trained at the same time, and so were rounds 1 and 3; no
  reason is known why that would matter.
- **What fails.** In the speed-limited rounds the policy hardly fails a pick-up (3, 0 and 0 with pushes; round 0: 7);
  almost every failure is a missed catch, most with pushes over 4 cm.
- **Not done:** the acceleration limits (10 rad/s²) are not enforced: the throw reaches about 12–13 rad/s² and the tip
  more. Goal 3 (two balls) was to start only if goals 1 and 2 were met before 20:00 on 20 December; it was not started.

| File | What it does |
|---|---|
| `juggling/relay3_env.py` | `RELAY3` (the throw, the box, the tip point, the timings), the round configs `ROUND1`–`ROUND3B`, and `classes(variant)` |
| `juggling/relay_env.py` (`relay.speed_limit`), `relay_expert.py` (`relay.plan_speed`) | The speed limiter in the environment; the cup's moves stretched to stay within the limits |
| `juggling/train.py --stop-at` | Stop early but keep the learning-rate schedule of `--steps` |
| `juggling/scene.py` (`box_wall_above_floor`) | Box walls whose tops follow the sloped floor |
| `juggling/toss_search.py --variant relay3` | Release search from the box, checking the whole cycle |
| `juggling/relay3_check.py --variant` | Script check: cycles, arc, joint and hand speeds, how often the speed limiter acted, where tipped balls stop, contacts, cameras |
| `juggling/relay_record.py`, `relay_evaluate.py`, `video.py` `--variant relay3` | Recording, evaluation and films of v3 |
| `juggling/brev/` | `setup_v3.sh`, `rounds_v3.sh` (the rounds in order), `pipeline_v3.sh` (one round), `check_compare.py`, `hf_sync.py` (uploads to a private Hugging Face repo) |
| `tests/test_relay3.py` | The low wall is Stage 3's; each round changes only its own settings |

From `stage3-relay-v2`, unchanged: `toss_plan.py` (options for a pose to pass through and where the grasp search
starts; Stage 3 does not use them), `relay_expert.py` (`GRASP_FROM_READY`) and `relay_env.py` (fingers made solid again
in every new environment after a run that ended while they were see-through). Stage 3's relay and toss tests pass with
them (9 of 9).

The bounce calibration in `throws.py` and the confidence interval in `evaluate.py` are adapted from Mini PAC-MAN, an
earlier group course project (ICT PAI, November 2026).

## 10. Two balls on the round 3 tray

`v3twoball` is a state-based script. It reuses the v3 release pose, grasp from ready, round 3 box, ball material,
cup, joint target limiter and delayed catch feedback. There is no policy, dataset or rehearsal. The new task has a
separate MuJoCo model. Use `relay3_env.classes("v3twoball")`, `twoball_check.py` and `video.py`. The single-ball
recording and policy tools keep their original list of variants.

### Picking and returning

Amber A starts on the lower-x side of the low wall and green B on the higher-x side. Each seed draws a common
distance from the middle, uniform from 4.9 to 5.9 cm, and mirrors it. The two centres are thus at least 9.8 cm apart
while both are in the ±6 cm band. The open gripper approaches from above and closes along x. After the first pick
the arm has the whole low wall to itself each time it closes. It aims at the measured resting centre and lifts the ball
before its partner rolls through. The cup tips over the same side each time for each colour, at x = 0.45 or 0.55 m,
y = −0.005 m, z = 0.37 m. There is no divider, ball reset between cycles, or change to the slope.

Round 3's sequential untip and trip home would leave the next release too late. The tip probes
(`twoball_tip.log`, `twoball_pour.log`) showed that a shallower pour leaves the ball more time to roll. The new
script tips through 1.45 rad, holds for 0.42 s, then turns upright **during** the trip home. That last segment uses
a trapezoidal joint velocity profile with 0.14 s ramps. The outward trip gives the other arm time to pick and lift.
The script computes the cup's due time from the planned segments, subtracts 0.08 s and the toss motion's time to
opening, and starts the toss then. A small extension of the move to ready (1.22 s) gives the toss arm speed margin.
The measured release follows the opening command. The cup can use the remainder of the flight to follow a push.
As in round 3, gust 0.08 means independent uniform shifts of up to 8 cm **per axis**. During the 0.3 s pass-through,
only the released ball can pass through the gripper. The other ball and arm contacts stay enabled.

### Timing

Example from `twoball_0.json`, seed 20000. Times are simulation seconds from reset. The first column after the time
follows A, the second B. The cup reaches the waiting point when its rim first comes within 5 mm of the target.

```text
 time     A (amber)                           B (green)
 0.000    start pickup                        resting against low wall
 5.238    release
 5.600    inside cup
 5.640    start travelling to tip
 6.080    catch confirmed
 6.140                                        start pickup
 9.060    start tipping
10.880    cup starts home while untipping
10.940    clear of cup
11.378    rolling downhill                    release
11.396                                        cup within 5 mm of waiting point
11.516    first contact with low wall
11.738                                        crosses catch height
11.880    rest confirmed                      in cup
17.518    next release                        rolling downhill
```

### What counts

Each ball gets a cycle only after the catch hold, exit, low-wall contact and 0.2 s below 0.02 m/s in the box and
inside the pick band. `env.cycles` is the smaller count for stopping the film. Throughput sums both counts per
scheduled minute, including failed runs. The check continues past the goal to the first failure or the minute limit.
A pass requires both balls to complete at least three cycles, no failure, overlap on every release after the first,
and measured joint speed shares at most 100% for the cup and 95% for the toss. Accelerations remain unconstrained.

`other_in_play_s` measures time since the other ball first entered the cup. `overlap_s` measures the time **left**
from this release until the other ball first hits the low wall. A ball already at the wall cannot earn overlap during
settling. For a rolling return the check requires downhill speed over 0.02 m/s, height below 0.06 m and no prior
wall hit. Each throw also logs the other ball's position, phase and speed, the release position, rise, distance to
the descending catch-plane crossing and flight time. Speeds and contacts are sampled at every physics step.
Unexpected ball-arm and ball-ball contacts are treated conservatively as failures even for glancing touches.
The check also counts arm-arm and arm-box contacts. It tracks failed picks, missed catches, leaving the tray,
leaving the table, a late return, leaving the band and timeouts by ball.

### Script results

WSL, seeds 20000–20029, 60 s budget per run. Each column below comes from the JSON named at its head.
The single-ball comparison uses the same seeds, pushes and time budget with the unmodified round 3 expert
(`twoball_reference_0.json` and `twoball_reference_0.08.json`). Its mean was 5.00 cycles per minute in both.

| Measurement | Calm, `twoball_0.json` | Pushed, `twoball_0.08.json` |
|---|---:|---:|
| Runs passing the full check | **29/30** | **29/30** |
| Completed cycles per passing run, A + B | 4 + 4 | 4 + 4 |
| Combined cycles per minute, all seeds | 7.73 | 7.73 |
| Throws, including the first of each run | 262 | 262 |
| Overlaps after the first throw | 232/232 | 232/232 |
| Other ball already in play at release | 5.778 s | 5.778 s |
| Time still rolling before first low-wall contact | 0.138 s | 0.136–0.152 s |
| Speed of returning ball at release | 0.446–0.450 m/s | 0.439–0.450 m/s |
| Arrival after cup reached waiting point | 0.342–0.344 s | 0.342–0.344 s |
| Rise above release, flight | 9.89 cm, 0.36 s | 9.89 cm, 0.36 s |
| Sideways distance, median (range) | 29.20 cm (29.20–29.20) | 30.01 cm (21.29–38.57) |
| Peak share of joint limits, cup / toss | 71.61% / 92.89% | 82.97% / 92.89% |
| Control steps limited, cup / toss | 464 / 0 of 87,468 | 901 / 0 of 87,468 |
| Unplanned contacts | 0 | 0 |
| Resting x in metres, A | 0.4498–0.4504 | 0.4492–0.4545 |
| Resting x in metres, B | 0.5503–0.5505 | 0.5497–0.5550 |

**Camera visibility** from the same JSON files. Segmentation at policy resolution on seeds 20000–20004, sampled
every tenth control step. A ball counts as seen with at least five pixels. The denominator excludes frames where its
centre is inside the cup, independently for each colour. These counts use software EGL (llvmpipe) and may differ
on a GPU.

| Run and ball | Front | Side (`overhead`) | Either |
|---|---:|---:|---:|
| Calm A | 705/845 | 805/845 | 845/845 |
| Calm B | 865/980 | 930/980 | 980/980 |
| Pushed A | 705/846 | 805/846 | 846/846 |
| Pushed B | 860/979 | 932/979 | 979/979 |

**What failed.** Both checks stopped seed 20008 at 9.36 s before the first return. The replay
(`twoball_20008.log`, including the configuration) shows B at x = 0.55824 m before pickup and 0.56019 m during
the lift, with eight finger contacts and upward velocity 0.274 m/s. The band guard still applies below 0.06 m
while the ball is classified as in the box. It stopped the run 0.19 mm outside the band while B was gripped.
A was still in the cup. Both failures are included above. The check does not establish whether those lifts would
have succeeded if allowed to continue.

### Reproducing the runs

Run from the repo in WSL. The commands write to `$JUGGLING_HOME/results` by default. For the reported run this
directory was read-only, so absolute output names under `../juggling_results/` were used instead, outside Git.
For software EGL set `GALLIUM_DRIVER=llvmpipe` and `LP_NUM_THREADS=1` after sourcing the environment.

```bash
. juggling/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for gust in 0 0.08; do
    python -m juggling.relay_evaluate --controller expert --variant v3r3 --seeds selection30 \
        --workers 2 --gust "$gust" --name "twoball_reference_$gust"
    python -m juggling.twoball_check --seeds 20000-20029 --workers 3 --gust "$gust" --out "twoball_$gust.json"
done
python -m juggling.video --task relay --variant v3twoball --seeds 20000 --gust 0 --cycles 3 \
    --slow 1 --stride 2 --views video front --panel 'Calm   /   20000' expert --out juggling_twoball_calm.mp4
python -m juggling.video --task relay --variant v3twoball --seeds 20001 --gust .08 --cycles 3 \
    --slow 1 --stride 2 --views video front --panel 'Pushed   /   20001' expert --out juggling_twoball_pushed.mp4
```

The `_front.mp4` views show the release more clearly. The three-quarter views show the tray and both arms.
The films stop when both balls complete the requested cycles. The bottom line shows each ball's count and phase.
“Overlap” marks a release made during the previous return. Use the JSON for the exact duration of the overlap.

## 11. Two balls with the cup pouring at its waiting point

`v3twoball2` is a scripted MuJoCo expert. It passed **29/30 calm and 29/30 pushed**. Mean throughput rose from
7.73 to **8.70 completed returns per minute**, including the failed runs. In the pushed check the cup rim travelled
0.141 m per cycle, down from 0.846 m. Each throw after the first overlapped the preceding roll. The remaining
failure was during the first pickup of B. The checks and file names below cover the script only.

### Sizing the high end

The v1 logs lacked catch coordinates, so I replayed the same runs and measured the first sample inside the cup.
`twov2_v3twoball_0.08.json` has 262 entries. Rim centres spanned x = 0.5694–0.7289 m and y = 0.2065–0.3689 m.
Ball centres spanned x = 0.5695–0.7299 m and y = 0.2102–0.3720 m. A straight continuation of the old right
edge at x = 0.63 m would miss much of that region.

The four-wall tray keeps its 0.26 m inside width at each y. Only the new extension shifts sideways. The original
floor, low wall and sides up to y = 0 stay in place. The centre moves from x = 0.50 to 0.65 m over y = 0 to
0.13 m, then stays there to the new high wall at y = 0.40 m. The high section spans x = 0.52–0.78 m, covering
the measured ball centres plus the 0.02 m radius. The total footprint therefore shifts to the right at the high
end without widening either end. The sloped floor meshes continue the original plane at 0.10 rad. The low wall
remains at y = −0.30 m and the pick band at x = 0.44–0.56 m. See the configurations in `twov2_failures.log`
and the geometry checks in `tests/test_twoball_v2.py`.

### Pour and timing

The catch arm corrects for the push in flight, then settles upright at its existing waiting point
(0.65, 0.28, 0.55) m. This gives the ball the same downhill path after catches on either side. The wrist aims
the pour toward the low end with a yaw of −0.36 rad. Joint 7 tips by 1.45 rad. There is no carry to a separate
tip point or translation back. In `twov2_audit.log` the rim was within 0.30 mm of the waiting point at cup exit
on every completed return.

The arms share a clock. As soon as the cup plan is known, the next pickup is timed backwards from the end of
untipping. The previous catch still has to pass its own 0.50 s hold check. The upright pause keeps the ball in
the cup until the hand has cleared the low end. Pouring immediately would spend the available overlap while
the other arm was still picking up. Either ball can use the same final strip because the other is already in
the gripper by the time it rolls through. The next pickup uses the observed resting position and waits if
the ball is still returning.

Measured times in seconds for calm seed 20000, from `twov2_check_0.json`, `twov2_audit.log` and the motion
durations in `twov2_failures.log`.

```text
A    0.000  pick starts      5.238  release         5.600  enters cup
cup  5.640  settle and yaw   6.480  hold upright    8.360  begin tip
cup  9.760  dwell           10.180  begin untip    11.240  upright plan ends
A   10.100  exits cup       10.412  hits floor     11.360  hits wall   11.780  settled
B    5.940  pick starts     11.178  release        11.540  enters cup
A   11.880  next pick       17.118  release
```

The 11.178 s release leaves 0.182 s of A's roll. B enters 0.300 s after the planned end of untipping.
The JSON field `ready` measures rim position only. Use `due` for the end of the wrist motion. In both conditions
the previous ball had been in play for 5.578 s at release. From `twov2_audit.log`, the shortest interval from
verified rest to a new pickup was 0.040 s calm and 0.020 s pushed. This small margin limits further speedups.

### Check and comparison

Each condition uses seeds 20000–20029 with a 60 s budget apiece. Pushes are independent landing shifts up to
8 cm per horizontal axis. A two-ball pass requires at least three complete cycles per colour, overlap on every
subsequent release, no failure and joint speeds within the limits. The v1 overlap test still requires the
returning ball to be moving downhill before first wall contact. Settling at the wall earns no overlap.
Throughput counts all completed returns divided by all scheduled minutes, including early stops.

| Variant | Calm files | Pushed files |
|---|---|---|
| Round 3, one ball | `twov2_single_0.json`, `twov2_v3r3_0.json` | `twov2_single_0.08.json`, `twov2_v3r3_0.08.json` |
| Two balls v1 | `twoball_0.json`, `twov2_v3twoball_0.json` | `twoball_0.08.json`, `twov2_v3twoball_0.08.json` |
| Two balls v2 | `twov2_check_0.json` | `twov2_check_0.08.json` |

Cup travel is the mean 3D path of the rim centre between consecutive cup entries, sampled at 50 Hz. It includes
push corrections and excludes rotation about the rim. The v1 replay matched the original entry times and cycle
counts. All 262 shared pushes per condition matched v2 (`twov2_audit.log`). The two-ball checks sample peak joint
speeds and contacts at 500 Hz, the one-ball comparison at 50 Hz. Limiter counts are control steps with any
clipped joint target on that arm. Joint acceleration remains unconstrained.

| Condition | Pass | Cycles/min | Rim m/cycle | Peak cup / toss | Limited cup / toss of steps | Unplanned contacts |
|---|---:|---:|---:|---:|---:|---:|
| One calm | 30/30 | 5.00 | 1.049 | 92.85% / 94.46% | 2,160 / 0 of 90,000 | 0 |
| v1 calm | 29/30 | 7.73 | 0.782 | 71.61% / 92.89% | 464 / 0 of 87,468 | 0 |
| v2 calm | 29/30 | 8.70 | 0.031 | 58.30% / 92.89% | 0 / 0 of 87,458 | 0 |
| One pushed | 30/30 | 5.00 | 1.101 | 93.21% / 94.46% | 2,582 / 0 of 90,000 | 0 |
| v1 pushed | 29/30 | 7.73 | 0.846 | 82.97% / 92.89% | 901 / 0 of 87,468 | 0 |
| v2 pushed | 29/30 | 8.70 | 0.141 | 82.97% / 92.89% | 471 / 0 of 87,458 | 0 |

The checks log each flight to the descending catch-plane crossing. Distances below are medians, with the
sideways range in parentheses where it varies. The one-ball checker reconstructs release from the first control sample
in flight. The two-ball checker uses the physics step when the fingers lose contact.

| Condition | Rise (cm) | Sideways (cm) | Stop x range in metres, A then B |
|---|---:|---:|---|
| One calm | 9.89 | 29.20 (28.48–29.20) | 0.4977–0.4992 |
| v1 calm | 9.89 | 29.20 | 0.4498–0.4504 and 0.5503–0.5505 |
| v2 calm | 9.89 | 29.20 | 0.5004–0.5165 and 0.5101–0.5114 |
| One pushed | 9.89 | 29.98 (21.25–38.54) | 0.4978–0.5030 |
| v1 pushed | 9.89 | 30.01 (21.29–38.57) | 0.4492–0.4545 and 0.5497–0.5550 |
| v2 pushed | 9.89 | 30.13 (21.29–38.57) | 0.4892–0.5254 and 0.4781–0.5258 |

### Drop and roll

`twov2_check_0.json` and `twov2_check_0.08.json` each contain 291 throws and 261 completed returns. Passing
runs completed five A returns and four B returns. A final catch still in the cup at cutoff earns no return.
Drop is the decrease in ball centre height from first cup exit to first floor contact. Rebound is the maximum
rise above a plane through that contact parallel to the inclined floor, including the rest of the roll.
Standard deviations use all stops in the condition (`twov2_audit.log`).

| Measurement | Calm | Pushed |
|---|---:|---:|
| Overlapping releases after the first | 261/261 | 261/261 |
| Release to previous ball's first low-wall contact | 0.180–0.256 s | 0.166–0.344 s |
| Vertical drop | 43.41–43.89 cm | 43.36–43.97 cm |
| Maximum rebound | 2.31 cm | 2.93 cm |
| First impact y | 0.1799–0.1829 m | 0.1789–0.1843 m |
| First impact to low wall | 0.946–1.024 s | 0.934–1.112 s |
| Resting x, mean ± population SD | 0.5110 ± 0.0014 m | 0.5085 ± 0.0072 m |
| Resting y | −0.2800 m | −0.2800 m |
| Stops inside pick band | 261/261 | 261/261 |

No return bounced out. Neither flight nor either arm touched a wall. There were no ball-ball contacts or
returning-ball contacts with an arm. As in v1 the pushed ball alone can pass through the opening fingers
just after release. The returning ball stays collidable throughout.

### Cameras

The same JSON files give segmentation counts on seeds 20000–20004 at every tenth control step, using software
EGL. The denominator excludes the frames where that ball's centre is inside the cup. At least five pixels must
be visible. The side policy camera is named `overhead`. The top movie uses a different camera.

| Run | Ball | Front | Side | Either |
|---|---|---:|---:|---:|
| One calm | A | 1041/1190 | 1135/1190 | 1190/1190 |
| v1 calm | A | 705/845 | 805/845 | 845/845 |
| v1 calm | B | 865/980 | 930/980 | 980/980 |
| v2 calm | A | 805/935 | 885/935 | 935/935 |
| v2 calm | B | 900/1030 | 985/1030 | 1030/1030 |
| One pushed | A | 1045/1201 | 1164/1201 | 1201/1201 |
| v1 pushed | A | 705/846 | 805/846 | 846/846 |
| v1 pushed | B | 860/979 | 932/979 | 979/979 |
| v2 pushed | A | 806/936 | 885/936 | 936/936 |
| v2 pushed | B | 897/1029 | 984/1029 | 1029/1029 |

### Failures and the missed-catch check

- Calm and pushed v2 both stopped on **20008**, B outside the pick band at 9.16 s. B started at x = 0.55824 m.
  At x = 0.56019 m and z = 0.05473 m it was moving upward with eight finger contacts. A was still in the cup.
  The unchanged low-height guard counted the 0.19 mm excursion as a failure. Neither run earned a cycle.
  The same seed failed in both v1 runs at 9.36 s (section 10). Neither one-ball check had a failure.
- In a separate fault test on seed 9942 with catch feedback disabled, the height guard called a missed catch
  at 5.660 s. Continuing just the physics showed contact with `box_floor_extension_1` at 5.756 s.
  The regression test also checks the tray-contact guard directly. Only a confirmed catch can transition to
  a return. This deliberate miss is outside the scored runs. Both replays are in `twov2_failures.log`.

### Reproducing the checks and films

Run these commands from the repository in WSL. The checkers require new output filenames. The original run
used absolute paths in `../juggling_results/` because the usual results directory was read-only. For the v1
catch coordinates and travel, run the same two-ball command with `--variant v3twoball` and a fresh filename.
Its per-throw `catch_rim`, `catch_ball` and `travel` fields now include the measurements from the replay.

```bash
. juggling/env.sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
for gust in 0 0.08; do
    python -m juggling.twoball_check --variant v3twoball2 --seeds 20000-20029 --workers 3 \
        --gust "$gust" --out "twov2_check_$gust.json"
    python -m juggling.relay3_check --variant v3r3 --full-minute --camera-stride 10 --workers 1 \
        --gust "$gust" --out "twov2_single_$gust.json"
done
python -m juggling.video --task relay --variant v3twoball2 --seeds 20000 --gust 0 --cycles 3 \
    --slow 1 --stride 2 --views video front top --panel 'In place   /   Calm   /   20000' expert \
    --out juggling_twoball_v2_calm.mp4
python -m juggling.video --task relay --variant v3twoball2 --seeds 20001 --gust .08 --cycles 3 \
    --slow 1 --stride 2 --views video front top --panel 'In place   /   Pushed   /   20001' expert \
    --out juggling_twoball_v2_pushed.mp4
```

The main files give the three-quarter view. The `_front.mp4` files show the release and the `_top.mp4` files
show the offset tray and the separation between pickup and return.

Both film seeds reached the goal in every view (`twov2_film_calm_*.log`, `twov2_film_pushed_*.log`).
`twov2_video_audit.log` records the decoded frame counts. The same seeds reproduced all previously saved
throw fields for v1 and v2 in `twov2_regression.log`. The new tests passed in the project environment
(`twov2_unit.log`). The full suite passed with the PyAV fallback in a temporary environment
(`twov2_tests.log`, 200 tests, one torchvision deprecation warning).
