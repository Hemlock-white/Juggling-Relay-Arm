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

**Joint speeds.** The check also measures how fast the joints really turn in the simulation (the simulator does not
enforce the limits). On the same two pushed runs (seeds 20000–20001), Stage 3's script went over the limits too: its
toss arm reached 163% (joint 4, leaving the resting pose) and its cup arm 157–210% (joint 2 as the cup starts back after
the catch, joint 7 while tipping). In v3 the toss arm stays at 94%; the cup arm's return and tip are Stage 3's moves and
still go over (157–179% on those two runs, at most 180% over the 30). On a real FR3 they would need to be
slower.

| File | What it does |
|---|---|
| `juggling/relay3_env.py` | `RELAY3` (the throw, the box, the tip point, the timings) and the environment and script classes; `classes(variant)` |
| `juggling/scene.py` (`box_wall_above_floor`) | Box walls whose tops follow the sloped floor |
| `juggling/toss_search.py --variant relay3` | Release search from the box, checking the whole cycle |
| `juggling/relay3_check.py` | Script check: cycles, arc, joint and hand speeds, where tipped balls stop, contacts, cameras; `--stage3` runs Stage 3 for comparison |
| `juggling/relay_record.py`, `relay_evaluate.py`, `video.py` `--variant relay3` | Recording, evaluation and films of v3 |
| `juggling/brev/` | `setup_v3.sh`, `pipeline_v3.sh`, `check_compare.py`, `hf_sync.py` (uploads to a private Hugging Face repo) |
| `tests/test_relay3.py` | The low wall is Stage 3's; only the throw and the box differ |

From `stage3-relay-v2`, unchanged: `toss_plan.py` (options for a pose to pass through and where the grasp search
starts; Stage 3 does not use them), `relay_expert.py` (`GRASP_FROM_READY`) and `relay_env.py` (fingers made solid again
in every new environment after a run that ended while they were see-through). Stage 3's relay and toss tests pass with
them (9 of 9).

The bounce calibration in `throws.py` and the confidence interval in `evaluate.py` are adapted from Mini PAC-MAN, an
earlier group course project (ICT PAI, November 2026).
