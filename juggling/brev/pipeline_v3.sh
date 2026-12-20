#!/usr/bin/env bash
# One relay v3 round on the instance: script check again (compared run by run with the laptop's), record, spec check,
# train, choose the checkpoint, evaluate, film. The recipe is Stage 3's catch practice: 50 full cycles + 150 catch clips
# from seed 6400 (the same seeds as relay_catch), the 32,000-step schedule stopped at 24,000 steps (the catch-practice
# run ended at about 23,500), checkpoints every 4,000, 30 pushed selection runs per checkpoint at replan 1 and 5.
# The rounds differ only in their variant (juggling/relay3_env.py):
#   tmux new -d -s r0 'bash ~/Juggling-Relay-Arm/juggling/brev/pipeline_v3.sh v3r0 relay'   # round 0: catch practice
#   tmux new -d -s r2 'bash ~/Juggling-Relay-Arm/juggling/brev/pipeline_v3.sh v3r2 v3r2'    # round 2: + speed limits + arc
# Two rounds share the instance (GCP g2-standard-32: one L4, 32 vCPUs, 128 GB), so each uses W=15 processes by default.
# A finished stage leaves ~/jobs/<prefix>_done_<stage>, so a rerun goes on from the stage that stopped.
set -uo pipefail
P=${1:?prefix}; VARIANT=${2:?variant}; FIRST_SEED=${3:-6400}; W=${4:-15}
FULL=50; CATCH=150
J=~/jobs; R=~/juggling/results; T=~/juggling/train/act_$P/checkpoints
LAPTOP_CHECK=${LAPTOP_CHECK:-check30_$VARIANT.json}  # the laptop's check, copied into results/ before the start
cd "$(dirname "$(readlink -f "$0")")/../.." && . ~/juggling/.venv/bin/activate && . juggling/env.sh  # the repository this script is in
export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
SPECS="--spec my_specs/juggling_relay/throw_coverage.ttl --spec my_specs/juggling_relay/object_pose.ttl"
mkdir -p $J $R
# Two trainings hold about 19 of the L4's 22 GB; one policy evaluation (the policy and its rendering processes) needs about
# 1.6 GB more, two at once do not fit (the first run's 8,000-step selections ran out of memory). So policy evaluations and
# films take turns on the GPU across rounds.
GPU="flock $J/gpu_eval.lock"
mark() { echo "$(date +%H:%M:%S) $P $*" | tee -a $J/status.txt; }
fail() { mark "FAILED: $*"; exit 1; }
done_() { [ -e $J/${P}_done_$1 ]; }
finish() { touch $J/${P}_done_$1; mark "$1 done"; }
score() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}, mean {s['cycles_mean']} cycles, {s['failures']}\")"; }
short() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}\")"; }
step_now() { grep -o '"step": [0-9]*' $J/${P}_train.log 2>/dev/null | tail -1 | grep -o '[0-9]*$' || echo 0; }
sel() {  # checkpoint replan workers
  local name=sel30_${P}_$1_r$2
  [ -e $R/$name.json ] && return 0
  $GPU python -m juggling.relay_evaluate --variant $VARIANT --controller act --checkpoint $T/$1/pretrained_model --name $name \
    --seeds selection30 --stop-after 3 --replan $2 --workers $3 > $J/${P}_select_$1_r$2.log 2>&1 || fail "select $1 replan $2"
  mark "select $1 replan $2: $(score $name)"
}
mark "start: variant $VARIANT, code $(git log --oneline -1 | cut -c1-60)"

if ! done_ check; then
  # The same 30 pushed scripted runs as on the laptop. Everything but the camera counts must come out the same.
  [ -e $R/${P}_check_30.json ] || python -m juggling.relay3_check --variant $VARIANT --seeds 20000-20029 --gust 0.08 --workers $W \
    --out ${P}_check_30.json > $J/${P}_check.log 2>&1 || fail "check (${P}_check.log)"
  python juggling/brev/check_compare.py $R/$LAPTOP_CHECK $R/${P}_check_30.json > $J/${P}_check_compare.txt 2>&1 \
    || { mark "CHECK_DIFFERS from the laptop ($J/${P}_check_compare.txt)"; exit 2; }
  mark "check: $(head -1 $J/${P}_check_compare.txt)"
  finish check
fi

if ! done_ record; then
  mark "record start: $FULL full cycles, $CATCH catch clips, from seed $FIRST_SEED"
  python -m juggling.relay_record --variant $VARIANT --name ${P}_catch --episodes $FULL --clips $CATCH --first-seed $FIRST_SEED --workers $W 2>&1 \
    | grep --line-buffered -v -E "Loading|Map:" > $J/${P}_record.log || fail "record (${P}_record.log)"
  python -c "import json;i=json.load(open('$HOME/juggling/datasets/${P}_catch/meta/info.json'));r=json.load(open('$HOME/juggling/datasets/${P}_catch/recording.json'));print('episodes, frames:', i['total_episodes'], i['total_frames'], 'attempts', r['attempts'])" >> $J/${P}_record.log
  mark "$(tail -1 $J/${P}_record.log)"
  python scripts/store.py ingest --dataset ~/juggling/datasets/${P}_catch --task juggling_relay > $J/${P}_verify.log 2>&1 || fail "ingest (${P}_verify.log)"
  python scripts/store.py verify --store stores/${P}_catch $SPECS --format text --json $R/${P}_catch_verify.json >> $J/${P}_verify.log 2>&1 \
    && mark "verify: specs met" || { mark "VERIFY_FAILED: specs not met (${P}_verify.log); not training"; exit 3; }
  cp stores/${P}_catch/figures/throw_coverage__ball_throw.png $R/${P}_landing_coverage.png
  cp stores/${P}_catch/figures/object_pose__ball.png $R/${P}_ball_coverage.png
  touch $J/upload_${P}_catch  # hf_sync.py uploads the dataset and its store now
  finish record
fi

STEPS="008000 012000 016000 020000 024000"
early_select() {  # alongside training: replan 1 (Stage 3's choice) and 5 on each checkpoint as it is saved
  for s in 008000 012000 016000 020000; do
    until { [ -e $T/$s/pretrained_model/model.safetensors ] && [ "$(step_now)" -ge $((10#$s + 500)) ]; } || done_ train; do sleep 30; done
    sel $s 1 $W; sel $s 5 $W
  done
}
if ! done_ train; then
  mark "train start: act_$P, 32000-step schedule stopped at 24000, checkpoints every 4000"
  early_select & early=$!
  python -m juggling.train --dataset ${P}_catch --name act_$P --steps 32000 --stop-at 24000 --save-every 4000 2>&1 | grep --line-buffered -v Loading > $J/${P}_train.log \
    || fail "train (${P}_train.log)"
  finish train
  wait $early
fi

if ! done_ select; then
  for s in $STEPS; do sel $s 1 $W; sel $s 5 $W; done
  python - > $J/${P}_chosen.txt <<PY || fail "choose"
import json, pathlib
R = pathlib.Path.home() / "juggling/results"
rows = [json.loads(p.read_text()) for p in sorted(R.glob("sel30_${P}_*_r*.json"))]
best = max(rows, key=lambda s: (s["three_cycles"], s["cycles_mean"]))
print(best["name"].split("_")[2], best["replan"])
PY
  mark "chosen: $(cat $J/${P}_chosen.txt) (checkpoint, replan: most selection runs reaching 3 cycles, then mean cycles)"
  finish select
fi
read best replan < $J/${P}_chosen.txt
C=$T/$best/pretrained_model

if ! done_ evaluate; then
  for g in 0.08 0; do
    for c in act expert still; do
      [ -e $R/${P}_${c}_gust$g.json ] && continue
      extra=""; [ $c = act ] && extra="--checkpoint $C --replan $replan"
      $GPU python -m juggling.relay_evaluate --variant $VARIANT --controller $c $extra --name ${P}_${c}_gust$g --gust $g --workers $W > $J/${P}_eval_${c}_$g.log 2>&1 \
        || fail "evaluate $c $g"
      mark "evaluate $c gust $g: $(score ${P}_${c}_gust$g)"
    done
  done
  python -m juggling.relay_catches ${P}_act_gust0.08 ${P}_still_gust0.08 ${P}_expert_gust0.08 > $R/${P}_catches.txt 2>&1 || fail "catches"
  finish evaluate
fi

if ! done_ film; then
  V="--views video front top --task relay --variant $VARIANT --slow 1 --cycles 3 --replan $replan --seeds 10000 10001"
  [ -e $R/juggling_${P}_calm.mp4 ] || $GPU python -m juggling.video $V --gust 0 --out juggling_${P}_calm.mp4 \
    --panel "Policy, calm ($(short ${P}_act_gust0))" $C --panel "Script, calm ($(short ${P}_expert_gust0))" expert > $J/${P}_film_calm.log 2>&1 || fail "film calm"
  [ -e $R/juggling_${P}_pushes.mp4 ] || $GPU python -m juggling.video $V --gust 0.08 --out juggling_${P}_pushes.mp4 \
    --panel "Cup held still ($(short ${P}_still_gust0.08))" still --panel "Policy ($(short ${P}_act_gust0.08))" $C \
    --panel "Script ($(short ${P}_expert_gust0.08))" expert > $J/${P}_film_pushes.log 2>&1 || fail "film pushes"
  finish film
fi
mark "ALL_DONE"
