#!/usr/bin/env bash
# Relay v2 round 3 (prefix v2c) or round 4 (v2d) on the instance: gate, record, check, train, choose checkpoint and
# re-planning, evaluate, pick attempts per ball cell, film. Every file is uploaded by hf_sync.py as it is written.
#   tmux new -d -s r3 'bash ~/Juggling-Relay-Arm/juggling/brev/pipeline3.sh v2c 7200'
#   tmux new -d -s r4 'bash ~/Juggling-Relay-Arm-r4/juggling/brev/pipeline3.sh v2d 7700'   (round 4, its own checkout)
# A finished stage leaves ~/jobs/<prefix>_done_<stage>, so a rerun goes on from the stage that stopped.
set -uo pipefail
P=${1:-v2c}; FIRST_SEED=${2:-7200}
FULL=72; THREE=18; PICK=162; CATCH=150
J=~/jobs; R=~/juggling/results; T=~/juggling/train/act_$P/checkpoints; W=15
cd "$(dirname "$(readlink -f "$0")")/../.." && . ~/juggling/.venv/bin/activate && . juggling/env.sh  # the repository this script is in
export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
SPECS="--spec my_specs/juggling_relay_v2/throw_coverage.ttl --spec my_specs/juggling_relay_v2/object_pose.ttl"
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
  python -m juggling.relay_evaluate --variant relay2 --controller act --checkpoint $T/$1/pretrained_model --name $name \
    --seeds selection30 --stop-after 3 --replan $2 --workers $3 > $J/${P}_select_$1_r$2.log 2>&1 || fail "select $1 replan $2"
  mark "select $1 replan $2: $(score $name)"
}
mark "start, code $(git log --oneline -1 | cut -c1-60)"

if ! done_ gate; then
  mark "gate start: 30 pushed scripted runs, ball anywhere in the pick area, $W processes"
  for k in $(seq 0 14); do
    a=$((20000 + 2 * k)); python -m juggling.relay2_check --seeds $a-$((a + 1)) --gust 0.08 --out ${P}_gate_part$k.json > $J/${P}_gate_part$k.log 2>&1 &
  done
  wait
  python juggling/brev/gate_merge.py $P > $J/${P}_gate.log 2>&1 || fail "gate merge (${P}_gate.log)"
  read reached seen rise <<< "$(python -c "import json;s=json.load(open('$R/${P}_gate.json'))['summary'];print(s['reached'], s['visibility']['any_camera_out_of_cup'], s['arc']['rise']['median'])")"
  mark "gate: $reached/30 reached 3 cycles; some camera sees the ball out of the cup in $seen of the frames; rise median $rise m"
  python -c "import sys; sys.exit(0 if $reached >= 28 and $seen >= 0.999 and 0.09 <= $rise <= 0.11 else 1)" || { mark "GATE_FAILED"; exit 2; }
  finish gate
fi

if ! done_ record; then
  mark "record start: $FULL full cycles, $THREE three-cycle episodes, $PICK pick clips, $CATCH catch clips"
  python -m juggling.relay_record --variant relay2 --name ${P}_catch --episodes $FULL --three-cycle $THREE --pick-clips $PICK --clips $CATCH \
    --first-seed $FIRST_SEED --workers $W 2>&1 | grep --line-buffered -v -E "Loading|Map:" > $J/${P}_record.log || fail "record (${P}_record.log)"
  python -c "import json;i=json.load(open('$HOME/juggling/datasets/${P}_catch/meta/info.json'));r=json.load(open('$HOME/juggling/datasets/${P}_catch/recording.json'));print('episodes, frames:', i['total_episodes'], i['total_frames'], r['kinds'], 'attempts', r['attempts'], r['seconds'], 's')" >> $J/${P}_record.log
  mark "$(tail -1 $J/${P}_record.log)"
  python scripts/store.py ingest --dataset ~/juggling/datasets/${P}_catch --task juggling_relay_v2 > $J/${P}_verify.log 2>&1 || fail "ingest (${P}_verify.log)"
  python scripts/store.py verify --store stores/${P}_catch $SPECS --format text --json $R/${P}_catch_verify.json >> $J/${P}_verify.log 2>&1 \
    && mark "verify: specs met" || mark "verify: NOT met (${P}_verify.log), training anyway; to be reported"
  cp stores/${P}_catch/figures/throw_coverage__ball_throw.png $R/${P}_landing_coverage.png
  cp stores/${P}_catch/figures/object_pose__ball.png $R/${P}_ball_coverage.png
  touch $J/upload_${P}_catch  # hf_sync.py uploads the dataset and its store now
  finish record
fi

STEPS="012000 016000 020000 024000 028000 032000"
early_select() {  # alongside training: replan 1 and 5 on each saved checkpoint, while at least 5,000 steps are left
  for s in 012000 016000 020000 024000; do
    until { [ -e $T/$s/pretrained_model/model.safetensors ] && [ "$(step_now)" -ge $((10#$s + 500)) ]; } || done_ train; do sleep 30; done
    { done_ train || [ "$(step_now)" -gt 27000 ]; } && return 0
    sel $s 1 7; sel $s 5 7
  done
}
if ! done_ train; then
  mark "train start: act_$P, 32000 steps, checkpoints every 4000"
  early_select & early=$!
  python -m juggling.train --dataset ${P}_catch --name act_$P --steps 32000 --save-every 4000 2>&1 | grep --line-buffered -v Loading > $J/${P}_train.log \
    || fail "train (${P}_train.log)"
  finish train
  wait $early
fi

if ! done_ select; then
  for s in $STEPS; do sel $s 1 14; sel $s 5 14; done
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
      python -m juggling.relay_evaluate --variant relay2 --controller $c $extra --name ${P}_${c}_gust$g --gust $g --workers 14 > $J/${P}_eval_${c}_$g.log 2>&1 \
        || fail "evaluate $c $g"
      mark "evaluate $c gust $g: $(score ${P}_${c}_gust$g)"
    done
  done
  python -m juggling.relay_catches ${P}_act_gust0.08 ${P}_still_gust0.08 ${P}_expert_gust0.08 > $R/${P}_catches.txt 2>&1 || fail "catches"
  for n in ${P}_act_gust0.08 ${P}_act_gust0 ${P}_expert_gust0.08; do python -m juggling.relay_picks $n >> $J/${P}_picks.log 2>&1 || fail "picks $n"; done
  python scripts/store.py compare --store stores/${P}_catch --spec my_specs/juggling_relay_v2/object_pose.ttl --no-save --format text \
    --rollout-log $R/${P}_act_gust0.08_picks.jsonl $R/${P}_act_gust0_picks.jsonl --json $R/${P}_picks_compare.json > $R/${P}_picks_compare.txt 2>&1
  for f in stores/${P}_catch/figures/compare/*.png; do [ -e "$f" ] && cp "$f" $R/${P}_compare_$(basename $f); done
  mark "picks per cell compared ($(grep -c . $R/${P}_picks_compare.txt) lines)"
  finish evaluate
fi

if ! done_ film; then
  V="--views video front top --task relay2 --slow 1 --cycles 3 --replan $replan --seeds 10000 10001"
  [ -e $R/juggling_${P}_calm.mp4 ] || python -m juggling.video $V --gust 0 --out juggling_${P}_calm.mp4 \
    --panel "Policy, calm ($(short ${P}_act_gust0))" $C --panel "Script, calm ($(short ${P}_expert_gust0))" expert > $J/${P}_film_calm.log 2>&1 || fail "film calm"
  [ -e $R/juggling_${P}_pushes.mp4 ] || python -m juggling.video $V --gust 0.08 --out juggling_${P}_pushes.mp4 \
    --panel "Cup held still ($(short ${P}_still_gust0.08))" still --panel "Policy ($(short ${P}_act_gust0.08))" $C \
    --panel "Script ($(short ${P}_expert_gust0.08))" expert > $J/${P}_film_pushes.log 2>&1 || fail "film pushes"
  finish film
fi
mark "ALL_DONE"
