#!/usr/bin/env bash
# Relay v2 round 2 (code 94186b0 or later): gate, record, check, train, choose checkpoint and re-planning, evaluate, film.
#   tmux new -d -s r2 'bash ~/jobs/pipeline2.sh'
# Names: v2b_* (round 1 was v2_*), so nothing of round 1 is overwritten. Progress lines start with "r2" in status.txt.
set -uo pipefail
J=~/jobs; R=~/juggling/results; T=~/juggling/train/act_v2b/checkpoints; W=15
cd ~/Juggling-Relay-Arm && git pull -q --ff-only && . ~/juggling/.venv/bin/activate && . juggling/env.sh
export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
mark() { echo "$(date +%H:%M:%S) r2 $*" | tee -a $J/status.txt; }
fail() { mark "FAILED: $*"; exit 1; }
done_() { [ -e $J/r2_done_$1 ]; }
finish() { touch $J/r2_done_$1; mark "$1 done"; }
score() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}, mean {s['cycles_mean']} cycles, {s['failures']}\")"; }
short() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}\")"; }
step_now() { grep -o '"step": [0-9]*' $J/r2_train.log 2>/dev/null | tail -1 | grep -o '[0-9]*$' || echo 0; }
sel() {  # checkpoint replan workers
  local name=sel30_v2b_$1_r$2
  [ -e $R/$name.json ] && return 0
  python -m juggling.relay_evaluate --variant relay2 --controller act --checkpoint $T/$1/pretrained_model --name $name \
    --seeds selection30 --stop-after 3 --replan $2 --workers $3 > $J/r2_select_$1_r$2.log 2>&1 || fail "select $1 replan $2"
  mark "select $1 replan $2: $(score $name)"
}
mark "start, code $(git log --oneline -1 | cut -c1-60)"

if ! done_ gate; then
  mark "gate start: 30 pushed scripted runs, $W processes"
  for k in $(seq 0 14); do
    a=$((20000 + 2 * k)); python -m juggling.relay2_check --seeds $a-$((a + 1)) --gust 0.08 --out v2b_gate_part$k.json > $J/r2_gate_part$k.log 2>&1 &
  done
  wait
  python $J/gate_merge.py v2b > $J/r2_gate.log 2>&1 || fail "gate merge (r2_gate.log)"
  reached=$(python -c "import json;print(json.load(open('$R/v2b_gate.json'))['summary']['reached'])")
  mark "gate: $reached/30 reached 3 cycles; $(python -c "import json;s=json.load(open('$R/v2b_gate.json'))['summary'];print('failures', s['failures'], 'rise', round(s['arc']['rise']['median'],3), 'seen out of cup', round(s['visibility']['any_camera_out_of_cup'],4))")"
  [ "$reached" -ge 28 ] || { mark "GATE_FAILED"; exit 2; }
  finish gate
fi

if ! done_ record; then
  mark "record start: 100 full cycles + 150 catch clips"
  python -m juggling.relay_record --variant relay2 --name v2b_catch --episodes 100 --clips 150 --first-seed 6400 --workers $W 2>&1 \
    | grep --line-buffered -v -E "Loading|Map:" > $J/r2_record.log || fail "record (r2_record.log)"
  python -c "import json;i=json.load(open('$HOME/juggling/datasets/v2b_catch/meta/info.json'));print('episodes, frames:', i['total_episodes'], i['total_frames'])" >> $J/r2_record.log
  mark "$(tail -1 $J/r2_record.log)"
  python scripts/store.py ingest --dataset ~/juggling/datasets/v2b_catch --task juggling_relay_v2 > $J/r2_verify.log 2>&1 || fail "ingest"
  python scripts/store.py verify --store stores/v2b_catch --spec my_specs/juggling_relay_v2/throw_coverage.ttl \
    --spec my_specs/juggling_relay_v2/object_pose.ttl --format text --json $R/v2b_catch_verify.json >> $J/r2_verify.log 2>&1 \
    && mark "verify: specs met" || mark "verify: NOT met (r2_verify.log), training anyway; to be reported"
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
  until [ -e $J/done_train ]; do sleep 30; done  # round 1 training has the GPU until it ends
  mark "train start: act_v2b, 32000 steps, checkpoints every 4000"
  early_select & early=$!
  python -m juggling.train --dataset v2b_catch --name act_v2b --steps 32000 --save-every 4000 2>&1 | grep --line-buffered -v Loading > $J/r2_train.log \
    || fail "train (r2_train.log)"
  finish train
  wait $early
fi

if ! done_ select; then
  for s in $STEPS; do sel $s 1 14; sel $s 5 14; done
  python - > $J/r2_chosen.txt <<'PY' || fail "choose"
import json, pathlib
R = pathlib.Path.home() / "juggling/results"
rows = [json.loads(p.read_text()) for p in sorted(R.glob("sel30_v2b_*_r*.json"))]
best = max(rows, key=lambda s: (s["three_cycles"], s["cycles_mean"]))
print(best["name"].split("_")[2], best["replan"])
PY
  mark "chosen: $(cat $J/r2_chosen.txt) (checkpoint, replan: most selection runs reaching 3 cycles, then mean cycles)"
  finish select
fi
read best replan < $J/r2_chosen.txt
C=$T/$best/pretrained_model

if ! done_ evaluate; then
  for g in 0.08 0; do
    for c in act expert still; do
      [ -e $R/v2b_${c}_gust$g.json ] && continue
      extra=""; [ $c = act ] && extra="--checkpoint $C --replan $replan"
      python -m juggling.relay_evaluate --variant relay2 --controller $c $extra --name v2b_${c}_gust$g --gust $g --workers 14 > $J/r2_eval_${c}_$g.log 2>&1 \
        || fail "evaluate $c $g"
      mark "evaluate $c gust $g: $(score v2b_${c}_gust$g)"
    done
  done
  python -m juggling.relay_catches v2b_act_gust0.08 v2b_still_gust0.08 v2b_expert_gust0.08 > $R/v2b_catches.txt 2>&1 || fail "catches"
  finish evaluate
fi

if ! done_ film; then
  V="--views video front top --task relay2 --slow 1 --cycles 3 --replan $replan --seeds 10000 10001"
  [ -e $R/juggling_v2b_calm.mp4 ] || python -m juggling.video $V --gust 0 --out juggling_v2b_calm.mp4 \
    --panel "Policy, calm ($(short v2b_act_gust0))" $C --panel "Script, calm ($(short v2b_expert_gust0))" expert > $J/r2_film_calm.log 2>&1 || fail "film calm"
  [ -e $R/juggling_v2b_pushes.mp4 ] || python -m juggling.video $V --gust 0.08 --out juggling_v2b_pushes.mp4 \
    --panel "Cup held still ($(short v2b_still_gust0.08))" still --panel "Policy ($(short v2b_act_gust0.08))" $C \
    --panel "Script ($(short v2b_expert_gust0.08))" expert > $J/r2_film_pushes.log 2>&1 || fail "film pushes"
  finish film
fi
mark "ALL_DONE"
