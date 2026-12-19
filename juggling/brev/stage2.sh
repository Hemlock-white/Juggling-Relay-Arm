#!/usr/bin/env bash
# Relay v2, second half: choose the checkpoint AND how often the policy re-plans (after every 1 or 5 control steps) on
# the 30 selection runs, then evaluate and film. Replaces the pipeline's own select/evaluate/film stages, which re-planned
# after every step only: that way the 12k and 16k policies stopped at the ready pose above the ball and never picked it
# up, while re-planning every 5 steps the 16k policy picked it up (diag_pick.py / diag_pick2.py, seed 20000).
#   tmux new -d -s s2 'bash ~/jobs/stage2.sh'
set -uo pipefail
J=~/jobs; R=~/juggling/results; T=~/juggling/train/act_v2/checkpoints
cd ~/Juggling-Relay-Arm && . ~/juggling/.venv/bin/activate && . juggling/env.sh
export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
mark() { echo "$(date +%H:%M:%S) $*" | tee -a $J/status.txt; }
fail() { mark "FAILED: $*"; exit 1; }
score() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}, mean {s['cycles_mean']} cycles, {s['failures']}\")"; }
short() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}\")"; }
step_now() { grep -o '"step": [0-9]*' $J/train.log | tail -1 | grep -o '[0-9]*$'; }
sel() {  # checkpoint replan workers
  local name=sel30_v2_$1_r$2
  [ -e $R/$name.json ] && return 0
  python -m juggling.relay_evaluate --variant relay2 --controller act --checkpoint $T/$1/pretrained_model --name $name \
    --seeds selection30 --stop-after 3 --replan $2 --workers $3 > $J/select_$1_r$2.log 2>&1 || fail "select $1 replan $2"
  mark "select $1 replan $2: $(score $name)"
}
STEPS="012000 016000 020000 024000 028000 032000"
mark "stage2 start: selection with replan 1 and 5"
# While training runs: replan 5 on the checkpoints already saved, with few workers (the early replan-1 job uses 10).
for s in $STEPS; do
  until { [ -e $T/$s/pretrained_model/model.safetensors ] && [ "$(step_now)" -ge $((10#$s + 500)) ]; } || [ -e $J/done_train ]; do sleep 30; done
  [ -e $J/done_train ] && break
  sel $s 5 5
done
# After training and the early replan-1 job: everything left, with all CPUs.
until [ -e $J/done_train ] && ! tmux has-session -t sel 2>/dev/null; do sleep 30; done
for s in $STEPS; do sel $s 1 14; sel $s 5 14; done
python - > $J/chosen2.txt <<'PY' || fail "choose"
import json, pathlib
R = pathlib.Path.home() / "juggling/results"
rows = [json.loads(p.read_text()) for p in sorted(R.glob("sel30_v2_*_r*.json"))]
best = max(rows, key=lambda s: (s["three_cycles"], s["cycles_mean"]))
print(best["name"].split("_")[2], best["replan"])
PY
read best replan < $J/chosen2.txt
C=$T/$best/pretrained_model
mark "chosen: checkpoint $best, replan $replan (most selection runs reaching 3 cycles, then mean cycles)"

for g in 0.08 0; do
  for c in act expert still; do
    [ -e $R/v2_${c}_gust$g.json ] && continue
    extra=""; [ $c = act ] && extra="--checkpoint $C --replan $replan"
    python -m juggling.relay_evaluate --variant relay2 --controller $c $extra --name v2_${c}_gust$g --gust $g --workers 14 > $J/eval_${c}_$g.log 2>&1 \
      || fail "evaluate $c $g"
    mark "evaluate $c gust $g: $(score v2_${c}_gust$g)"
  done
done
python -m juggling.relay_catches v2_act_gust0.08 v2_still_gust0.08 v2_expert_gust0.08 > $R/v2_catches.txt 2>&1 || fail "catches"
mark "catches: $(tr '\n' ' ' < $R/v2_catches.txt | cut -c1-300)"

V="--views video front top --task relay2 --slow 1 --cycles 3 --replan $replan --seeds 10000 10001"
[ -e $R/juggling_v2_calm.mp4 ] || python -m juggling.video $V --gust 0 --out juggling_v2_calm.mp4 \
  --panel "Policy, calm ($(short v2_act_gust0))" $C --panel "Script, calm ($(short v2_expert_gust0))" expert > $J/film_calm.log 2>&1 || fail "film calm"
mark "film calm done"
[ -e $R/juggling_v2_pushes.mp4 ] || python -m juggling.video $V --gust 0.08 --out juggling_v2_pushes.mp4 \
  --panel "Cup held still ($(short v2_still_gust0.08))" still --panel "Policy ($(short v2_act_gust0.08))" $C \
  --panel "Script ($(short v2_expert_gust0.08))" expert > $J/film_pushes.log 2>&1 || fail "film pushes"
mark "STAGE2_DONE"
