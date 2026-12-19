#!/usr/bin/env bash
# Relay v2 on the Brev instance, start to finish: setup, gate, record, check, train, choose, evaluate, film.
#   tmux new -d -s v2 'bash ~/jobs/pipeline.sh'
# Progress: ~/jobs/status.txt; logs: ~/jobs/*.log. A finished stage leaves ~/jobs/done_<stage>, so a rerun goes on from
# the stage that stopped.
set -uo pipefail
J=~/jobs; R=~/juggling/results; REPO=~/Juggling-Relay-Arm; W=15
mark() { echo "$(date +%H:%M:%S) $*" | tee -a $J/status.txt; }
fail() { mark "FAILED: $*"; exit 1; }
done_() { [ -e $J/done_$1 ]; }
finish() { touch $J/done_$1; mark "$1 done"; }
score() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}\")"; }

if ! done_ setup; then
  mark "setup start"
  { [ -d $REPO ] || git clone -q --branch stage3-relay-v2 https://github.com/Hemlock-white/Juggling-Relay-Arm.git $REPO; } || fail "clone"
  cd $REPO && git pull -q --ff-only && git log --oneline -1 > $J/setup.log 2>&1 || fail "git pull"
  mkdir -p ~/juggling/results ~/juggling/logs
  [ -d ~/juggling/.venv ] || uv venv -q -p 3.11 ~/juggling/.venv >> $J/setup.log 2>&1 || fail "venv"
  . ~/juggling/.venv/bin/activate
  uv pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128 >> $J/setup.log 2>&1 || fail "torch"
  uv pip install -q -r juggling/requirements.txt -e packages/data_verification >> $J/setup.log 2>&1 || fail "requirements"
  bash juggling/get_assets.sh >> $J/setup.log 2>&1 || fail "assets"
  . juggling/env.sh; export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
  python -c "import torch;print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" >> $J/setup.log 2>&1 || fail "torch cuda"
  python -m pytest -q tests/test_juggling_catch.py tests/test_throw_coverage.py tests/test_juggling_relay.py tests/test_juggling_toss.py > $J/tests.log 2>&1 || fail "tests (tests.log)"
  mark "$(tail -1 $J/tests.log)"
  finish setup
fi
cd $REPO && git pull -q --ff-only; . ~/juggling/.venv/bin/activate; . juggling/env.sh
export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
mark "code $(git log --oneline -1)"

if ! done_ gate; then
  mark "gate start: 30 pushed scripted runs (selection seeds), $W processes"
  for k in $(seq 0 14); do
    a=$((20000 + 2 * k)); python -m juggling.relay2_check --seeds $a-$((a + 1)) --gust 0.08 --out v2_gate_part$k.json > $J/gate_part$k.log 2>&1 &
  done
  wait
  python $J/gate_merge.py > $J/gate.log 2>&1 || fail "gate merge (gate.log)"
  reached=$(python -c "import json;print(json.load(open('$R/v2_gate.json'))['summary']['reached'])")
  mark "gate: $reached/30 reached 3 cycles"
  [ "$reached" -ge 28 ] || { mark "GATE_FAILED"; exit 2; }
  finish gate
fi

if ! done_ record; then
  mark "record start: 50 full cycles + 150 catch clips"
  python -m juggling.relay_record --variant relay2 --name v2_catch --episodes 50 --clips 150 --first-seed 6400 --workers $W 2>&1 \
    | grep --line-buffered -v -E "Loading|Map:" > $J/record.log || fail "record (record.log)"
  python -c "import json;i=json.load(open('$HOME/juggling/datasets/v2_catch/meta/info.json'));print('episodes, frames:', i['total_episodes'], i['total_frames'])" >> $J/record.log
  mark "$(tail -1 $J/record.log)"
  python scripts/store.py ingest --dataset ~/juggling/datasets/v2_catch --task juggling_relay_v2 > $J/verify.log 2>&1 || fail "ingest (verify.log)"
  python scripts/store.py verify --store stores/v2_catch --spec my_specs/juggling_relay_v2/throw_coverage.ttl \
    --spec my_specs/juggling_relay_v2/object_pose.ttl --format text --json $R/v2_catch_verify.json >> $J/verify.log 2>&1 \
    && mark "verify: specs met" || mark "verify: NOT met (verify.log), training anyway; to be reported"
  finish record
fi

if ! done_ train; then
  mark "train start: act_v2, 32000 steps, checkpoints every 4000"
  python -m juggling.train --dataset v2_catch --name act_v2 --steps 32000 --save-every 4000 2>&1 | grep --line-buffered -v Loading > $J/train.log \
    || fail "train (train.log)"
  finish train
fi

T=~/juggling/train/act_v2/checkpoints
if ! done_ select; then
  mark "select start: 30 pushed selection runs per checkpoint, 12000-32000"
  for step in 012000 016000 020000 024000 028000 032000; do
    [ -e $R/sel30_v2_${step}_r1.json ] && continue
    python -m juggling.relay_evaluate --variant relay2 --controller act --checkpoint $T/$step/pretrained_model --name sel30_v2_${step}_r1 \
      --seeds selection30 --stop-after 3 --replan 1 --workers 14 > $J/select_$step.log 2>&1 || fail "select $step"
    mark "select $step: $(score sel30_v2_${step}_r1)"
  done
  python - > $J/chosen.txt <<'PY' || fail "choose"
import json, pathlib
R = pathlib.Path.home() / "juggling/results"
rows = [json.loads(p.read_text()) for p in sorted(R.glob("sel30_v2_*_r1.json"))]
best = max(rows, key=lambda s: (s["three_cycles"], s["cycles_mean"], s["name"]))
print(best["name"].split("_")[2])
PY
  mark "chosen checkpoint: $(cat $J/chosen.txt) (most runs reaching 3 cycles, then mean cycles)"
  finish select
fi
best=$(cat $J/chosen.txt); C=$T/$best/pretrained_model

if ! done_ evaluate; then
  mark "evaluate start: $best on 30 pushed + 30 calm, plus script and still cup"
  for g in 0.08 0; do
    for c in act expert still; do
      [ -e $R/v2_${c}_gust$g.json ] && continue
      extra=""; [ $c = act ] && extra="--checkpoint $C --replan 1"
      python -m juggling.relay_evaluate --variant relay2 --controller $c $extra --name v2_${c}_gust$g --gust $g --workers 14 > $J/eval_${c}_$g.log 2>&1 \
        || fail "evaluate $c $g"
      mark "evaluate $c gust $g: $(score v2_${c}_gust$g)"
    done
  done
  python -m juggling.relay_catches v2_act_gust0.08 v2_still_gust0.08 v2_expert_gust0.08 > $R/v2_catches.txt 2>&1 || fail "catches"
  finish evaluate
fi

if ! done_ film; then
  mark "film start"
  V="--views video front top --task relay2 --slow 1 --cycles 3 --replan 1 --seeds 10000 10001"
  [ -e $R/juggling_v2_calm.mp4 ] || python -m juggling.video $V --gust 0 --out juggling_v2_calm.mp4 \
    --panel "Policy, calm ($(score v2_act_gust0))" $C --panel "Script, calm ($(score v2_expert_gust0))" expert > $J/film_calm.log 2>&1 || fail "film calm"
  [ -e $R/juggling_v2_pushes.mp4 ] || python -m juggling.video $V --gust 0.08 --out juggling_v2_pushes.mp4 \
    --panel "Cup held still ($(score v2_still_gust0.08))" still --panel "Policy ($(score v2_act_gust0.08))" $C \
    --panel "Script ($(score v2_expert_gust0.08))" expert > $J/film_pushes.log 2>&1 || fail "film pushes"
  finish film
fi
mark "ALL_DONE"
