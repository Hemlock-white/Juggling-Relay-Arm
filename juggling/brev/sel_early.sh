#!/usr/bin/env bash
# Choose among early act_v2 checkpoints while training goes on (CPUs are free). The pipeline skips any checkpoint whose
# result exists, so this only starts a checkpoint while at least 5,000 training steps are left (about 13 minutes),
# leaving the rest to the pipeline.
set -uo pipefail
J=~/jobs; R=~/juggling/results; T=~/juggling/train/act_v2/checkpoints
cd ~/Juggling-Relay-Arm && . ~/juggling/.venv/bin/activate && . juggling/env.sh
mark() { echo "$(date +%H:%M:%S) $*" | tee -a $J/status.txt; }
step_now() { grep -o '"step": [0-9]*' $J/train.log | tail -1 | grep -o '[0-9]*$'; }
for step in 012000 016000 020000 024000; do
  until [ -e $T/$step/pretrained_model/model.safetensors ] && [ "$(step_now)" -ge $((10#$step + 500)) ]; do sleep 30; done
  if [ -e $J/done_train ] || [ "$(step_now)" -gt 27000 ]; then mark "early select: stopping before $step (left to the pipeline)"; exit 0; fi
  [ -e $R/sel30_v2_${step}_r1.json ] && continue
  python -m juggling.relay_evaluate --variant relay2 --controller act --checkpoint $T/$step/pretrained_model --name sel30_v2_${step}_r1 \
    --seeds selection30 --stop-after 3 --replan 1 --workers 10 > $J/select_$step.log 2>&1 || { mark "early select $step FAILED"; exit 1; }
  mark "select $step: $(python -c "import json;s=json.load(open('$R/sel30_v2_${step}_r1.json'));print(f\"{s['three_cycles']}/{s['episodes']}, mean {s['cycles_mean']} cycles, {s['seconds']} s\")") (early)"
done
