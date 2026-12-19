#!/usr/bin/env bash
# Re-run, on the laptop (20 December 2026), the round 2 evaluation and videos lost with the Brev instance (same commands as juggling/brev/pipeline2.sh).
#   tmux new -d -s regen "bash juggling/brev/laptop_rerun.sh"   (from WSL; the repository path below is the laptop's)
set -uo pipefail
J=~/juggling/logs/regen_v2b; R=~/juggling/results; C=~/juggling/train/act_v2b/checkpoints/016000/pretrained_model; replan=5; W=6
mkdir -p $J
cd "/mnt/c/Users/user/Downloads/2026_Fall/Pysical AI/final/Juggling-Relay-Arm" && . juggling/env.sh
mark() { echo "$(date +%H:%M:%S) $*" | tee -a $J/status.txt; }
fail() { mark "FAILED: $*"; exit 1; }
score() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}, mean {s['cycles_mean']} cycles, {s['failures']}, {s['seconds']} s\")"; }
short() { python -c "import json;s=json.load(open('$R/$1.json'));print(f\"{s['three_cycles']}/{s['episodes']}\")"; }
mark "start, code $(git log --oneline -1 | cut -c1-60), $W workers"
for g in 0.08 0; do
  for c in act expert still; do
    [ -e $R/v2b_${c}_gust$g.json ] && continue
    extra=""; [ $c = act ] && extra="--checkpoint $C --replan $replan"
    python -m juggling.relay_evaluate --variant relay2 --controller $c $extra --name v2b_${c}_gust$g --gust $g --workers $W > $J/eval_${c}_$g.log 2>&1 \
      || fail "evaluate $c $g"
    mark "evaluate $c gust $g: $(score v2b_${c}_gust$g)"
  done
done
python -m juggling.relay_catches v2b_act_gust0.08 v2b_still_gust0.08 v2b_expert_gust0.08 > $R/v2b_catches.txt 2>&1 || fail "catches"
mark "catches written"
V="--views video front top --task relay2 --slow 1 --cycles 3 --replan $replan --seeds 10000 10001"
[ -e $R/juggling_v2b_calm.mp4 ] || python -m juggling.video $V --gust 0 --out juggling_v2b_calm.mp4 \
  --panel "Policy, calm ($(short v2b_act_gust0))" $C --panel "Script, calm ($(short v2b_expert_gust0))" expert > $J/film_calm.log 2>&1 || fail "film calm"
mark "film calm done"
[ -e $R/juggling_v2b_pushes.mp4 ] || python -m juggling.video $V --gust 0.08 --out juggling_v2b_pushes.mp4 \
  --panel "Cup held still ($(short v2b_still_gust0.08))" still --panel "Policy ($(short v2b_act_gust0.08))" $C \
  --panel "Script ($(short v2b_expert_gust0.08))" expert > $J/film_pushes.log 2>&1 || fail "film pushes"
mark "film pushes done"
mark "ALL_DONE"
