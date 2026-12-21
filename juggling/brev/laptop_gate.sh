#!/usr/bin/env bash
# After laptop_rerun.sh: the round 2 gate again (current code, with the pick-up rule), 30 pushed scripted runs, 6 processes at a time.
set -uo pipefail
J=~/juggling/logs/regen_v2b; R=~/juggling/results; REPO="/mnt/c/Users/user/Downloads/2026_Fall/Pysical AI/final/Juggling-Relay-Arm"
until grep -q "ALL_DONE\|FAILED" $J/status.txt 2>/dev/null; do sleep 30; done
grep -q FAILED $J/status.txt && exit 1
cd "$REPO" && . juggling/env.sh
mark() { echo "$(date +%H:%M:%S) $*" | tee -a $J/status.txt; }
[ -e $R/v2b2_gate.json ] && { mark "gate exists, skipped"; exit 0; }
mark "gate start: 15 parts of 2 seeds, 6 at a time"
seq 0 14 | xargs -P 6 -I{} bash -c 'a=$((20000 + 2 * {})); python -m juggling.relay2_check --seeds $a-$((a + 1)) --gust 0.08 --out v2b2_gate_part{}.json > '$J'/gate_part{}.log 2>&1'
python juggling/brev/gate_merge.py v2b2 > $J/gate.log 2>&1 || { mark "FAILED gate merge"; exit 1; }
mark "gate: $(python -c "import json;s=json.load(open('$R/v2b2_gate.json'))['summary'];print(s['reached'], '/30 reached 3 cycles; failures', s['failures'], 'rise', round(s['arc']['rise']['median'],3), 'seen out of cup', round(s['visibility']['any_camera_out_of_cup'],4))")"
mark "GATE_DONE"
