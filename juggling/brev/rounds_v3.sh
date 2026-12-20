#!/usr/bin/env bash
# Relay v3 rounds on one instance, two at a time (every round on the same machine, so the same renderer):
#   round 0 (catch practice) and round 2 (+ speed limits + bigger throw) start together;
#   round 1 (+ speed limits) follows round 0;
#   round 3 follows round 2: with the bigger throw (v3r3) if round 2's policy finished at least 20 of 30 pushed
#   evaluation runs, otherwise without it (v3r3b).
#   tmux new -d -s rounds 'bash ~/Juggling-Relay-Arm/juggling/brev/rounds_v3.sh'
set -uo pipefail
D="$(dirname "$(readlink -f "$0")")"; J=~/jobs; R=~/juggling/results; BAR=20
mkdir -p $J
mark() { echo "$(date +%H:%M:%S) rounds $*" | tee -a $J/status.txt; }
mark "start"
( bash $D/pipeline_v3.sh v3r0 relay; bash $D/pipeline_v3.sh v3r1 v3r1 ) & first=$!
(
  bash $D/pipeline_v3.sh v3r2 v3r2 || { mark "round 2 stopped; round 3 not started"; exit 1; }
  n=$(python3 -c "import json;print(json.load(open('$R/v3r2_act_gust0.08.json'))['three_cycles'])")
  if [ "$n" -ge $BAR ]; then
    mark "round 2: $n/30 pushed runs reached 3 cycles (bar $BAR): round 3 keeps the bigger throw"
    bash $D/pipeline_v3.sh v3r3 v3r3
  else
    mark "round 2: $n/30 pushed runs reached 3 cycles (bar $BAR): round 3 without the bigger throw"
    bash $D/pipeline_v3.sh v3r3b v3r3b
  fi
) & second=$!
wait $first $second
mark "ALL_ROUNDS_DONE"
