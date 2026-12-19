# Round 2 gate again, with the pick-up height rule (code 5e769fd or later): 30 pushed scripted runs, 15 processes.
J=~/jobs; R=~/juggling/results
cd ~/Juggling-Relay-Arm && git pull -q --ff-only && . ~/juggling/.venv/bin/activate && . juggling/env.sh
echo "$(date +%H:%M:%S) r2 gate again with the pick-up height rule, code $(git log --oneline -1 | cut -c1-8)" >> $J/status.txt
for k in $(seq 0 14); do
  a=$((20000 + 2 * k)); python -m juggling.relay2_check --seeds $a-$((a + 1)) --gust 0.08 --out v2b2_gate_part$k.json > $J/r2_gate2_part$k.log 2>&1 &
done
wait
python $J/gate_merge.py v2b2 > $J/r2_gate2.log 2>&1
echo "$(date +%H:%M:%S) r2 gate (pick-up rule): $(python -c "import json;s=json.load(open('$R/v2b2_gate.json'))['summary'];print(s['reached'], '/30 reached 3 cycles; failures', s['failures'], 'rise', round(s['arc']['rise']['median'],3), 'seen out of cup', round(s['visibility']['any_camera_out_of_cup'],4))")" >> $J/status.txt
