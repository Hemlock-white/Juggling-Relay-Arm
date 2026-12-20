#!/usr/bin/env bash
# Relay v3 instance setup: clone, venv, install, assets, tests.  tmux new -d -s setup 'bash setup_v3.sh'
# (copy this file to the instance first; the public fork is cloned without a token).
set -uo pipefail
J=~/jobs; REPO=~/Juggling-Relay-Arm; BRANCH=${BRANCH:-stage3-relay-v3}
mkdir -p $J ~/juggling/results ~/juggling/logs
mark() { echo "$(date +%H:%M:%S) $*" | tee -a $J/status.txt; }
fail() { mark "FAILED: $*"; exit 1; }
mark "setup start"
{ [ -d $REPO ] || git clone -q --branch $BRANCH https://github.com/Hemlock-white/Juggling-Relay-Arm.git $REPO; } || fail "clone"
cd $REPO && git pull -q --ff-only && git log --oneline -1 > $J/setup.log 2>&1 || fail "git pull"
[ -d ~/juggling/.venv ] || uv venv -q -p 3.11 ~/juggling/.venv >> $J/setup.log 2>&1 || fail "venv"
. ~/juggling/.venv/bin/activate
uv pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128 >> $J/setup.log 2>&1 || fail "torch"
uv pip install -q -r juggling/requirements.txt -e packages/data_verification >> $J/setup.log 2>&1 || fail "requirements"
bash juggling/get_assets.sh >> $J/setup.log 2>&1 || fail "assets"
. juggling/env.sh; export PYTHONPATH="$PWD:$PWD/packages/data_verification/src"
python -c "import torch;print('cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))" >> $J/setup.log 2>&1 || fail "torch cuda"
python -m pytest -q tests/test_juggling_relay.py tests/test_juggling_toss.py > $J/tests.log 2>&1 || fail "tests (tests.log)"
mark "tests: $(tail -1 $J/tests.log)"
mark "SETUP_DONE"
