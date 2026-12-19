#!/usr/bin/env bash
# Copy everything relay v2 made on the Brev instance back to ~/juggling (WSL), then check every file's sha256 against the
# instance's. Prints COPY_OK only if all files match.
set -euo pipefail
H=juggling-v2; S="ssh -o BatchMode=yes"
mkdir -p ~/juggling/datasets ~/juggling/train ~/juggling/results ~/juggling/stores ~/juggling/logs/brev_v2
rs() { rsync -a --partial -e "$S" "$@"; }
for d in v2_catch v2b_catch; do rs $H:juggling/datasets/$d ~/juggling/datasets/; rs $H:Juggling-Relay-Arm/stores/$d ~/juggling/stores/; done
for t in act_v2 act_v2b; do rs $H:juggling/train/$t ~/juggling/train/; done
rs $H:jobs/ ~/juggling/logs/brev_v2/
rs --include='v2*' --include='sel30_v2*' --include='juggling_v2*' --exclude='*' $H:juggling/results/ ~/juggling/results/
# The instance's checksums, with its paths rewritten to where the files now are under ~.
$S $H 'cd ~ && { find juggling/datasets/v2_catch juggling/datasets/v2b_catch juggling/train/act_v2 juggling/train/act_v2b Juggling-Relay-Arm/stores/v2_catch Juggling-Relay-Arm/stores/v2b_catch jobs -type f;
  find juggling/results -maxdepth 1 -type f \( -name "v2*" -o -name "sel30_v2*" -o -name "juggling_v2*" \); } | sort | xargs -d "\n" sha256sum' 2>/dev/null \
  | sed -e 's#  Juggling-Relay-Arm/stores/#  juggling/stores/#' -e 's#  jobs/#  juggling/logs/brev_v2/#' > ~/juggling/logs/brev_v2_remote.sha256
n=$(wc -l < ~/juggling/logs/brev_v2_remote.sha256)
cd ~ && sha256sum --quiet -c ~/juggling/logs/brev_v2_remote.sha256 && echo "COPY_OK: $n files match" || { echo "COPY_MISMATCH"; exit 1; }
du -sh ~/juggling/datasets/v2*_catch ~/juggling/train/act_v2* ~/juggling/stores/v2*_catch ~/juggling/logs/brev_v2
