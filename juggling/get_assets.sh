#!/usr/bin/env bash
# Download the robot models (MuJoCo Menagerie, Apache-2.0) at a fixed version.
set -euo pipefail
dir="${MENAGERIE_DIR:-${JUGGLING_HOME:-$HOME/juggling}/mujoco_menagerie}"
commit=c78175e250ba36b0c131b8886bdce64eb77bb22a
[ -d "$dir/.git" ] || git clone -q --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git "$dir"
cd "$dir"
git sparse-checkout set franka_fr3_duo franka_emika_panda
git checkout -q "$commit" 2>/dev/null || { git fetch -q origin "$commit" && git checkout -q "$commit"; }
echo "Robot models ready in $dir"
