# Source this in WSL or Linux before running anything: . juggling/env.sh
export JUGGLING_HOME="${JUGGLING_HOME:-$HOME/juggling}"
. "$JUGGLING_HOME/.venv/bin/activate"
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export MUJOCO_GL=egl HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}" TOKENIZERS_PARALLELISM=false
if grep -qi microsoft /proc/version; then  # WSL: draw on the NVIDIA GPU instead of the CPU
  export GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
fi
