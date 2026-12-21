# Status of the relay v2 pipeline on the Brev instance (run from WSL).
timeout 60 ssh -o ConnectTimeout=20 -o BatchMode=yes juggling-v2 '
  echo "== status (UTC)"; tail -n ${1:-8} ~/jobs/status.txt
  echo "== tmux: $(tmux ls 2>&1 | head -1)"
  latest=$(ls -t ~/jobs/*.log 2>/dev/null | head -1); echo "== $latest"; tail -c 600 "$latest" | tr "\r" "\n" | tail -n 4
  echo "== $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | load $(cut -d" " -f1-3 /proc/loadavg) | free $(free -g | awk "/Mem/{print \$7}") GB | disk $(df -h ~ | awk "NR==2{print \$4}")"
' 2>&1 | grep -v "Pseudo-terminal"
