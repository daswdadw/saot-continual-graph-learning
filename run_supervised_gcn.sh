#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
mkdir -p logs/gcn_formal
exec 9> logs/gcn_formal/run.lock
if ! flock -n 9; then
  echo "Another GCN job is running; exiting."
  exit 1
fi
python - <<'PY'
import torch
from pathlib import Path
assert torch.cuda.is_available(), "CUDA is required"
assert Path("data/raw/CoraFull/cora.npz").is_file()
for seed in range(42,47):
    assert Path(f"data/task_splits/corafull_seed{seed}.json").is_file(), seed
    for scenario in ("class-il","task-il"):
        p=Path(f"results/formal_gcn/gcn/CoraFull-CL/{scenario}/seed_{seed}")
        assert not p.exists(), f"Existing output must be reviewed before rerunning: {p}"
print("PREFLIGHT_OK", torch.__version__, torch.cuda.get_device_name(0), flush=True)
PY
for scenario in class-il task-il; do
  for seed in 42 43 44 45 46; do
    echo "START $scenario $seed $(date -Is)"
    python -u experiments/train_supervised_gcn.py \
      --scenario "$scenario" --seed "$seed" --epochs 100 \
      --hidden-dim 512 --learning-rate 0.001 --weight-decay 0 \
      --dropout 0 --device cuda --output-root results/formal_gcn
    echo "END $scenario $seed $(date -Is)"
  done
done
python -u experiments/summarize_supervised_gcn.py
echo "ALL_GCN_RUNS_COMPLETED $(date -Is)"

