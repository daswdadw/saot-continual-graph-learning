# Formal supervised GCN AutoDL run

Upload the `experiments` folder from this package into `/root/saot-continual-graph-learning/experiments/` on AutoDL. Run all training and validation on AutoDL.

Protocol: two-layer GCN, current-task supervised cross entropy, no replay, no OT, no distillation. Class-IL masks predictions to classes seen so far; task-IL masks predictions to the current task classes. AP is final mean task accuracy. AF is mean(final accuracy minus diagonal accuracy) over old tasks; higher is better.

## Upload

After uploading `train_supervised_gcn.py`, also upload these helper files if present:

```text
experiments/check_supervised_gcn.py
experiments/summarize_supervised_gcn.py
run_supervised_gcn.sh
```

## Preflight

```bash
cd /root/saot-continual-graph-learning
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
test -f data/raw/CoraFull/cora.npz
for seed in 42 43 44 45 46; do test -f data/task_splits/corafull_seed${seed}.json; done
```

## Smoke tests

```bash
python experiments/check_supervised_gcn.py
python experiments/train_supervised_gcn.py --scenario class-il --smoke-test --epochs 3 --device cuda --output-root results/gcn_smoke_supervised
python experiments/train_supervised_gcn.py --scenario task-il --smoke-test --epochs 3 --device cuda --output-root results/gcn_smoke_supervised
python experiments/train_supervised_gcn.py --scenario class-il --seed 42 --epochs 1 --max-tasks 2 --device cuda --output-root results/gcn_partial_smoke
```

## Formal runs

```bash
cd /root/saot-continual-graph-learning
mkdir -p logs/gcn_formal
nohup bash run_supervised_gcn.sh > logs/gcn_formal/all.log 2>&1 &
echo $!
```

## Monitor and verify

```bash
tail -f /root/saot-continual-graph-learning/logs/gcn_formal/all.log
find /root/saot-continual-graph-learning/results/formal_gcn/gcn/CoraFull-CL -name metrics.json | sort
```

Expected formal output:

```text
results/formal_gcn/gcn/CoraFull-CL/{class-il,task-il}/seed_{42..46}/
```

Each seed must contain `metrics.json`, `performance_matrix.csv`, `losses.csv`, `config.json`, `checkpoint.pt`, and `provenance.json`. Do not include smoke or partial runs in the formal table.

The runner verifies every evaluated matrix cell, recomputes AP/AF, checks all 3500 loss records for each run, and generates `results/tables/gcn_formal_summary.csv` and `results/tables/comparison_with_supervised_gcn_summary.csv`. Plot output is `results/figures/formal_gcn_comparison/`. Unevaluated upper-triangle cells are NaN intentionally. The direct supervised-head evaluation must be distinguished from the frozen-encoder probe in the paper discussion. Existing Replay runs also need a separate label: their saved implementation uses a supervised encoder and evaluates with a probe; this addition does not audit or correct their label usage.

These scripts were prepared without running local training or tests, as requested. They still require the AutoDL checks above. The fixed GCN settings are a prespecified supervised reference, not the result of a validated hyperparameter search.
