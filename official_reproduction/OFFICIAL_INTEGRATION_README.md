# SAOT official integration package

This package was assembled from public upstream repositories on 2026-11-22. It is designed for upload to AutoDL and keeps official source snapshots separate from adapters and clean evaluation utilities.

## Included

- `SAOT/`: source repository matching the paper title, author identity, and README entry points.
- `CGLB/`: continual graph benchmark implementation containing TWP, ER-GNN, and joint training baselines.
- `CaT-CGL/`, `PUMA/`, `TACO/`, `TRACE/`: official method repositories.
- `SS-GCNs/`: author implementation of the clustering, partitioning, and completion self-supervision objectives.
- `gae/`, `DGI/`, `graph-barlow-twins/`: original static objective implementations.
- `TWP/`: original TWP source snapshot.
- `adapters/`: shared task preparation, validation-only probe selection, metrics, provenance, and compatibility inventory.
- `sources.lock.json`: repository URLs, commit/archive SHA-1 comments, archive hashes, license notes, and unresolved-source status.
- `PAPER_EXPERIMENT_MATRIX.csv`: every table/figure cell required by the paper.
- `PROTOCOL_AUDIT.md`: leakage and comparability checks.
- `AUTODL_OFFICIAL_COMMANDS.md`: copyable AutoDL commands.

## What is deliberately not claimed

The archive is a verified source-and-adapter package, not a completed numerical reproduction. Training and compatibility tests were not run on the Windows workstation. RieGrace has no verified public author implementation in the documented search. TRACE's public repository explicitly describes itself as a toy task-IL example. TACO's public data are Kindle/DBLP/ACM. These facts are recorded instead of hidden.

## AutoDL first action

```bash
cd /root/saot-continual-graph-learning/official_reproduction
python adapters/inspect_autodl.py --root . --output runtime_logs
python -m unittest discover -s adapters -p 'test_*.py' -v
```

The second command is the required adapter regression gate. It must be run on AutoDL because the user requested no local tests. The inventory command is read-only except for its runtime log.

After the gate passes, use `AUTODL_OFFICIAL_COMMANDS.md` and proceed one method/environment at a time. Do not launch the full five-seed matrix before the single-seed CoraFull protocol audit has passed.
