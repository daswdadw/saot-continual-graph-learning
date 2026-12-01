# Adapter plan for the SAOT paper matrix

The upstream repositories are preserved in their own directories. The adapter layer must be a separate AutoDL project so that source changes, task conversion, and evaluation changes are independently reviewable.

## Shared data interface

Create one manifest for each dataset and seed:

```text
dataset, seed, source hash, task order, classes per task,
task graph file, global node IDs, train IDs, validation IDs, test IDs,
inter-task-edge policy, feature dimension, class count
```

The shared runner must expose `load_task(dataset, seed, task_id) -> graph`, with labels available only to the supervised methods and to train/validation/test evaluators at their permitted stage.

## Method adapters

### SAOT

Use `SAOT/SAOT/train_ot.py` and `SAOT/SAOT/evaluate.py` as the upstream reference. The adapter must:

- pass the same split manifest to training and evaluation;
- expose `sigma`, `alpha`, and `beta` explicitly;
- retain the two augmented encoders and sampled transport plans;
- save loss terms (`L_mat`, `L_str`, `L_skd`) separately;
- fit linear probes on training nodes, select on validation nodes, then score test nodes once;
- write one lower-triangular accuracy matrix per seed.

The official source currently defaults to `sigma=1.0`; the paper's fused graph/feature objective requires a separate run manifest for the structure-aware branch. Do not silently report the default branch as the full paper setting.

### CGLB TWP / ER-GNN / Joint

Use the CGLB `NCGL` pipeline and its `data/no_inter_tsk_edge` task files. Keep method-specific classes and replay samplers. Convert CGLB's serialized matrix to the common CSV format and recompute signed AF using the SAOT definition.

### CaT / PUMA

Use each official repository's `scripts/table2.sh` as the parameter source. Their data streams use PyG `Data` objects and pseudo/condensed memory. Write a CoraFull/Arxiv/Reddit/Products converter that preserves `train_mask` and does not add validation/test nodes to the memory bank. Keep the original budget units in the manifest.

### TACO

The upstream released data are Kindle/DBLP/ACM. First reproduce its own data pipeline in its isolated environment. A port to SAOT datasets is a new adapter and must be labelled `adapted_taco`, with the original and converted task statistics side by side.

### TRACE

The public source says it is a toy task-IL example. Treat `run_taskCL.py` as a source probe only. A full adapter needs class-IL evaluation, all four datasets, five seeds, and the common test-only protocol.

### GAE / DGI / G-BT / SS-GCN

These are static objective sources. Preserve their original loss modules and write continual wrappers around them. The wrapper must log the exact objective name, augmentation, task loop, probe mode, and any replay. Their original Cora demos are not cells in the SAOT tables.

### RieGrace

The public paper and author pages were checked without finding a verified code repository. Keep this cell as `blocked_official_code_unavailable` until an author source is supplied. Do not replace it with a generic hyperbolic model.

## Acceptance gates

For every cell in `PAPER_EXPERIMENT_MATRIX.csv`:

1. source/adapter identity and commit or archive hash are recorded;
2. split manifest hash matches every seed output;
3. raw matrix is finite on the observed lower triangle;
4. test labels are absent from training, memory selection, tuning, and early stopping;
5. AP and signed AF are recomputed independently;
6. five seeds are present for Tables 2/3/4;
7. deviations and unavailable cells are listed in `coverage.json`.
