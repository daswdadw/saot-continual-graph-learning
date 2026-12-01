# Experiment Status

All training, testing, aggregation, and plotting described here were executed on AutoDL. No local training or testing was used.

## Completed

- SAOT formal runs: CoraFull-CL class-IL and task-IL, seeds 42--46.
- Real GAE baseline: class-IL and task-IL, seeds 42--46.
- Real Replay baseline: class-IL and task-IL, seeds 42--46.
- Cross-task distillation ablation: class-IL, seeds 42--44 (reduced settings; interpret as ablation evidence).
- GCN smoke/reference runs: class-IL and task-IL, seeds 42--46; these validate the supervised pipeline and are explicitly excluded from paper-level comparison.
- Aggregate CSV tables and figures generated under `results/tables/` and `results/figures/`.

## Scope limitation

Domain-IL is omitted because the supplied CoraFull-CL data does not define a valid domain split. Reporting a domain-IL score would be methodologically unsupported.

## Remaining project work

1. Interpret the AutoDL results and discuss limitations.
2. Insert the generated tables/figures into the English report and slides.
3. Record the exact AutoDL environment, commands, and runtime in the reproducibility appendix.
