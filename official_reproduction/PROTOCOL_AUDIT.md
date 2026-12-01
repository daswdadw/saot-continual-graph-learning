# Protocol audit before reporting numbers

## Common protocol

- Four datasets: CoraFull-CL (70 classes/35 tasks), Arxiv-CL (40/20), Reddit-CL (40/20), Products-CL (46/23 after the paper's class filtering).
- Two disjoint classes per task; no inter-task edges for the main task sequence.
- Class-IL and Task-IL are separate evaluation modes.
- Five independent seeds are required for Tables 2 and 3. The paper uses AP and signed AF from the final accuracy matrix.
- Test labels may be used only for final scoring. They must not select probe epochs, hyperparameters, replay nodes, or checkpoints.

## SAOT-specific checks

The paper defines

`L_total = L_mat + alpha * L_str + beta * L_skd`.

The upstream source provides:

- two encoders and feature/edge augmentations;
- a sampled fused-Gromov/feature transport plan;
- representation-space transport plan;
- plan alignment and structural calibration losses;
- previous-task plan distillation;
- class-balanced subgraph replay.

Before accepting a run, inspect the logged loss terms and confirm that changing `alpha`, `beta`, `sigma`, or the distillation flag changes only the intended term. Record the sampled node budget and replay budget.

## Leakage issue in the upstream evaluator

The released SAOT `evaluate.py` constructs `eval_ids = validation_ids + test_ids` and passes those labels to `LogReg_fit.fit`. Its early stopping therefore observes test labels. Keep the original code for provenance, but add a separately named evaluator that:

1. fits the probe using training nodes only;
2. selects probe stopping/weights using validation nodes only;
3. evaluates the final frozen probe once on test nodes;
4. writes `performance_matrix.csv` and the probe seed/configuration.

Until this is done, upstream evaluator numbers are compatibility evidence, not final paper results.

The package now contains a clean validation-only helper (`adapters/probe_protocol.py`), an evaluator for original checkpoints (`adapters/evaluate_saot_clean.py`), and a common clean evaluator for the new adapters. These are prepared source files, not yet runtime-verified on AutoDL.

## Algorithm and configuration differences requiring disclosure

- The author code uses semi-relaxed FGW, while the supplied paper writes transport constraints with both marginals. The new adapter preserves the upstream loss module; this difference remains unresolved.
- The paper gives a learning-rate search range but does not release a complete chosen per-method/per-dataset hyperparameter table. The queue uses declared reference learning rates; it has no author-matched validation search. Its numbers must be labelled adapted fixed-configuration runs until tuning is performed.
- The queue uses explicit method-specific training epochs. Some originals use validation early stopping or different task histories. Epoch count alone does not make their protocols equivalent.
- The TACO adapter invokes the official coarsener and GCN but changes the released temporal-data protocol to disjoint class tasks and aggregates training labels only.
- The PUMA adapter preserves official condensation, edge-free classifier, and pseudo-label mechanism, but trains pseudo labels task by task rather than duplicating the original full preliminary memory pass.
- GCN-Clu uses unsupervised KMeans cluster IDs, avoiding the original static demo's label-based cluster matching. This is a disclosed SSL adaptation.
- The SAOT adapter normalizes encoder inputs consistently, matches teacher/student sample IDs, adds replay after each task, and uses the graph-structure branch at sigma=0.5. These changes differ from the released default script and are logged.
- Full-graph large-dataset memory use has not been measured; an AutoDL failure must remain an unfinished job. Do not reduce data or silently sample to fill a result cell.

## Baseline identity

- ER-GNN, TWP, CaT and PUMA must retain their method-specific memory/objective logic. A generic supervised GCN or reservoir replay is not an equivalent replacement.
- TACO's released data pipeline is for Kindle/DBLP/ACM. Porting it to CoraFull-CL is an adaptation and must be labelled as such.
- TRACE's public release is a toy task-IL implementation. A toy run is not the paper's full TRACE baseline.
- GAE, DGI, G-BT, and SS-GCN are static objective sources; continual adapters must preserve the source objective and separately document task-loop changes.
- RieGrace has no verified public code link in the checked author/public search. Do not invent one.

## Completion rule

The paper is complete only when every row in `PAPER_EXPERIMENT_MATRIX.csv` has verified raw outputs, or an explicit external blocker is documented. The archive prepared here deliberately does not set a completion flag.
