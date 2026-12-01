# Official Source and Reproduction Matrix

Retrieved: 2026-11-22 (Asia/Shanghai)

This directory contains upstream source snapshots. Upstream code is preserved as retrieved; it is not silently rewritten into a SAOT-compatible implementation.

| Paper method | Upstream source | Evidence | Source state | SAOT experiment state |
|---|---|---|---|---|
| SAOT | `rigmor2002/SAOT` | Repository README has the exact SAOT title; commit author is `Zhangyuting`, matching first author Yuting Zhang | Downloaded at `f40ec060be7b7bda0c01b979b698bb9068a51dbc` | Official source available. Its entry points are `SAOT/train_ot.py` and `SAOT/evaluate.py`. It needs AutoDL dependency/API validation and a protocol patch before any paper claim. |
| TWP | `hhliu79/TWP` | README cites AAAI 2021 TWP and lists Corafull experiments | Downloaded from official codeload archive; archive hash is recorded in `sources.lock.json` | Original code uses DGL 0.4 and its own Corafull split. CGLB also contains a DGL port. Requires separate environment and split audit. |
| ER-GNN | `QueuQ/CGLB` | CGLB README describes the official benchmark and includes `NCGL/Baselines/ergnn_model.py` | Downloaded at `0c72c93c0a9db777c43a13870392733c6c2a48f5` | Benchmark implementation available. It is the CGLB implementation, not an author repository. Run with CGLB's task construction and record deviations. |
| CaT | `superallen13/CaT-CGL` | README says official ICDM 2023 repository and credits CGLB | Downloaded at `43d6fcfd7b1754fe53b9f911492d7cb0c113a2eb` | Official source available. `scripts/table2.sh` targets the authors' data layout; dataset preparation and PyG version isolation are required. |
| TACO | `hanxiaoxue114/TACO` | README names the NeurIPS 2024 paper and author repository | Downloaded at `558333640d9ed47bbaa282c1332ec8cfda0c2a6a` | Official source available, but its released experiments use Kindle/DBLP/ACM. It is not a drop-in implementation for CoraFull-CL/Arxiv-CL/Reddit-CL/Products-CL. |
| PUMA | `superallen13/PUMA` | README identifies the official PUMA extension of CaT and provides `scripts/table2.sh` | Downloaded at `9e4e87f53db0da6aacad4a0a9d08f1c2970413d0` | Official source available. It uses the CGLB/PyG data stream and needs isolated dependencies and data conversion. |
| TRACE | `HXFlowerSea/TRACE` | README names the KDD 2025 paper and author source | Downloaded at `0996802fc3228d8c4a45a848afad50522adbbc2d` | Official repository explicitly calls itself a toy task-IL example with slight improvements. Do not report it as full class-IL reproduction without extending and auditing it. |
| GAE | `tkipf/gae` | README is the authors' Graph Auto-Encoders implementation | Downloaded from official codeload archive; archive hash is recorded | Original TensorFlow 1 / Python 2 static link-prediction code. It must be adapted as a representation-learning baseline; it is not a continual-learning runner. |
| DGI | `PetarV-/DGI` | README names the original DGI ICLR 2019 implementation and MIT license | Downloaded from official codeload archive; archive hash is recorded | Original PyTorch static Cora example. Continual task loop, evaluation protocol, and dataset adapters are required. |
| G-BT | `pbielak/graph-barlow-twins` | README/source is the official Graph Barlow Twins implementation | Downloaded from official codeload archive; archive hash is recorded | Static graph representation-learning code. It can supply the paper's `w/o Optimal Transport` objective, but it is not itself a CGL continual runner. |
| GCN-Clu/Par/Comp | `Shen-Lab/SS-GCNs` | ICML publisher points to this author repository; README explicitly documents clustering, partitioning, and completion tasks | Downloaded at `92ad18ebb24621b23cfb8bdad41a504e40830693` | Official self-supervision objectives available. Released code targets Cora/Citeseer/Pubmed static classification, not SAOT's four continual datasets. |
| RieGrace | No public author repository located | Paper/arXiv/AAAI pages and author GitHub pages were checked; no code link was found | Not downloaded | Must be marked `official_code_unavailable_after_search` unless the authors provide a link. Do not substitute a generic hyperbolic GNN. |

## Important source-level findings

1. SAOT's released `evaluate.py` concatenates validation and test nodes for linear-probe fitting. That is not a clean test-only protocol. Keep the upstream file unchanged and add a separately named validation-only evaluator before reporting results.
2. The SAOT source uses old DGL/PyG APIs and imports `torch_geometric`, `torch_scatter`, `torch_sparse`, `POT`, and a vendored `geomloss`. A current AutoDL PyTorch image cannot be assumed compatible with the original versions.
3. TRACE's own README limits the public release to a toy task-IL example. A successful run of `run_taskCL.py` alone does not fill the paper's TRACE cells.
4. TACO's checked-in `src/train.py` contains Python-incompatible `else if` branches and its released datasets differ from the SAOT benchmark. It requires an explicit port/adaptation record.
5. CGLB is licensed under CC BY-NC 4.0. Preserve the license and attribution when uploading or redistributing this package.

## Status vocabulary

- `official_source_downloaded`: upstream source is locally present and version recorded.
- `needs_environment_port`: source imports or APIs require an isolated AutoDL environment.
- `needs_protocol_adapter`: source does not natively implement the SAOT continual task/evaluation protocol.
- `official_code_unavailable_after_search`: public author-code search did not find a verified implementation.
- `verified_result`: reserved for an AutoDL run whose raw matrix, split hash, configuration, and leakage checks have passed. No source in this package is labelled `verified_result`.

## Unified adapters prepared

The adapters directory now contains experiment_queue.py, shared task data, clean probes, SAOT losses/ablations, CGLB TWP/ER-GNN, CaT/PUMA, adapted TACO/TRACE, GAE/DGI/G-BT/SS-GCN and Full Joint. These are prepared files, not runtime-verified implementations. START_AUTODL.md is the current command sequence. Original-source limitations listed above remain applicable.

