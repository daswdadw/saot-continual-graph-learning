# AutoDL: one package, one complete execution path

Prepared 2026-11-22. All code execution, tests and training below run on AutoDL. No local tests or training were performed. Do not use the previous `full-saot-autodl-suite.zip` queue for official-method comparisons.

## Coverage

The queue includes 14 available methods: Full Joint reference, TWP and ER-GNN CGLB implementations, CaT, adapted TACO, PUMA, GAE port, official DGI, G-BT, GCN-Clu/Par/Comp objectives, adapted TRACE, and SAOT based on author modules. Both class-IL and task-IL, four public datasets, five seeds, four CoraFull ablations, paper alpha/beta grids, paper buffer grids, heatmaps, AP/AF summaries and runtime plots are wired.

RieGrace remains explicitly absent because no public author source was located. Exact author split files and several method-specific SAOT configurations are not published in the checked sources. The package records these limitations in `coverage.json`; no available method is replaced with a renamed surrogate. These are adapted fixed-configuration runs, with unresolved differences listed in `PROTOCOL_AUDIT.md`. No matched author hyperparameter search has been completed.

## 1. Upload and unpack

Upload `saot-official-autodl-pack.zip` to `/root/saot-continual-graph-learning` using JupyterLab upload.

```bash
cd /root/saot-continual-graph-learning
unzip -q saot-official-autodl-pack.zip -d official_reproduction
cd official_reproduction
mkdir -p runtime_logs logs
python -V
nvidia-smi
```

Use this separate directory. Preserve existing results. If `official_reproduction` already contains an older package, unpack into a new directory instead of merging different adapter versions.

## 2. Install matching dependencies

Use the existing CUDA-enabled PyTorch environment. The installer preserves its torch version and uses official wheel indexes.

```bash
cd /root/saot-continual-graph-learning/official_reproduction
set -o pipefail
python adapters/install_dependencies.py 2>&1 | tee logs/install.log
```

If it reports that no matching DGL CUDA wheel exists, follow `BUILD_DGL.md` on AutoDL. Do not continue after an installation error. Older DGL wheels are often easier to install on L40S/A100/RTX 4090; Blackwell may need a source build.

Graph partitioning requires the system METIS library. If not already installed:

```bash
apt-get update
apt-get install -y libmetis-dev cmake build-essential
```

## 3. Mandatory AutoDL gates

```bash
cd /root/saot-continual-graph-learning/official_reproduction
set -o pipefail
python adapters/acceptance.py 2>&1 | tee logs/acceptance.log
python adapters/pilot.py 2>&1 | tee logs/pilot.log
```

Required success messages: `AUTODL_OFFICIAL_ACCEPTANCE_OK` and `AUTODL_OFFICIAL_PILOTS_OK`. The first checks syntax, dependencies, CUDA operators, split conversion and test-label isolation in the probe. The second executes two-task training/evaluation for every available method, all SAOT ablations, and zero-memory SAOT. They prove integration execution, not paper accuracy.

## 4. Prepare all public benchmark data

```bash
python adapters/experiment_queue.py prepare \
  --datasets corafull arxiv reddit products \
  --seeds 42 43 44 45 46 \
  2>&1 | tee logs/prepare.log
```

OGB downloads may ask for confirmation. Reddit and Products require substantial disk space and CPU RAM. Raw data are shared; task files include task-local sparse graphs. The task order is ascending retained classes and stays fixed across seeds; seeds vary the 60/20/20 split. Exact author node IDs were unavailable, and the deviation is written to each data manifest.

## 5. Single real-data SAOT audit before scaling

```bash
python adapters/experiment_queue.py manifest --datasets corafull --methods saot --seeds 42 --group main
python adapters/experiment_queue.py run --datasets corafull --methods saot --seeds 42 --group main \
  2>&1 | tee logs/corafull_saot_seed42.log
```

This executes both scenarios. Review `official_results/saot_corafull_*/metrics.json` and `stdout.log`; verify finite losses, 35 checkpoints, a full lower-triangular matrix, and the recorded split/probe policy. A large score gap must be investigated before renting enough time for the full matrix. Official-source adapters have not yet been numerically validated on this AutoDL instance.

## 6. Generate and launch the entire available matrix

```bash
python adapters/experiment_queue.py manifest 2>&1 | tee logs/manifest.log
cat official_manifests/scope.json
nohup python -u adapters/experiment_queue.py run > logs/all_experiments.log 2>&1 &
echo "QUEUE_PID=$!"
```

There are hundreds of jobs and no validated runtime estimate. Full-graph TWP, TACO, Joint and dense-neighborhood SSL may be memory/time intensive on Reddit/Products. The queue stops on failure and preserves logs. A failure is not treated as a completed cell.

```bash
tail -f logs/all_experiments.log
```

Ctrl+C leaves the background queue running. Per-job logs are under `official_results/JOB_ID/stdout.log`.

## 7. Resume and failures

```bash
python adapters/experiment_queue.py status
```

Completed jobs with matching source/data/config hashes are skipped. Partial jobs are deliberately not overwritten. After fixing an error, archive only that partial output directory using `mv official_results/EXACT_JOB_ID official_results/EXACT_JOB_ID_failed_backup`, rerun acceptance/pilots if code changed, and restart the queue. Full task-level recovery is not implemented in these new upstream adapters; a partial method job restarts from task 0.

## 8. Final verification, summaries and download

```bash
python adapters/experiment_queue.py summarize 2>&1 | tee logs/summary.log
cat official_results/coverage.json
tar -czf saot_official_results_and_logs.tar.gz \
  official_results official_manifests runtime_logs logs sources.lock.json \
  OFFICIAL_SOURCE_MATRIX.md PROTOCOL_AUDIT.md EXPERIMENT_GRID.json
```

Download `saot_official_results_and_logs.tar.gz` through JupyterLab. It includes checkpoints and can be large; exclude `official_results/*/task*.pt` if only lightweight matrices/logs are needed.

Outputs:

```text
official_results/runs.csv
official_results/summary.csv
official_results/figures/
official_results/coverage.json
official_results/JOB_ID/{run.json,split_manifest.json,performance_matrix.csv,metrics.json,timing.json,stdout.log,task*.pt}
```

`all_available_adapter_jobs_complete=true` means every selected implemented job has validated output. `whole_paper_complete` remains false while RieGrace and exact author-protocol verification are outstanding. Do not report this package as an exact numerical reproduction of all published tables.
