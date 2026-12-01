"""Supervised sequential GCN baseline for CoraFull-CL.

This baseline intentionally uses only the current task's labels and a
supervised cross-entropy objective. It does not use SAOT transport alignment,
structural distillation, or replay. The model is evaluated after every task on
all previously seen tasks under class-IL and task-IL.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import hashlib
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import average_forgetting, average_performance
from experiments.real_baseline_utils import load_corafull_tasks


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized_sparse_adjacency(edge_index: Tensor, n: int, device: torch.device) -> Tensor:
    """Build D^{-1/2}(A+I)D^{-1/2} as a coalesced sparse tensor."""
    if edge_index.numel() == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long, device=device)
    loops = torch.arange(n, dtype=torch.long, device=device).repeat(2, 1)
    edge = torch.cat((edge_index.to(device), edge_index.flip(0).to(device), loops), dim=1)
    edge = torch.unique(edge, dim=1)
    row, col = edge[0], edge[1]
    degree = torch.bincount(row, minlength=n).float().clamp_min(1.0)
    value = degree[row].rsqrt() * degree[col].rsqrt()
    return torch.sparse_coo_tensor(edge, value, (n, n), device=device).coalesce()


class SupervisedGCN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, 128)
        self.head = nn.Linear(128, num_classes)
        self.dropout = float(dropout)

    def forward(self, x: Tensor, edge_index: Tensor) -> Tensor:
        a = normalized_sparse_adjacency(edge_index, x.shape[0], x.device)
        h = torch.relu(torch.sparse.mm(a, self.lin1(x)))
        h = torch.dropout(h, p=self.dropout, train=self.training)
        h = torch.sparse.mm(a, self.lin2(h))
        h = torch.dropout(h, p=self.dropout, train=self.training)
        return self.head(h)


def restricted_logits(logits: Tensor, classes: Tensor) -> Tensor:
    """Keep global class IDs while excluding unavailable prediction classes."""
    result = torch.full_like(logits, -torch.inf)
    result[:, classes] = logits[:, classes]
    return result


def tensor_task(task: dict) -> dict:
    result = dict(task)
    for name, dtype in (("x", torch.float32), ("y", torch.long),
                        ("classes", torch.long), ("edge_index", torch.long),
                        ("train_mask", torch.bool), ("test_mask", torch.bool)):
        result[name] = torch.as_tensor(task[name], dtype=dtype)
    n = len(result["y"])
    if result["x"].shape[0] != n or result["edge_index"].shape[0] != 2:
        raise ValueError("Invalid graph dimensions")
    for name in ("train_mask", "test_mask"):
        if result[name].shape != (n,) or not result[name].any():
            raise ValueError(f"Empty or invalid {name}")
    if (result["train_mask"] & result["test_mask"]).any():
        raise ValueError("Train/test overlap")
    if not torch.isfinite(result["x"]).all():
        raise ValueError("Nonfinite features")
    if result["edge_index"].numel() and (result["edge_index"].min() < 0 or result["edge_index"].max() >= n):
        raise ValueError("Edge index out of bounds")
    return result


def synthetic_tasks(seed: int, num_tasks: int = 3, nodes: int = 32, dim: int = 16):
    generator = torch.Generator().manual_seed(seed)
    tasks = []
    for task_id in range(num_tasks):
        x = torch.randn(nodes, dim, generator=generator)
        y = torch.randint(0, 2, (nodes,), generator=generator) + 2 * task_id
        edge = (torch.rand((2, nodes * 4), generator=generator) * nodes).long()
        mask = torch.arange(nodes) % 2 == 0
        test = ~mask
        tasks.append({"x": x, "y": y, "classes": torch.unique(y), "edge_index": edge, "train_mask": mask, "test_mask": test})
    return tasks


@torch.no_grad()
def evaluate(model: SupervisedGCN, tasks: list[dict], upto: int, scenario: str, device: torch.device) -> dict[int, float]:
    model.eval()
    scores = {}
    seen_classes = torch.unique(torch.cat([t["classes"] for t in tasks[:upto + 1]])).to(device)
    for task_id, task in enumerate(tasks[: upto + 1]):
        x = task["x"].to(device)
        y = task["y"].to(device)
        edge = task["edge_index"].to(device)
        test = task["test_mask"].to(device).bool()
        logits = model(x, edge)
        if scenario == "task-il":
            classes = task["classes"].to(device).long()
            prediction = classes[logits[test][:, classes].argmax(dim=1)]
        else:
            prediction = restricted_logits(logits[test], seen_classes).argmax(dim=1)
        scores[task_id] = float((prediction == y[test]).float().mean().item())
    return scores


def run(args: argparse.Namespace) -> dict:
    set_seed(args.seed)
    started = time.time()
    output = Path(args.output_root) / "gcn" / "CoraFull-CL" / args.scenario / f"seed_{args.seed}"
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}; use a new output-root")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is false")
    if args.smoke_test:
        tasks = synthetic_tasks(args.seed)
    else:
        _, _, tasks = load_corafull_tasks(ROOT, args.seed)
        if len(tasks) != 35:
            raise ValueError(f"Expected 35 CoraFull tasks, got {len(tasks)}")
    if args.max_tasks:
        tasks = tasks[:args.max_tasks]
    tasks = [tensor_task(t) for t in tasks]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    input_dim = int(tasks[0]["x"].shape[1])
    num_classes = max(int(task["y"].max()) for task in tasks) + 1
    model = SupervisedGCN(input_dim, args.hidden_dim, num_classes, args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    matrix = np.full((len(tasks), len(tasks)), np.nan, dtype=np.float32)
    losses = []

    for task_id, task in enumerate(tasks):
        x = task["x"].to(device)
        y = task["y"].to(device)
        edge = task["edge_index"].to(device)
        train = task["train_mask"].to(device).bool()
        seen_classes = torch.unique(torch.cat([t["classes"] for t in tasks[:task_id + 1]])).to(device)
        model.train()
        for epoch in range(args.epochs):
            logits = model(x, edge)
            candidates = task["classes"].to(device) if args.scenario == "task-il" else seen_classes
            loss = nn.functional.cross_entropy(restricted_logits(logits[train], candidates), y[train])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss at task {task_id}, epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            losses.append({"task": task_id, "epoch": epoch, "loss": float(loss.detach().cpu())})
        scores = evaluate(model, tasks, task_id, args.scenario, device)
        for eval_id, score in scores.items():
            matrix[task_id, eval_id] = score
        print(f"seed={args.seed} scenario={args.scenario} task={task_id + 1}/{len(tasks)} loss={losses[-1]['loss']:.6f} AP_so_far={np.nanmean(matrix[task_id]):.6f}", flush=True)

    lower = matrix[np.tril_indices(len(tasks))]
    if not np.isfinite(lower).all() or (lower < 0).any() or (lower > 1).any():
        raise RuntimeError("Invalid accuracy matrix")
    output.mkdir(parents=True, exist_ok=True)
    metrics = {
        "model": "supervised_gcn",
        "scenario": args.scenario,
        "seed": args.seed,
        "tasks": len(tasks),
        "average_performance": average_performance(matrix),
        "average_forgetting": average_forgetting(matrix),
        "final_loss": losses[-1]["loss"],
        "smoke_test": args.smoke_test,
        "incomplete_run": bool(args.max_tasks),
        "evaluation": "direct supervised head; class-IL uses seen classes; task-IL uses task classes",
        "AF_definition": "mean(final_accuracy[j] - diagonal_accuracy[j]); higher is better",
        "elapsed_seconds": time.time() - started,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "torch_version": torch.__version__,
        "replay": False,
        "objective": "supervised cross entropy on current task labels",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (output / "performance_matrix.csv").open("w", newline="") as f:
        csv.writer(f).writerows(matrix.tolist())
    with (output / "losses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "epoch", "loss"])
        writer.writeheader(); writer.writerows(losses)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    provenance = {"source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if not args.smoke_test:
        for key, path in (("split_sha256", ROOT / "data/task_splits" / f"corafull_seed{args.seed}.json"),
                          ("raw_sha256", ROOT / "data/raw/CoraFull/cora.npz")):
            with path.open("rb") as handle:
                digest = hashlib.sha256()
                for chunk in iter(lambda: handle.read(1048576), b""):
                    digest.update(chunk)
            provenance[key] = digest.hexdigest()
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    torch.save({"model": model.state_dict(), "seed": args.seed}, output / "checkpoint.pt")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scenario", choices=["class-il", "task-il"], required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--max-grad-norm", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-root", default="results/formal_gcn")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=0, help="Partial real-data smoke run only")
    args = parser.parse_args()
    if args.epochs < 1 or args.max_tasks < 0:
        parser.error("epochs must be positive and max-tasks must be nonnegative")
    if (args.smoke_test or args.max_tasks) and args.output_root == "results/formal_gcn":
        parser.error("Use a separate output-root for smoke/partial runs")
    run(args)


if __name__ == "__main__":
    main()
