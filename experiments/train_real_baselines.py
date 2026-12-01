"""Train real-data GAE and supervised replay baselines on CoraFull-CL."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.metrics import average_forgetting, average_performance
from experiments.real_baseline_models import GAEModel, ReplayClassifier
from experiments.real_baseline_utils import load_corafull_tasks, reservoir_update


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def graph_from_edges(edge_index: np.ndarray, n: int, device: torch.device) -> Tensor:
    a = torch.zeros((n, n), dtype=torch.float32, device=device)
    if edge_index.size:
        e = torch.as_tensor(edge_index, dtype=torch.long, device=device)
        a[e[0], e[1]] = 1.0
        a[e[1], e[0]] = 1.0
    return a


def block_graph(parts: list[dict[str, Any]], device: torch.device) -> tuple[Tensor, Tensor]:
    xs, ys, blocks, offset = [], [], [], 0
    total = sum(int(p["x"].shape[0]) for p in parts)
    adjacency = torch.zeros((total, total), dtype=torch.float32, device=device)
    for part in parts:
        x = torch.as_tensor(part["x"], dtype=torch.float32, device=device)
        y = torch.as_tensor(part["y"], dtype=torch.long, device=device)
        n = x.shape[0]
        local = graph_from_edges(part["edge_index"], n, device)
        adjacency[offset : offset + n, offset : offset + n] = local
        xs.append(x)
        ys.append(y)
        offset += n
    return torch.cat(xs), torch.cat(ys)


def fit_probe(features: Tensor, labels: Tensor, epochs: int, lr: float, seed: int) -> Tensor:
    torch.manual_seed(seed)
    classes = sorted(int(v) for v in labels.unique().tolist())
    lookup = {value: i for i, value in enumerate(classes)}
    target = torch.tensor([lookup[int(v)] for v in labels.tolist()], device=features.device)
    probe = torch.nn.Linear(features.shape[1], len(classes), device=features.device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=lr)
    for _ in range(max(1, epochs)):
        loss = torch.nn.functional.cross_entropy(probe(features), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return probe.eval()


def evaluate_seen(model: torch.nn.Module, tasks: list[dict[str, Any]], upto: int, scenario: str, device: torch.device, epochs: int, lr: float, seed: int) -> dict[int, float]:
    embeddings = []
    for task in tasks[: upto + 1]:
        x = torch.as_tensor(task["x"], dtype=torch.float32, device=device)
        a = graph_from_edges(task["edge_index"], x.shape[0], device)
        if isinstance(model, GAEModel):
            z = model(x, a)
        else:
            z, _ = model(x, a)
        embeddings.append(z.detach())
    scores: dict[int, float] = {}
    if scenario == "task-il":
        for idx, (task, z) in enumerate(zip(tasks[: upto + 1], embeddings)):
            train = torch.as_tensor(task["train_mask"], device=device)
            test = torch.as_tensor(task["test_mask"], device=device)
            probe = fit_probe(z[train], torch.as_tensor(task["y"], device=device)[train], epochs, lr, seed + idx)
            classes = sorted(int(v) for v in np.asarray(task["classes"]).tolist())
            lookup = {value: i for i, value in enumerate(classes)}
            target = torch.tensor([lookup[int(v)] for v in np.asarray(task["y"])[test.cpu().numpy()].tolist()], device=device)
            scores[idx] = float((probe(z[test]).argmax(1) == target).float().mean().item())
        return scores
    train_z, train_y = [], []
    for task, z in zip(tasks[: upto + 1], embeddings):
        mask = torch.as_tensor(task["train_mask"], device=device)
        train_z.append(z[mask])
        train_y.append(torch.as_tensor(task["y"], device=device)[mask])
    probe = fit_probe(torch.cat(train_z), torch.cat(train_y), epochs, lr, seed + upto)
    all_classes = sorted(int(v) for v in torch.cat(train_y).unique().tolist())
    lookup = {value: i for i, value in enumerate(all_classes)}
    for idx, (task, z) in enumerate(zip(tasks[: upto + 1], embeddings)):
        test = torch.as_tensor(task["test_mask"], device=device)
        raw = np.asarray(task["y"])[test.cpu().numpy()].tolist()
        target = torch.tensor([lookup[int(v)] for v in raw], device=device)
        scores[idx] = float((probe(z[test]).argmax(1) == target).float().mean().item())
    return scores


def run(args: argparse.Namespace) -> dict[str, Any]:
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.smoke_test:
        generator = torch.Generator().manual_seed(args.seed)
        tasks = []
        for task_id in range(3):
            x = torch.randn(20, 8, generator=generator).numpy()
            y = (torch.randint(0, 2, (20,), generator=generator) + task_id * 2).numpy()
            edges = (torch.rand(20, 20, generator=generator) < 0.15).nonzero().T.numpy()
            tasks.append({"task_id": task_id, "x": x, "y": y, "classes": np.unique(y), "edge_index": edges, "train_mask": np.arange(20) % 2 == 0, "test_mask": np.arange(20) % 2 == 1})
    else:
        _, _, tasks = load_corafull_tasks(ROOT, args.seed)
    input_dim = int(tasks[0]["x"].shape[1])
    num_classes = int(max(int(np.max(t["y"])) for t in tasks) + 1)
    model: torch.nn.Module = GAEModel(input_dim, args.hidden_dim, args.embedding_dim) if args.model == "gae" else ReplayClassifier(input_dim, args.hidden_dim, args.embedding_dim, num_classes)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    replay: list[dict[str, Any]] = []
    rng = np.random.default_rng(args.seed)
    matrix = np.full((len(tasks), len(tasks)), np.nan, dtype=np.float32)
    losses: list[dict[str, Any]] = []
    for task_id, task in enumerate(tasks):
        current = {k: task[k] for k in ("x", "y", "edge_index")}
        parts = [current] + replay
        x, y = block_graph(parts, device)
        adjacency = torch.zeros((x.shape[0], x.shape[0]), device=device)
        offset = 0
        for part in parts:
            n = len(part["x"]); adjacency[offset:offset+n, offset:offset+n] = graph_from_edges(part["edge_index"], n, device); offset += n
        for epoch in range(args.epochs):
            if args.model == "gae":
                z = model(x, adjacency)
                loss = model.reconstruction_loss(z, adjacency)
            else:
                z, logits = model(x, adjacency)
                loss = torch.nn.functional.cross_entropy(logits, y)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            losses.append({"task": task_id, "epoch": epoch, "loss": float(loss.detach().cpu())})
        scores = evaluate_seen(model, tasks, task_id, args.scenario, device, args.probe_epochs, args.probe_learning_rate, args.seed)
        for idx, score in scores.items(): matrix[task_id, idx] = score
        for row, node in enumerate(np.asarray(task["x"])):
            reservoir_update(replay, {"x": node[None, :], "y": np.asarray([task["y"][row]]), "edge_index": np.empty((2, 0), dtype=np.int64), "seen": len(replay) + row + 1}, args.replay_budget, rng)
    out = Path(args.output_root) / args.model / "CoraFull-CL" / args.scenario / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    metrics = {"model": args.model, "scenario": args.scenario, "seed": args.seed, "tasks": len(tasks), "average_performance": average_performance(matrix), "average_forgetting": average_forgetting(matrix), "final_loss": losses[-1]["loss"], "smoke_test": args.smoke_test}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (out / "performance_matrix.csv").open("w", newline="") as f: csv.writer(f).writerows(matrix.tolist())
    with (out / "losses.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "epoch", "loss"]); writer.writeheader(); writer.writerows(losses)
    torch.save({"model": model.state_dict(), "seed": args.seed}, out / "checkpoint.pt")
    (out / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["gae", "replay"], required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scenario", choices=["class-il", "task-il"], default="class-il")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--embedding-dim", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--probe-epochs", type=int, default=50)
    p.add_argument("--probe-learning-rate", type=float, default=0.03)
    p.add_argument("--replay-budget", type=int, default=200)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--output-root", default="results/real_baselines")
    run(p.parse_args())


if __name__ == "__main__":
    main()
