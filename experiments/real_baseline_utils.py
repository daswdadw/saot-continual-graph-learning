"""Utilities for real CoraFull-CL GAE and replay baselines.

The utilities deliberately avoid PyTorch Geometric so that the baselines can
run in the lightweight AutoDL environment already used by this project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch


def load_corafull_tasks(
    root: str | Path, seed: int, *, no_download: bool = True
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Load raw CoraFull features/labels and the deterministic task split."""
    root = Path(root)
    raw_path = root / "data" / "raw" / "CoraFull" / "cora.npz"
    split_path = root / "data" / "task_splits" / f"corafull_seed{seed}.json"
    if not raw_path.exists():
        if no_download:
            raise FileNotFoundError(
                f"Missing {raw_path}. Run `python data/prepare_cgl.py "
                f"--dataset CoraFull-CL --seed {seed}` first."
            )
        raise FileNotFoundError(f"Missing raw dataset: {raw_path}")
    if not split_path.exists():
        raise FileNotFoundError(
            f"Missing {split_path}. Run data/prepare_cgl.py for seed {seed}."
        )
    with np.load(raw_path, allow_pickle=True) as archive:
        shape = tuple(int(v) for v in archive["attr_shape"])
        features = sp.csr_matrix(
            (archive["attr_data"], archive["attr_indices"], archive["attr_indptr"]),
            shape=shape,
            dtype=np.float32,
        )
        labels = np.asarray(archive["labels"], dtype=np.int64)
        adjacency = sp.csr_matrix(
            (archive["adj_data"], archive["adj_indices"], archive["adj_indptr"]),
            shape=tuple(int(v) for v in archive["adj_shape"]),
        )
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    edge_index = np.vstack(adjacency.nonzero()).astype(np.int64)
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = []
    for raw_task in payload["tasks"]:
        node_ids = np.asarray(raw_task["node_ids"], dtype=np.int64)
        local = np.full(labels.shape[0], -1, dtype=np.int64)
        local[node_ids] = np.arange(node_ids.size)
        src = local[edge_index[0]]
        dst = local[edge_index[1]]
        keep = (src >= 0) & (dst >= 0)
        local_edges = np.stack((src[keep], dst[keep]), axis=0)
        train_global = np.asarray(raw_task["split_node_ids"]["train"], dtype=np.int64)
        test_global = np.asarray(raw_task["split_node_ids"]["test"], dtype=np.int64)
        train_mask = np.zeros(node_ids.size, dtype=bool)
        test_mask = np.zeros(node_ids.size, dtype=bool)
        train_mask[local[train_global]] = True
        test_mask[local[test_global]] = True
        tasks.append(
            {
                "task_id": int(raw_task["task_id"]),
                "node_ids": node_ids,
                "x": features[node_ids].toarray().astype(np.float32),
                "y": labels[node_ids].astype(np.int64),
                "classes": np.asarray(raw_task["classes"], dtype=np.int64),
                "edge_index": local_edges.astype(np.int64),
                "train_mask": train_mask,
                "test_mask": test_mask,
            }
        )
    return edge_index, labels, tasks


def build_local_graph(edge_index: np.ndarray, node_count: int) -> torch.Tensor:
    """Return a symmetric edge index with self-loops for GCN aggregation."""
    edge = torch.as_tensor(edge_index, dtype=torch.long)
    loops = torch.arange(node_count, dtype=torch.long).repeat(2, 1)
    return torch.cat((edge, edge.flip(0), loops), dim=1)


def reservoir_update(
    buffer: list[dict[str, torch.Tensor]],
    item: dict[str, torch.Tensor],
    capacity: int,
    rng: np.random.Generator,
) -> None:
    """Update a node-level reservoir in place."""
    if capacity <= 0:
        return
    seen = int(item.get("seen", len(buffer) + 1))
    if len(buffer) < capacity:
        buffer.append({k: (v.detach().cpu() if torch.is_tensor(v) else torch.as_tensor(v)) for k, v in item.items() if k != "seen"})
        return
    slot = int(rng.integers(0, seen))
    if slot < capacity:
        buffer[slot] = {k: (v.detach().cpu() if torch.is_tensor(v) else torch.as_tensor(v)) for k, v in item.items() if k != "seen"}


def edge_tensor(edge_index: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(edge_index, dtype=torch.long, device=device)

