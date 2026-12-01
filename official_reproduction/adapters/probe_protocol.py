"""Validation-only linear probe and matrix metrics for AutoDL adapters.

This module deliberately has no dataset or model imports. It is copied into the
AutoDL adapter and used after a frozen encoder has produced embeddings.
"""
from __future__ import annotations
import random
from typing import Iterable, Tuple
import numpy as np
import torch
from torch import nn


def _check_disjoint(train_ids: torch.Tensor, validation_ids: torch.Tensor) -> None:
    train = set(int(x) for x in train_ids.detach().cpu().tolist())
    valid = set(int(x) for x in validation_ids.detach().cpu().tolist())
    if train & valid:
        raise ValueError("training and validation node IDs overlap")


def fit_probe(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    train_ids: torch.Tensor,
    validation_ids: torch.Tensor,
    n_classes: int,
    *,
    seed: int = 0,
    epochs: int = 200,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
) -> Tuple[nn.Module, dict]:
    """Fit a probe on train IDs and select its checkpoint on validation IDs.

    Test IDs and test labels are intentionally absent from this interface.
    """
    _check_disjoint(train_ids, validation_ids)
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("embeddings must be [N,D] and labels must be [N]")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("embedding and label node counts differ")
    if train_ids.numel() == 0 or validation_ids.numel() == 0:
        raise ValueError("train and validation sets must both be non-empty")
    # This helper never changes NumPy/Python training RNGs.
    torch.manual_seed(seed)
    device = embeddings.device
    probe = nn.Linear(embeddings.shape[1], n_classes, device=device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
    best_val = float("-inf")
    train_ids = train_ids.to(device=device, dtype=torch.long)
    validation_ids = validation_ids.to(device=device, dtype=torch.long)
    labels = labels.to(device=device, dtype=torch.long)
    for _ in range(int(epochs)):
        probe.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(probe(embeddings[train_ids].detach()), labels[train_ids])
        loss.backward()
        optimizer.step()
        probe.eval()
        with torch.no_grad():
            pred = probe(embeddings[validation_ids]).argmax(dim=1)
            score = float((pred == labels[validation_ids]).float().mean())
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().clone() for k, v in probe.state_dict().items()}
    probe.load_state_dict(best_state)
    return probe.eval(), {"seed": int(seed), "epochs": int(epochs), "best_validation_accuracy": best_val}


def metrics(matrix: Iterable[Iterable[float]]) -> Tuple[float, float]:
    """Compute AP and signed AF from a lower-triangular accuracy matrix."""
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("matrix must be square")
    n = arr.shape[0]
    if n == 0 or not np.isfinite(arr[np.tril_indices(n)]).all():
        raise ValueError("all observed lower-triangle entries must be finite")
    final = arr[-1]
    if not np.isfinite(final).all():
        raise ValueError("final matrix row contains missing values")
    ap = float(np.mean(final))
    if n <= 1:
        return ap, 0.0
    diagonal = np.diag(arr)[:-1]
    old_final = final[:-1]
    if not np.isfinite(diagonal).all():
        raise ValueError("diagonal contains missing values")
    af = float(np.mean(old_final - diagonal))
    return ap, af
