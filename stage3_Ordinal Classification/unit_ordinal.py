from __future__ import annotations

import json
import os
from itertools import product
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)


def labels_to_levels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    labels = labels.long().view(-1, 1)
    thresholds = torch.arange(int(num_classes) - 1, device=labels.device).view(1, -1)
    return (labels > thresholds).float()


def logits_to_label_indices(logits: torch.Tensor, thresholds: Optional[torch.Tensor] = None) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    if thresholds is not None:
        thresholds = thresholds.to(device=probs.device, dtype=probs.dtype).view(1, -1)
        return (probs > thresholds).sum(dim=1).long()
    return (probs > 0.5).sum(dim=1).long()


def logits_to_expected_indices(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits).sum(dim=1)


def compute_auto_pos_weight(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    y = torch.as_tensor(labels, dtype=torch.long)
    levels = labels_to_levels(y, num_classes=num_classes)
    positives = levels.sum(dim=0)
    negatives = levels.shape[0] - positives
    return negatives / positives.clamp_min(1.0)


def probs_to_label_indices(probs: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float32)
    thresholds = np.asarray(thresholds, dtype=np.float32).reshape(1, -1)
    return (probs > thresholds).sum(axis=1).astype(np.int64)


def calibrate_thresholds_from_probs(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    num_classes: int,
    threshold_min: float,
    threshold_max: float,
    threshold_steps: int,
) -> tuple[np.ndarray, Dict[str, float]]:
    grid = np.linspace(float(threshold_min), float(threshold_max), int(threshold_steps), dtype=np.float32)
    best_thresholds = np.full(int(num_classes) - 1, 0.5, dtype=np.float32)
    best_metrics: Dict[str, float] = {
        "qwk": float("-inf"),
        "mae": float("inf"),
        "accuracy": 0.0,
        "macro_f1": 0.0,
        "rmse": float("inf"),
    }

    for raw in product(grid, repeat=int(num_classes) - 1):
        thresholds = np.asarray(raw, dtype=np.float32)
        if np.any(np.diff(thresholds) < -1e-7):
            continue
        y_pred = probs_to_label_indices(probs, thresholds)
        metrics = ordinal_metrics(y_true, y_pred, num_classes=num_classes)
        better = metrics["qwk"] > best_metrics["qwk"] + 1e-12
        tied_qwk = abs(metrics["qwk"] - best_metrics["qwk"]) <= 1e-12
        if tied_qwk:
            better = metrics["mae"] < best_metrics["mae"] - 1e-12
        if tied_qwk and abs(metrics["mae"] - best_metrics["mae"]) <= 1e-12:
            better = metrics["accuracy"] > best_metrics["accuracy"] + 1e-12
        if better:
            best_thresholds = thresholds
            best_metrics = metrics

    return best_thresholds, best_metrics


class OrdinalBCELoss(nn.Module):
    def __init__(self, num_classes: int, pos_weight: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        levels = labels_to_levels(labels, num_classes=self.num_classes).to(dtype=logits.dtype)
        return self.loss(logits, levels)


def ordinal_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> Dict[str, float]:
    labels_all = np.arange(int(num_classes), dtype=np.int64)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    out: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)) if len(y_true) else 0.0,
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_all, average="macro", zero_division=0))
        if len(y_true)
        else 0.0,
        "mae": float(mean_absolute_error(y_true, y_pred)) if len(y_true) else 0.0,
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))) if len(y_true) else 0.0,
    }
    try:
        qwk = cohen_kappa_score(y_true, y_pred, labels=labels_all, weights="quadratic")
        out["qwk"] = float(qwk) if np.isfinite(qwk) else 0.0
    except ValueError:
        out["qwk"] = 0.0
    return out


def make_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> list[list[int]]:
    labels_all = np.arange(int(num_classes), dtype=np.int64)
    return confusion_matrix(y_true, y_pred, labels=labels_all).astype(int).tolist()


def is_better(current_qwk: float, current_loss: float, best_qwk: float, best_loss: float, tol: float) -> bool:
    if best_qwk == float("-inf"):
        return True
    if current_qwk > best_qwk + float(tol):
        return True
    return abs(current_qwk - best_qwk) <= float(tol) and current_loss < best_loss


def save_checkpoint(
    path: str,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    metrics: Dict[str, float],
    cfg_meta: Dict[str, Any],
    scaler: Optional[Any] = None,
    kind: str = "last",
) -> None:
    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "metrics": dict(metrics),
        "meta": dict(cfg_meta),
        "kind": kind,
    }
    if scaler is not None:
        try:
            payload["scaler_state_dict"] = scaler.state_dict()
        except Exception:
            pass
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    path: str,
    *,
    model: nn.Module,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        try:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        except Exception:
            pass
    return ckpt


def write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
