from __future__ import annotations

import json
import os
from typing import Any, Dict, Mapping, Sequence

import torch


PREFIX = "[Ordinal]"


def log_pos_weight(pos_weight: torch.Tensor) -> None:
    vals = [round(float(x), 4) for x in pos_weight.detach().cpu()]
    print(f"{PREFIX} auto pos_weight: {vals}")


def log_startup(
    *,
    device: torch.device,
    train_csv: str,
    val_csv: str,
    test_csv: str,
    stage2_checkpoint: str,
) -> None:
    print(f"{PREFIX} device={device}")
    print(f"{PREFIX} train={train_csv}")
    print(f"{PREFIX} val={val_csv}")
    print(f"{PREFIX} test={test_csv}")
    print(f"{PREFIX} stage2_checkpoint={stage2_checkpoint}")


def log_stage2_loaded(stats: Mapping[str, Any]) -> None:
    print(f"{PREFIX} loaded Stage2 concept extractor: {dict(stats)}")


def log_resume(last_path: str, next_epoch: int) -> None:
    print(f"{PREFIX} resumed from {last_path}, next epoch={next_epoch}")


def log_epoch(
    *,
    epoch: int,
    epochs: int,
    train_loss: float,
    val_loss: float,
    val_metrics: Mapping[str, float],
    lr: float,
) -> None:
    print(
        f"{PREFIX} Epoch {epoch}/{epochs} "
        f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
        f"QWK={val_metrics['qwk']:.4f} acc={val_metrics['accuracy']:.4f} "
        f"MAE={val_metrics['mae']:.4f} lr={lr:.2e}"
    )


def log_best(best_path: str) -> None:
    print(f"{PREFIX} best -> {best_path}")


def log_early_stop(bad_epochs: int) -> None:
    print(f"{PREFIX} early stop after {bad_epochs} bad epochs")


def log_test_summary(
    *,
    test_loss: float,
    test_metrics: Mapping[str, float],
    best_path: str,
    last_path: str,
) -> None:
    print(
        f"{PREFIX} TEST loss={test_loss:.4f} QWK={test_metrics['qwk']:.4f} "
        f"acc={test_metrics['accuracy']:.4f} MAE={test_metrics['mae']:.4f}"
    )
    print(f"{PREFIX} best_path={best_path}")
    print(f"{PREFIX} last_path={last_path}")


def log_prediction(row: Mapping[str, Any], *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps(dict(row), ensure_ascii=False, indent=2))
        return
    print(f"image: {row['image']}")
    print(f"pred_score: {row['pred_score']}")
    print(f"expected_score: {float(row['expected_score']):.4f}")
    for key, val in row.items():
        if key.startswith("prob_score_gt_"):
            print(f"{key}: {float(val):.4f}")


def log_prediction_rows(rows: Sequence[Mapping[str, Any]], *, as_json: bool = False) -> None:
    if as_json:
        print(json.dumps([dict(r) for r in rows], ensure_ascii=False, indent=2))


def log_saved_predictions(out_csv: str, row_count: int) -> None:
    print(f"Saved predictions: {os.path.abspath(out_csv)} | rows={row_count}")
