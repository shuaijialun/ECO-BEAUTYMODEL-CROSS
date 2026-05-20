from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from tqdm import tqdm


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config_ordinal import load_ordinal_stage3_cfg  # noqa: E402
from dataset_ordinal import build_loaders  # noqa: E402
from model_ordinal import Stage3OrdinalCBM  # noqa: E402
from unit_ordinal import load_checkpoint, logits_to_label_indices, ordinal_metrics, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Stage3 ordinal confusion matrix")
    parser.add_argument("--config", type=str, default=str(THIS_DIR / "stage3_ordinal_config.yaml"))
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--split", type=str, choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=0, help="Override config batch size when > 0")
    parser.add_argument("--num_workers", type=int, default=-1, help="Override config num_workers when >= 0")
    parser.add_argument("--out_png", type=str, default="")
    parser.add_argument("--out_csv", type=str, default="")
    parser.add_argument("--out_json", type=str, default="")
    parser.add_argument("--normalize", action="store_true", help="Also save normalized row percentages to CSV/JSON")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((ROOT_DIR / p).resolve())


def default_outputs(cfg, split: str) -> tuple[str, str, str]:
    log_dir = resolve_path(cfg.log_dir)
    stem = f"stage3_ordinal_confusion_matrix_{split}"
    return (
        os.path.join(log_dir, f"{stem}.png"),
        os.path.join(log_dir, f"{stem}.csv"),
        os.path.join(log_dir, f"{stem}.json"),
    )


def make_model(cfg, ckpt_path: str, device: torch.device) -> tuple[Stage3OrdinalCBM, torch.Tensor | None]:
    model = Stage3OrdinalCBM(
        backbone_name=cfg.backbone,
        pretrained=False,
        num_metrics=cfg.num_metrics,
        num_classes=cfg.num_classes,
        ordinal_hidden_dim=cfg.ordinal_hidden_dim,
        ordinal_dropout=cfg.ordinal_dropout,
    ).to(device)
    ckpt = load_checkpoint(ckpt_path, model=model, device=device)
    model.eval()

    thresholds = None
    if isinstance(ckpt, dict):
        metrics = ckpt.get("metrics", {}) or {}
        if metrics.get("thresholds") is not None:
            thresholds = torch.tensor(np.asarray(metrics["thresholds"], dtype=np.float32), device=device)
    return model, thresholds


@torch.no_grad()
def collect_predictions(
    model: Stage3OrdinalCBM,
    loader,
    device: torch.device,
    thresholds: torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray]:
    y_true_chunks: list[np.ndarray] = []
    y_pred_chunks: list[np.ndarray] = []
    for images, labels in tqdm(loader, desc="[Ordinal confusion matrix]"):
        logits = model(images.to(device, non_blocking=True))
        pred = logits_to_label_indices(logits, thresholds=thresholds)
        y_true_chunks.append(labels.detach().cpu().numpy().astype(np.int64, copy=False))
        y_pred_chunks.append(pred.detach().cpu().numpy().astype(np.int64, copy=False))
    if not y_true_chunks:
        raise RuntimeError("No samples found for confusion matrix.")
    return np.concatenate(y_true_chunks), np.concatenate(y_pred_chunks)


def display_labels(cfg) -> list[str]:
    if cfg.class_names is not None and len(cfg.class_names) == int(cfg.num_classes):
        return [str(x) for x in cfg.class_names]
    return [str(i + int(cfg.label_offset)) for i in range(int(cfg.num_classes))]


def save_matrix_csv(
    cm: np.ndarray,
    *,
    labels: list[str],
    out_csv: str,
    normalized: np.ndarray | None = None,
) -> None:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df = pd.DataFrame(cm, index=[f"true_{x}" for x in labels], columns=[f"pred_{x}" for x in labels])
    if normalized is not None:
        df_norm = pd.DataFrame(
            normalized,
            index=[f"true_{x}_pct" for x in labels],
            columns=[f"pred_{x}_pct" for x in labels],
        )
        df = pd.concat([df, df_norm], axis=0)
    df.to_csv(out_csv, encoding="utf-8-sig")


def save_matrix_png(cm: np.ndarray, *, labels: list[str], out_png: str, title: str) -> None:
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=160)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_ordinal_stage3_cfg(args.config)
    device_str = args.device.strip() or (cfg.device if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    ckpt = args.ckpt.strip() or os.path.join(resolve_path(cfg.save_dir), "stage3_ordinal_best.pth")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Ordinal checkpoint not found: {ckpt}")

    train_csv = resolve_path(cfg.train_csv)
    val_csv = resolve_path(cfg.val_csv)
    test_csv = resolve_path(cfg.test_csv)
    batch_size = int(args.batch_size) if int(args.batch_size) > 0 else cfg.batch_size
    num_workers = int(args.num_workers) if int(args.num_workers) >= 0 else cfg.num_workers
    train_loader, val_loader, test_loader, _ = build_loaders(
        train_csv,
        val_csv,
        test_csv,
        image_path_col=cfg.image_path_col,
        label_col=cfg.label_col,
        label_offset=cfg.label_offset,
        num_classes=cfg.num_classes,
        images_dir=cfg.images_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        use_color_jitter=cfg.use_color_jitter,
        drop_missing_images=cfg.drop_missing_images,
        persistent_workers=cfg.persistent_workers,
        encoding=cfg.input_encoding.strip() or None,
    )
    loader = {"train": train_loader, "val": val_loader, "test": test_loader}[args.split]

    model, thresholds = make_model(cfg, ckpt, device)
    y_true, y_pred = collect_predictions(model, loader, device, thresholds)
    labels_idx = np.arange(int(cfg.num_classes), dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    row_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sum, out=np.zeros_like(cm, dtype=np.float64), where=row_sum != 0) * 100.0
    metrics = ordinal_metrics(y_true, y_pred, num_classes=cfg.num_classes)

    default_png, default_csv, default_json = default_outputs(cfg, args.split)
    out_png = resolve_path(args.out_png) if args.out_png.strip() else default_png
    out_csv = resolve_path(args.out_csv) if args.out_csv.strip() else default_csv
    out_json = resolve_path(args.out_json) if args.out_json.strip() else default_json
    labels = display_labels(cfg)

    save_matrix_png(cm, labels=labels, out_png=out_png, title=f"Stage3 Ordinal Confusion Matrix ({args.split})")
    save_matrix_csv(cm, labels=labels, out_csv=out_csv, normalized=cm_norm if args.normalize else None)

    payload: Dict[str, Any] = {
        "split": args.split,
        "checkpoint": os.path.abspath(ckpt),
        "num_samples": int(len(y_true)),
        "labels": labels,
        "thresholds": None if thresholds is None else [float(x) for x in thresholds.detach().cpu().tolist()],
        "metrics": metrics,
        "confusion_matrix": cm.astype(int).tolist(),
    }
    if args.normalize:
        payload["confusion_matrix_row_percent"] = cm_norm.tolist()
    write_json(out_json, payload)

    print(f"[Ordinal CM] split={args.split} n={len(y_true)}")
    print(
        f"[Ordinal CM] QWK={metrics['qwk']:.4f} acc={metrics['accuracy']:.4f} "
        f"MAE={metrics['mae']:.4f} Macro-F1={metrics['macro_f1']:.4f}"
    )
    print(f"[Ordinal CM] png={out_png}")
    print(f"[Ordinal CM] csv={out_csv}")
    print(f"[Ordinal CM] json={out_json}")


if __name__ == "__main__":
    main()
