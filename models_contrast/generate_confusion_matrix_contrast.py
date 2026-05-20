from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from tqdm import tqdm


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
ORDINAL_DIR = ROOT_DIR / "stage3_Ordinal Classification"
for p in (ROOT_DIR, ORDINAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config_ordinal import load_ordinal_stage3_cfg  # noqa: E402
from dataset_ordinal import build_loaders  # noqa: E402
from models_contrast.config_contrast import load_contrast_cfg  # noqa: E402
from models_contrast.model_stage3_contrast import Stage3BackboneContrastModel  # noqa: E402
from unit_ordinal import load_checkpoint, logits_to_label_indices  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate contrast ordinal confusion matrix")
    parser.add_argument("--ordinal_config", type=str, default=str(ORDINAL_DIR / "stage3_ordinal_config.yaml"))
    parser.add_argument("--contrast_config", type=str, default=str(THIS_DIR / "contrast_config.yaml"))
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--split", type=str, choices=["train", "val", "test"], default="test")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=-1)
    parser.add_argument("--out_png", type=str, default="./logs_contrast/contrast_ordinal_confusion_matrix.png")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((ROOT_DIR / p).resolve())


def make_model(cfg, contrast_cfg, ckpt_path: str, device: torch.device) -> tuple[Stage3BackboneContrastModel, Optional[torch.Tensor]]:
    model = Stage3BackboneContrastModel(
        backbone_name=contrast_cfg.backbone,
        pretrained=False,
        num_beauty_classes=cfg.num_classes,
        beauty_hidden_dim=contrast_cfg.beauty_hidden_dim,
        beauty_dropout=contrast_cfg.beauty_dropout,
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
def collect_predictions(model, loader, device: torch.device, thresholds: Optional[torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
    y_true_chunks: list[np.ndarray] = []
    y_pred_chunks: list[np.ndarray] = []
    for images, labels in tqdm(loader, desc="[Contrast ordinal CM]"):
        logits = model(images.to(device, non_blocking=True))
        pred = logits_to_label_indices(logits, thresholds=thresholds)
        y_true_chunks.append(labels.detach().cpu().numpy().astype(np.int64, copy=False))
        y_pred_chunks.append(pred.detach().cpu().numpy().astype(np.int64, copy=False))
    return np.concatenate(y_true_chunks), np.concatenate(y_pred_chunks)


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    num_classes: int,
    label_offset: int,
    class_names,
    out_png: str,
    title: str,
) -> None:
    labels = np.arange(int(num_classes), dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    if class_names is not None and len(class_names) == int(num_classes):
        display_labels = [str(x) for x in class_names]
    else:
        display_labels = [str(i + int(label_offset)) for i in labels]
    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=160)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format="d")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    cfg = load_ordinal_stage3_cfg(args.ordinal_config)
    contrast_cfg = load_contrast_cfg(args.contrast_config)
    device_str = args.device.strip() or (cfg.device if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    ckpt = args.ckpt.strip() or resolve_path("./checkpoints_contrast/contrast_ordinal_best.pth")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Contrast ordinal checkpoint not found: {ckpt}")

    train_csv = resolve_path(cfg.train_csv)
    val_csv = resolve_path(cfg.val_csv)
    test_csv = resolve_path(cfg.test_csv)
    batch_size = max(1, int(args.batch_size))
    num_workers = cfg.num_workers if int(args.num_workers) < 0 else max(0, int(args.num_workers))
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
    model, thresholds = make_model(cfg, contrast_cfg, ckpt, device)
    y_true, y_pred = collect_predictions(model, loader, device, thresholds)

    out_png = resolve_path(args.out_png)
    save_confusion_matrix(
        y_true,
        y_pred,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        class_names=cfg.class_names,
        out_png=out_png,
        title=f"Contrast Ordinal Confusion Matrix ({args.split})",
    )
    print(f"Saved confusion matrix: {out_png}")


if __name__ == "__main__":
    main()
