from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config_ordinal import load_ordinal_stage3_cfg  # noqa: E402
from dataset_ordinal import build_transform  # noqa: E402
from logger_ordinal import log_prediction, log_saved_predictions  # noqa: E402
from model_ordinal import Stage3OrdinalCBM  # noqa: E402
from unit_ordinal import load_checkpoint, logits_to_expected_indices, logits_to_label_indices  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage3 ordinal CBM prediction")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, default="")
    group.add_argument("--image_dir", type=str, default="")
    parser.add_argument("--config", type=str, default=str(THIS_DIR / "stage3_ordinal_config.yaml"))
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--out_csv", type=str, default="")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((ROOT_DIR / p).resolve())


def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_images(image_dir: str, recursive: bool) -> List[str]:
    out: List[str] = []
    if recursive:
        for root, _, files in os.walk(image_dir):
            for name in files:
                path = os.path.join(root, name)
                if is_image(path):
                    out.append(path)
    else:
        for name in os.listdir(image_dir):
            path = os.path.join(image_dir, name)
            if os.path.isfile(path) and is_image(path):
                out.append(path)
    out.sort()
    return out


def default_batch_csv(cfg) -> str:
    return os.path.join(resolve_path(cfg.log_dir), "ordinal_batch_predictions.csv")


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
def predict_one(
    model: Stage3OrdinalCBM,
    image_path: str,
    tfm,
    device: torch.device,
    cfg,
    thresholds: torch.Tensor | None,
) -> Dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    x = tfm(image).unsqueeze(0).to(device)
    logits = model(x)
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()
    pred_idx = int(logits_to_label_indices(logits, thresholds=thresholds)[0].item())
    expected_idx = float(logits_to_expected_indices(logits)[0].item())
    pred_score = int(pred_idx + int(cfg.label_offset))
    expected_score = expected_idx + float(cfg.label_offset)
    out: Dict[str, Any] = {
        "image": os.path.abspath(image_path),
        "image_name": os.path.basename(image_path),
        "pred_idx": pred_idx,
        "pred_score": pred_score,
        "expected_score": expected_score,
    }
    if thresholds is not None:
        for i, value in enumerate(thresholds.detach().cpu().tolist(), start=1):
            out[f"threshold_{i}"] = float(value)
    for i, p in enumerate(probs):
        out[f"prob_score_gt_{i + int(cfg.label_offset)}"] = float(p)
    return out


def write_csv(rows: List[Dict[str, Any]], out_csv: str) -> None:
    if not rows:
        raise ValueError("No prediction rows to write")
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    preferred = [
        "image",
        "image_name",
        "pred_idx",
        "pred_score",
        "expected_score",
        "threshold_1",
        "threshold_2",
        "threshold_3",
        "threshold_4",
        "prob_score_gt_1",
        "prob_score_gt_2",
        "prob_score_gt_3",
        "prob_score_gt_4",
        "error",
    ]
    extra = sorted({key for row in rows for key in row.keys()} - set(preferred))
    fields = [key for key in preferred if any(key in row for row in rows)] + extra
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def predict_batch(
    model: Stage3OrdinalCBM,
    image_paths: List[str],
    tfm,
    device: torch.device,
    cfg,
    thresholds: torch.Tensor | None,
    batch_size: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    threshold_values = [] if thresholds is None else [float(x) for x in thresholds.detach().cpu().tolist()]
    bs = max(1, int(batch_size))

    for start in tqdm(range(0, len(image_paths), bs), desc="[Ordinal batch predict]"):
        chunk = image_paths[start : start + bs]
        tensors: List[torch.Tensor] = []
        ok_paths: List[str] = []
        for path in chunk:
            try:
                image = Image.open(path).convert("RGB")
                tensors.append(tfm(image))
                ok_paths.append(path)
            except Exception as exc:
                rows.append(
                    {
                        "image": os.path.abspath(path),
                        "image_name": os.path.basename(path),
                        "error": str(exc),
                    }
                )
        if not tensors:
            continue

        x = torch.stack(tensors, dim=0).to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).detach().cpu().numpy()
        pred_idx = logits_to_label_indices(logits, thresholds=thresholds).detach().cpu().numpy().astype(int)
        expected_idx = logits_to_expected_indices(logits).detach().cpu().numpy().astype(float)

        for row_i, path in enumerate(ok_paths):
            out: Dict[str, Any] = {
                "image": os.path.abspath(path),
                "image_name": os.path.basename(path),
                "pred_idx": int(pred_idx[row_i]),
                "pred_score": int(pred_idx[row_i] + int(cfg.label_offset)),
                "expected_score": float(expected_idx[row_i] + float(cfg.label_offset)),
            }
            for i, value in enumerate(threshold_values, start=1):
                out[f"threshold_{i}"] = value
            for i, p in enumerate(probs[row_i]):
                out[f"prob_score_gt_{i + int(cfg.label_offset)}"] = float(p)
            rows.append(out)
    return rows


def main() -> None:
    args = parse_args()
    cfg = load_ordinal_stage3_cfg(args.config)
    device_str = args.device.strip() or (cfg.device if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    ckpt = args.ckpt.strip() or os.path.join(resolve_path(cfg.save_dir), "stage3_ordinal_best.pth")
    if not os.path.isfile(ckpt):
        raise FileNotFoundError(f"Ordinal checkpoint not found: {ckpt}")
    model, thresholds = make_model(cfg, ckpt, device)
    tfm = build_transform(is_train=False, use_color_jitter=False)

    if args.image:
        row = predict_one(model, args.image, tfm, device, cfg, thresholds)
        log_prediction(row, as_json=args.json)
        return

    image_dir = args.image_dir
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    images = collect_images(image_dir, recursive=args.recursive)
    if not images:
        raise FileNotFoundError(f"No image files found in: {image_dir}")
    rows = predict_batch(model, images, tfm, device, cfg, thresholds, args.batch_size)
    out_csv = args.out_csv.strip() or default_batch_csv(cfg)
    write_csv(rows, out_csv)
    log_saved_predictions(out_csv, len(rows))


if __name__ == "__main__":
    main()
