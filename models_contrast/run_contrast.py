from __future__ import annotations

import argparse
import datetime as dt
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter

    HAS_TENSORBOARD = True
except ImportError:
    SummaryWriter = None  # type: ignore[assignment]
    HAS_TENSORBOARD = False


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
ORDINAL_DIR = ROOT_DIR / "stage3_Ordinal Classification"
for p in (ROOT_DIR, ORDINAL_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config_ordinal import OrdinalStage3Cfg, load_ordinal_stage3_cfg  # noqa: E402
from dataset_ordinal import build_loaders  # noqa: E402
from models_contrast.config_contrast import load_contrast_cfg  # noqa: E402
from models_contrast.model_stage3_contrast import Stage3BackboneContrastModel  # noqa: E402
from stage1.utils import set_seed  # noqa: E402
from unit_ordinal import (  # noqa: E402
    OrdinalBCELoss,
    calibrate_thresholds_from_probs,
    compute_auto_pos_weight,
    is_better,
    load_checkpoint,
    logits_to_expected_indices,
    make_confusion_matrix,
    ordinal_metrics,
    probs_to_label_indices,
    save_checkpoint,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Contrast ViT ordinal training")
    parser.add_argument(
        "--ordinal_config",
        type=str,
        default=str(ORDINAL_DIR / "stage3_ordinal_config.yaml"),
        help="Ordinal config reused for data, loss, optimizer, metrics, and training hyperparameters.",
    )
    parser.add_argument(
        "--contrast_config",
        type=str,
        default=str(THIS_DIR / "contrast_config.yaml"),
        help="Contrast model config for the ViT backbone and train/freeze policy.",
    )
    parser.add_argument("--resume-last", action="store_true", help="Resume from contrast ordinal last checkpoint")
    return parser.parse_args()


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((ROOT_DIR / p).resolve())


def set_contrast_train_mode(model: Stage3BackboneContrastModel) -> None:
    model.train()
    if not any(p.requires_grad for p in model.backbone.parameters()):
        model.backbone.eval()
    model.ordinal_head.train()


def make_optimizer(cfg: OrdinalStage3Cfg, model: Stage3BackboneContrastModel) -> torch.optim.Optimizer:
    if cfg.optimizer != "adamw":
        raise ValueError(f"Unsupported optimizer: {cfg.optimizer}. Use adamw.")
    params = model.trainable_parameters()
    if not params:
        raise RuntimeError("No trainable parameters. Check models_contrast/contrast_config.yaml policy.")
    return optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)


def make_loss(cfg: OrdinalStage3Cfg, train_labels: np.ndarray, device: torch.device) -> OrdinalBCELoss:
    if cfg.loss != "coral_bce":
        raise ValueError(f"Unsupported loss: {cfg.loss}. Use coral_bce.")
    pos_weight: Optional[torch.Tensor]
    if cfg.pos_weight == "none":
        pos_weight = None
    elif cfg.pos_weight == "auto":
        pos_weight = compute_auto_pos_weight(train_labels, cfg.num_classes).to(device)
    else:
        pos_weight = torch.tensor(list(cfg.pos_weight), dtype=torch.float32, device=device)
    if pos_weight is not None and cfg.pos_weight_max is not None:
        pos_weight = torch.clamp(pos_weight, max=float(cfg.pos_weight_max))
    if pos_weight is not None:
        vals = [round(float(x), 4) for x in pos_weight.detach().cpu()]
        print(f"[ContrastOrdinal] auto pos_weight: {vals}")
    return OrdinalBCELoss(num_classes=cfg.num_classes, pos_weight=pos_weight)


def train_one_epoch(
    *,
    model: Stage3BackboneContrastModel,
    loader,
    criterion: OrdinalBCELoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    grad_clip: float,
    accumulation_steps: int,
    use_amp: bool,
    scaler: Optional[Any],
) -> float:
    set_contrast_train_mode(model)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    n_batches = 0
    params = model.trainable_parameters()
    pbar = tqdm(loader, desc=f"Epoch {epoch + 1} [contrast train]")

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels) / accumulation_steps
            if torch.isnan(loss):
                continue
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
        else:
            logits = model(images)
            loss = criterion(logits, labels) / accumulation_steps
            if torch.isnan(loss):
                continue
            loss.backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item()) * accumulation_steps
        n_batches += 1
        pbar.set_postfix({"loss": f"{float(loss.item()) * accumulation_steps:.4f}"})

    if n_batches and len(loader) % accumulation_steps != 0:
        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params, max_norm=grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return total_loss / n_batches if n_batches else float("inf")


@torch.no_grad()
def evaluate(
    *,
    model: Stage3BackboneContrastModel,
    loader,
    criterion: OrdinalBCELoss,
    device: torch.device,
    num_classes: int,
    label_offset: int,
    desc: str,
    collect_rows: bool = False,
    thresholds: Optional[np.ndarray] = None,
    calibrate_thresholds: bool = False,
    threshold_min: float = 0.3,
    threshold_max: float = 0.9,
    threshold_steps: int = 13,
) -> tuple[float, Dict[str, float], Dict[str, Any], Optional[pd.DataFrame]]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    y_true_chunks: list[np.ndarray] = []
    expected_chunks: list[np.ndarray] = []
    prob_chunks: list[np.ndarray] = []

    for images, labels in tqdm(loader, desc=desc):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, labels)
        expected = logits_to_expected_indices(logits)
        probs = torch.sigmoid(logits)
        total_loss += float(loss.item())
        n_batches += 1
        y_true_chunks.append(labels.detach().cpu().numpy())
        expected_chunks.append(expected.detach().cpu().numpy())
        prob_chunks.append(probs.detach().cpu().numpy())

    avg_loss = total_loss / n_batches if n_batches else float("inf")
    if not y_true_chunks:
        metrics = {"accuracy": 0.0, "macro_f1": 0.0, "mae": 0.0, "rmse": 0.0, "qwk": 0.0}
        return avg_loss, metrics, {"confusion_matrix": []}, None

    y_true = np.concatenate(y_true_chunks).astype(np.int64, copy=False)
    expected_idx = np.concatenate(expected_chunks).astype(np.float32, copy=False)
    probs_np = np.concatenate(prob_chunks).astype(np.float32, copy=False)
    if calibrate_thresholds:
        used_thresholds, metrics = calibrate_thresholds_from_probs(
            y_true,
            probs_np,
            num_classes=num_classes,
            threshold_min=threshold_min,
            threshold_max=threshold_max,
            threshold_steps=threshold_steps,
        )
        y_pred = probs_to_label_indices(probs_np, used_thresholds)
    else:
        used_thresholds = (
            np.asarray(thresholds, dtype=np.float32)
            if thresholds is not None
            else np.full(int(num_classes) - 1, 0.5, dtype=np.float32)
        )
        y_pred = probs_to_label_indices(probs_np, used_thresholds)
        metrics = ordinal_metrics(y_true, y_pred, num_classes=num_classes)

    extra = {
        "confusion_matrix": make_confusion_matrix(y_true, y_pred, num_classes=num_classes),
        "thresholds": [float(x) for x in used_thresholds.tolist()],
        "threshold_calibrated": bool(calibrate_thresholds),
    }

    pred_df: Optional[pd.DataFrame] = None
    if collect_rows:
        pred_df = pd.DataFrame(
            {
                "true_idx": y_true,
                "true_score": y_true + int(label_offset),
                "pred_idx": y_pred,
                "pred_score": y_pred + int(label_offset),
                "expected_score": expected_idx + float(label_offset),
            }
        )
        for i in range(int(num_classes) - 1):
            pred_df[f"prob_score_gt_{i + int(label_offset)}"] = probs_np[:, i]
    return avg_loss, metrics, extra, pred_df


def checkpoint_meta(cfg: OrdinalStage3Cfg, ordinal_config: str, contrast_config: str) -> Dict[str, Any]:
    return {
        "ordinal_config": os.path.abspath(ordinal_config),
        "contrast_config": os.path.abspath(contrast_config),
        "num_classes": cfg.num_classes,
        "label_offset": cfg.label_offset,
        "model_type": "contrast_vit_ordinal",
        "uses_stage2_concepts": False,
        "calibrate_thresholds": cfg.calibrate_thresholds,
        "threshold_min": cfg.threshold_min,
        "threshold_max": cfg.threshold_max,
        "threshold_steps": cfg.threshold_steps,
        "pos_weight_max": cfg.pos_weight_max,
    }


def main() -> None:
    args = parse_args()
    cfg = load_ordinal_stage3_cfg(args.ordinal_config)
    cc = load_contrast_cfg(args.contrast_config)
    set_seed(cfg.seed)

    if int(cc.num_classes) != int(cfg.num_classes):
        print(
            f"[ContrastOrdinal] contrast_config num_classes={cc.num_classes} differs from "
            f"ordinal_config num_classes={cfg.num_classes}; using ordinal_config."
        )

    train_csv = resolve_path(cfg.train_csv)
    val_csv = resolve_path(cfg.val_csv)
    test_csv = resolve_path(cfg.test_csv)
    save_dir = resolve_path("./checkpoints_contrast")
    log_dir = resolve_path("./logs_contrast")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    if cfg.save_config_snapshot:
        for src, dst_name in (
            (args.ordinal_config, "stage3_ordinal_config_snapshot.yaml"),
            (args.contrast_config, "contrast_config_snapshot.yaml"),
        ):
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(save_dir, dst_name))

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"[ContrastOrdinal] device={device}")
    print(f"[ContrastOrdinal] train={train_csv}")
    print(f"[ContrastOrdinal] val={val_csv}")
    print(f"[ContrastOrdinal] test={test_csv}")
    print(f"[ContrastOrdinal] backbone={cc.backbone} pretrained={cc.pretrained}")
    print(f"[ContrastOrdinal] train_backbone={cc.train_backbone} train_head={cc.train_classifier}")

    train_loader, val_loader, test_loader, train_ds = build_loaders(
        train_csv,
        val_csv,
        test_csv,
        image_path_col=cfg.image_path_col,
        label_col=cfg.label_col,
        label_offset=cfg.label_offset,
        num_classes=cfg.num_classes,
        images_dir=cfg.images_dir,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        use_color_jitter=cfg.use_color_jitter,
        drop_missing_images=cfg.drop_missing_images,
        persistent_workers=cfg.persistent_workers,
        encoding=cfg.input_encoding.strip() or None,
    )

    model = Stage3BackboneContrastModel(
        backbone_name=cc.backbone,
        pretrained=cc.pretrained,
        num_beauty_classes=cfg.num_classes,
        beauty_hidden_dim=cc.beauty_hidden_dim,
        beauty_dropout=cc.beauty_dropout,
    ).to(device)
    model.apply_train_policy(train_backbone=cc.train_backbone, train_classifier=cc.train_classifier)

    criterion = make_loss(cfg, train_ds.labels, device)
    optimizer = make_optimizer(cfg, model)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.lr_plateau_factor,
        patience=cfg.lr_plateau_patience,
        min_lr=cfg.lr_plateau_min,
    )
    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    best_path = os.path.join(save_dir, "contrast_ordinal_best.pth")
    last_path = os.path.join(save_dir, "contrast_ordinal_last.pth")
    metrics_log_path = os.path.join(log_dir, "contrast_ordinal_metrics.csv")
    writer = None
    if cfg.use_tensorboard and HAS_TENSORBOARD:
        writer = SummaryWriter(log_dir=os.path.join(log_dir, "tensorboard_ordinal"))

    start_epoch = 0
    best_qwk = float("-inf")
    best_loss = float("inf")
    bad_epochs = 0
    if (args.resume_last or cfg.resume_from_last) and os.path.isfile(last_path):
        ckpt = load_checkpoint(
            last_path,
            model=model,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
        )
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        old_metrics = ckpt.get("metrics", {}) or {}
        best_qwk = float(old_metrics.get("best_qwk", old_metrics.get("qwk", best_qwk)))
        best_loss = float(old_metrics.get("best_loss", old_metrics.get("loss", best_loss)))
        bad_epochs = int(old_metrics.get("bad_epochs", 0))
        print(f"[ContrastOrdinal] resumed from {last_path}, next epoch={start_epoch + 1}")

    rows: list[Dict[str, Any]] = []
    meta = checkpoint_meta(cfg, args.ordinal_config, args.contrast_config)
    try:
        for epoch in range(start_epoch, cfg.epochs):
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                grad_clip=cfg.grad_clip,
                accumulation_steps=cfg.accumulation_steps,
                use_amp=use_amp,
                scaler=scaler,
            )
            val_loss, val_metrics, val_extra, _ = evaluate(
                model=model,
                loader=val_loader,
                criterion=criterion,
                device=device,
                num_classes=cfg.num_classes,
                label_offset=cfg.label_offset,
                desc="[contrast val]",
                calibrate_thresholds=cfg.calibrate_thresholds,
                threshold_min=cfg.threshold_min,
                threshold_max=cfg.threshold_max,
                threshold_steps=cfg.threshold_steps,
            )
            scheduler.step(val_loss)
            qwk = float(val_metrics["qwk"])
            improved = is_better(qwk, val_loss, best_qwk, best_loss, cfg.qwk_tolerance)
            if improved:
                best_qwk = qwk
                best_loss = val_loss
                bad_epochs = 0
            else:
                bad_epochs += 1

            lr_now = float(optimizer.param_groups[0]["lr"])
            row = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": lr_now,
                "bad_epochs": bad_epochs,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            for i, thr in enumerate(val_extra.get("thresholds") or [], start=1):
                row[f"threshold_{i}"] = float(thr)
            rows.append(row)
            pd.DataFrame(rows).to_csv(metrics_log_path, index=False, encoding="utf-8-sig")

            print(
                f"[ContrastOrdinal] Epoch {epoch + 1}/{cfg.epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"QWK={val_metrics['qwk']:.4f} acc={val_metrics['accuracy']:.4f} "
                f"MAE={val_metrics['mae']:.4f} lr={lr_now:.2e}"
            )

            if writer is not None:
                writer.add_scalar("Loss/Train", train_loss, epoch)
                writer.add_scalar("Loss/Val", val_loss, epoch)
                writer.add_scalar("Metrics/QWK", val_metrics["qwk"], epoch)
                writer.add_scalar("Metrics/Accuracy", val_metrics["accuracy"], epoch)
                writer.add_scalar("Metrics/MAE", val_metrics["mae"], epoch)
                writer.add_scalar("LR", lr_now, epoch)

            ck_metrics = {
                "loss": val_loss,
                **val_metrics,
                "best_qwk": best_qwk,
                "best_loss": best_loss,
                "bad_epochs": bad_epochs,
                "thresholds": val_extra.get("thresholds"),
            }
            if improved:
                save_checkpoint(
                    best_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=ck_metrics,
                    cfg_meta=meta,
                    scaler=scaler,
                    kind="best",
                )
                write_json(
                    os.path.join(log_dir, "contrast_ordinal_best_val.json"),
                    {"epoch": epoch + 1, "metrics": ck_metrics, "extra": val_extra},
                )
                print(f"[ContrastOrdinal] best -> {best_path}")
            save_checkpoint(
                last_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                metrics=ck_metrics,
                cfg_meta=meta,
                scaler=scaler,
                kind="last",
            )

            if cfg.save_every_epochs > 0 and (epoch + 1) % cfg.save_every_epochs == 0:
                save_checkpoint(
                    os.path.join(save_dir, f"contrast_ordinal_epoch{epoch + 1:04d}.pth"),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics=ck_metrics,
                    cfg_meta=meta,
                    scaler=scaler,
                    kind="epoch",
                )

            if cfg.early_stop_enabled and bad_epochs >= cfg.early_stop_patience:
                print(f"[ContrastOrdinal] early stop after {bad_epochs} bad epochs")
                break
    finally:
        if writer is not None:
            writer.close()

    if os.path.isfile(best_path):
        best_ckpt = load_checkpoint(best_path, model=model, device=device)
    else:
        best_ckpt = {}
    best_thresholds = None
    if isinstance(best_ckpt, dict):
        best_metrics = best_ckpt.get("metrics", {}) or {}
        if best_metrics.get("thresholds") is not None:
            best_thresholds = np.asarray(best_metrics["thresholds"], dtype=np.float32)

    test_loss, test_metrics, test_extra, test_preds = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        desc="[contrast test]",
        collect_rows=True,
        thresholds=best_thresholds,
    )
    test_payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "loss": test_loss,
        "metrics": test_metrics,
        "extra": test_extra,
        "checkpoint": best_path,
    }
    write_json(os.path.join(log_dir, "contrast_ordinal_test_metrics.json"), test_payload)
    if test_preds is not None:
        test_preds.to_csv(os.path.join(log_dir, "contrast_ordinal_test_predictions.csv"), index=False, encoding="utf-8-sig")
    print(
        f"[ContrastOrdinal] TEST loss={test_loss:.4f} QWK={test_metrics['qwk']:.4f} "
        f"acc={test_metrics['accuracy']:.4f} MAE={test_metrics['mae']:.4f}"
    )
    print(f"[ContrastOrdinal] best_path={best_path}")
    print(f"[ContrastOrdinal] last_path={last_path}")


if __name__ == "__main__":
    main()
