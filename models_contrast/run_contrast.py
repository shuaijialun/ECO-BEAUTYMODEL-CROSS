"""
对照实验训练脚本：Backbone + 分类头（不使用 Stage3 概念瓶颈）。

复用：
- 数据层与增强：stage3/data_stage3.py
- 训练/验证循环：stage3/trainer_stage3.py（train_epoch / validate）
- 配置中的数据与训练超参：stage3/stage3_config.yaml

新增：
- 模型结构与层策略：models_contrast/model_stage3_contrast.py + models_contrast/config_contrast.py

用法：
  python models_contrast/run_contrast.py --stage3_config stage3/stage3_config.yaml --contrast_config models_contrast/contrast_config.yaml
"""

from __future__ import annotations

import argparse
import datetime
import os
import shutil
import sys
from typing import Any, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

try:
    from torch.utils.tensorboard import SummaryWriter

    HAS_TENSORBOARD = True
except ImportError:
    SummaryWriter = None  # type: ignore[assignment]
    HAS_TENSORBOARD = False

# 允许从子目录直接运行
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models_contrast.config_contrast import load_contrast_cfg
from models_contrast.model_stage3_contrast import Stage3BackboneContrastModel
from stage3.config_stage3 import load_stage3_cfg
from stage3.data_stage3 import (
    build_stage3_image_loaders,
    build_stage3_image_loaders_from_indices,
    collect_paths_labels_from_dataframe,
    load_master_dataframe_for_kfold,
    prepare_stage3_train_val_paths,
)
from stage3.trainer_stage3 import train_epoch, validate


def save_ckpt(
    path: str,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    val_loss: float,
    val_acc: float,
    val_qwk: float,
    meta: Dict[str, Any],
) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if hasattr(scheduler, "state_dict") else None,
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "val_qwk": float(val_qwk),
            "meta": dict(meta),
        },
        path,
    )


def _dual_metric_is_better(
    qwk: float,
    va_loss: float,
    best_qwk: float,
    best_loss: float,
    qwk_tol: float,
) -> tuple[bool, str]:
    """
    对齐 stage3/run_stage3.py：用于是否保存 best。
    1) QWK > best_qwk + tol
    2) |QWK-best_qwk|<=tol 且 val_loss < best_loss
    """
    tol = float(qwk_tol)
    if best_loss == float("inf") and best_qwk == float("-inf"):
        return True, "init"
    if qwk > best_qwk + tol:
        return True, "qwk_up"
    if abs(qwk - best_qwk) <= tol and va_loss < best_loss:
        return True, "qwk_flat_loss_down"
    return False, ""


def main() -> None:
    ap = argparse.ArgumentParser(description="对照模型训练：Backbone + 分类头（复用 stage3 数据层）")
    ap.add_argument("--stage3_config", type=str, default=os.path.join("stage3", "stage3_config.yaml"))
    ap.add_argument(
        "--contrast_config",
        type=str,
        default=os.path.join("models_contrast", "contrast_config.yaml"),
    )
    ap.add_argument(
        "--save_dir",
        type=str,
        default="./checkpoints_contrast",
        help="对照模型权重输出目录（默认 ./checkpoints_contrast）",
    )
    ap.add_argument(
        "--log_dir",
        type=str,
        default="./logs_contrast",
        help="对照模型日志输出目录（默认 ./logs_contrast）",
    )
    ap.add_argument(
        "--resume_last",
        action="store_true",
        help="若存在 last.pth 则从断点续训（仅对照模型目录）",
    )
    args = ap.parse_args()

    s3 = load_stage3_cfg(args.stage3_config)
    cc = load_contrast_cfg(args.contrast_config)

    device = torch.device(s3.device if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    tb_root = os.path.join(args.log_dir, "tensorboard")
    if not HAS_TENSORBOARD:
        print("⚠️ logs_contrast/tensorboard 未启用：未安装 tensorboard。可执行: pip install tensorboard")
    else:
        print(f"[Contrast] TensorBoard 根目录: {tb_root} （查看: tensorboard --logdir {tb_root}）")

    # 记录配置快照，便于复现
    try:
        shutil.copy2(args.stage3_config, os.path.join(args.save_dir, "stage3_config_snapshot.yaml"))
    except OSError:
        pass
    try:
        shutil.copy2(args.contrast_config, os.path.join(args.save_dir, "contrast_config_snapshot.yaml"))
    except OSError:
        pass

    txt_path = os.path.join(args.log_dir, "experiment_contrast.txt")

    def train_one_fold(*, fold_tag: str, train_loader, val_loader, fold_id: int) -> tuple[float, float, float]:
        tb_writer = None
        if HAS_TENSORBOARD:
            tb_fold_dir = os.path.join(tb_root, f"fold{fold_id}")
            os.makedirs(tb_fold_dir, exist_ok=True)
            tb_writer = SummaryWriter(log_dir=tb_fold_dir)
            print(f"  [{fold_tag}] TensorBoard -> {tb_fold_dir}")

        model = Stage3BackboneContrastModel(
            backbone_name=cc.backbone,
            pretrained=cc.pretrained,
            num_beauty_classes=cc.num_classes,
            beauty_hidden_dim=cc.beauty_hidden_dim,
            beauty_dropout=cc.beauty_dropout,
        ).to(device)
        model.apply_train_policy(train_backbone=cc.train_backbone, train_classifier=cc.train_classifier)

        criterion = nn.CrossEntropyLoss(label_smoothing=float(getattr(s3, "ce_label_smoothing", 0.0)))
        optimizer = optim.AdamW(model.parameters(), lr=float(s3.lr), weight_decay=float(s3.weight_decay))
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(s3.lr_plateau_factor),
            patience=int(s3.lr_plateau_patience),
            min_lr=float(s3.lr_plateau_min),
        )

        best_qwk = float("-inf")
        best_loss = float("inf")
        # 早停棘轮：与 dual-best 解耦（对齐 stage3）
        absolute_lowest_loss = float("inf")
        absolute_best_qwk = float("-inf")
        early_stop_counter = 0
        es_patience = int(s3.early_stop_patience) if bool(s3.early_stop_enabled) else 0
        start_epoch = 0

        best_path = os.path.join(args.save_dir, f"contrast_fold{fold_id}_best.pth")
        last_path = os.path.join(args.save_dir, f"contrast_fold{fold_id}_last.pth")

        if args.resume_last and os.path.isfile(last_path):
            ckpt = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            sd = ckpt.get("scheduler_state_dict")
            if isinstance(sd, dict):
                scheduler.load_state_dict(sd)
            start_epoch = int(ckpt.get("epoch", -1)) + 1
            meta_prev = ckpt.get("meta", {}) if isinstance(ckpt.get("meta", {}), dict) else {}
            best_qwk = float(meta_prev.get("best_qwk", best_qwk))
            best_loss = float(meta_prev.get("best_loss", best_loss))
            absolute_lowest_loss = float(meta_prev.get("es_absolute_lowest_loss", best_loss))
            absolute_best_qwk = float(meta_prev.get("es_absolute_best_qwk", best_qwk))
            early_stop_counter = int(meta_prev.get("early_stop_num_bad_epochs", 0))
            print(f"[Contrast] [{fold_tag}] 断点续训 -> start_epoch={start_epoch+1}/{s3.epochs}")

        with open(txt_path, "a", encoding="utf-8") as f:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write(
                f"\n[{ts}] Contrast {fold_tag} start | stage3_config={args.stage3_config} | contrast_config={args.contrast_config} | device={device}\n"
            )

        try:
            for epoch in range(start_epoch, int(s3.epochs)):
                tr_loss = train_epoch(
                    model=model,
                    dataloader=train_loader,
                    criterion=criterion,
                    optimizer=optimizer,
                    device=device,
                    epoch=epoch,
                    grad_clip=float(s3.grad_clip),
                    scaler=None,
                    use_amp=False,
                    accumulation_steps=int(s3.accumulation_steps),
                )
                va_loss, va_acc, vm = validate(model, val_loader, criterion, device, num_classes=int(s3.num_classes))
                scheduler.step(va_loss)
                qwk = float(vm.get("qwk", 0.0))
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"  [{fold_tag}] Epoch {epoch+1}/{s3.epochs} | "
                    f"train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_acc={va_acc:.4f} | "
                    f"Macro-F1={vm['macro_f1']:.4f} QWK={vm['qwk']:.4f} MAE={vm['mae']:.4f} RMSE={vm['rmse']:.4f} R²={vm['r2']:.4f} | "
                    f"lr={lr_now:.2e}"
                )
                with open(txt_path, "a", encoding="utf-8") as f:
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    f.write(
                        f"[{ts}] {fold_tag} Epoch {epoch+1}/{s3.epochs} "
                        f"train_loss={tr_loss:.6f} val_loss={va_loss:.6f} val_acc={va_acc:.6f} "
                        f"macro_f1={vm['macro_f1']:.6f} qwk={vm['qwk']:.6f} mae={vm['mae']:.6f} rmse={vm['rmse']:.6f} r2={vm['r2']:.6f} "
                        f"lr={lr_now:.8f}\n"
                    )

                if tb_writer is not None:
                    tb_writer.add_scalar("Loss/Train", tr_loss, epoch)
                    tb_writer.add_scalar("Loss/Val", va_loss, epoch)
                    tb_writer.add_scalar("Metrics/Val_Acc", va_acc, epoch)
                    tb_writer.add_scalar("Metrics/MacroF1", float(vm["macro_f1"]), epoch)
                    tb_writer.add_scalar("Metrics/QWK", float(vm["qwk"]), epoch)
                    tb_writer.add_scalar("Metrics/MAE", float(vm["mae"]), epoch)
                    tb_writer.add_scalar("Metrics/RMSE", float(vm["rmse"]), epoch)
                    tb_writer.add_scalar("Metrics/R2", float(vm["r2"]), epoch)
                    tb_writer.add_scalar("R2/Val", float(vm["r2"]), epoch)
                    tb_writer.add_scalar("LR", float(lr_now), epoch)

                # 早停棘轮：先记录“是否创全局新低/新高”，并更新棘轮（对齐 stage3）
                prev_abs_loss = absolute_lowest_loss
                prev_abs_qwk = absolute_best_qwk
                loss_improved = va_loss < absolute_lowest_loss
                qwk_improved = qwk > absolute_best_qwk
                if loss_improved:
                    absolute_lowest_loss = va_loss
                if qwk_improved:
                    absolute_best_qwk = qwk

                prev_best_qwk = best_qwk
                prev_best_loss = best_loss
                is_best, reason = _dual_metric_is_better(
                    qwk,
                    va_loss,
                    best_qwk,
                    best_loss,
                    float(s3.early_stop_qwk_tolerance),
                )

                stop = False
                if is_best:
                    if reason == "qwk_up":
                        print(
                            f"    [best] QWK 创新高: {prev_best_qwk:.4f} -> {qwk:.4f} "
                            f"(tol={float(s3.early_stop_qwk_tolerance)})"
                        )
                    elif reason == "qwk_flat_loss_down":
                        print(
                            f"    [best] QWK 持平({qwk:.4f})，val_loss 下降: "
                            f"{prev_best_loss:.4f} -> {va_loss:.4f}"
                        )
                    elif reason == "init":
                        print(f"    [best] 首轮基准 QWK={qwk:.4f} val_loss={va_loss:.4f}")
                    best_qwk = qwk
                    best_loss = va_loss
                    early_stop_counter = 0
                elif es_patience > 0:
                    if loss_improved or qwk_improved:
                        early_stop_counter = 0
                        parts: list[str] = []
                        if loss_improved:
                            if prev_abs_loss < float("inf"):
                                parts.append(
                                    f"val_loss 全局新低 ({va_loss:.4f} < {prev_abs_loss:.4f})"
                                )
                            else:
                                parts.append(f"val_loss 首记 ({va_loss:.4f})")
                        if qwk_improved:
                            if prev_abs_qwk > float("-inf"):
                                parts.append(f"QWK 全局新高 ({qwk:.4f} > {prev_abs_qwk:.4f})")
                            else:
                                parts.append(f"QWK 首记 ({qwk:.4f})")
                        print(f"    早停计数已清零（{'；'.join(parts)}）")
                    else:
                        early_stop_counter += 1
                        print(
                            f"    早停计数: {early_stop_counter}/{es_patience} "
                            f"（未创全局最低 val_loss 且未创全局最高 QWK）"
                        )
                        if early_stop_counter >= es_patience:
                            stop = True

                if is_best:
                    save_ckpt(
                        best_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        val_loss=va_loss,
                        val_acc=va_acc,
                        val_qwk=qwk,
                        meta={
                            "kind": "best",
                            "fold_id": fold_id,
                            "fold_tag": fold_tag,
                            "best_qwk": best_qwk,
                            "best_loss": best_loss,
                            "early_stop_metric": "qwk_loss_dual",
                            "early_stop_num_bad_epochs": early_stop_counter,
                            "es_absolute_lowest_loss": absolute_lowest_loss,
                            "es_absolute_best_qwk": absolute_best_qwk,
                            "stage3_config": args.stage3_config,
                            "contrast_config": args.contrast_config,
                        },
                    )
                    print(
                        f"  ✅ [{fold_tag}] best -> {best_path} (QWK={best_qwk:.4f} val_loss={best_loss:.4f})"
                    )

                save_ckpt(
                    last_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    val_loss=va_loss,
                    val_acc=va_acc,
                    val_qwk=qwk,
                    meta={
                        "kind": "last",
                        "fold_id": fold_id,
                        "fold_tag": fold_tag,
                        "best_qwk": best_qwk,
                        "best_loss": best_loss,
                        "early_stop_metric": "qwk_loss_dual",
                        "early_stop_num_bad_epochs": early_stop_counter,
                        "es_absolute_lowest_loss": absolute_lowest_loss,
                        "es_absolute_best_qwk": absolute_best_qwk,
                        "stage3_config": args.stage3_config,
                        "contrast_config": args.contrast_config,
                    },
                )

                if stop:
                    print(
                        f"    早停：连续 {es_patience} 个 epoch 未出现全局新低 val_loss 且未出现全局新高 QWK。"
                    )
                    break
        finally:
            if tb_writer is not None:
                tb_writer.close()

        return float(best_qwk), float(best_loss), float(va_acc)

    # --- K 折：复用 stage3 的划分方式 ---
    df_master = load_master_dataframe_for_kfold(
        s3.csv_path,
        s3.train_csv,
        s3.val_csv,
        s3.image_path_col,
        s3.label_col,
    )
    all_paths, y = collect_paths_labels_from_dataframe(
        df_master,
        images_dir=s3.images_dir,
        path_col=s3.image_path_col,
        label_col=s3.label_col,
        num_classes=s3.num_classes,
        label_offset=s3.label_offset,
        drop_missing_images=s3.drop_missing_images,
    )
    n = len(y)
    if n < int(s3.k_folds):
        raise ValueError(f"样本数 {n} 小于折数 k_folds={s3.k_folds}")
    X_idx = np.arange(n)
    y_arr = np.asarray(y, dtype=np.int64)

    from sklearn.model_selection import StratifiedKFold

    splitter = StratifiedKFold(n_splits=int(s3.k_folds), shuffle=True, random_state=int(s3.seed))
    fold_results: list[tuple[int, float, float, float]] = []

    for fold_id, (train_idx, val_idx) in enumerate(splitter.split(X_idx, y_arr), start=1):
        fold_tag = f"Fold {fold_id}/{s3.k_folds}"
        print("=" * 60)
        print(fold_tag)
        print("=" * 60)
        train_loader, val_loader = build_stage3_image_loaders_from_indices(
            all_paths,
            y_arr,
            train_idx=np.asarray(train_idx),
            val_idx=np.asarray(val_idx),
            batch_size=s3.batch_size,
            num_workers=s3.num_workers,
            use_color_jitter=s3.use_color_jitter,
            persistent_workers=s3.persistent_workers,
        )
        bq, bl, ba = train_one_fold(fold_tag=fold_tag, train_loader=train_loader, val_loader=val_loader, fold_id=fold_id)
        fold_results.append((fold_id, bq, bl, ba))
        print(f"  [{fold_tag}] 结束 best_QWK={bq:.4f} best_acc={ba:.4f} best_loss={bl:.4f}")

    qwks = [r[1] for r in fold_results]
    losses = [r[2] for r in fold_results]
    accs = [r[3] for r in fold_results]
    summary = (
        f"[Contrast] {s3.k_folds}-Fold 汇总: "
        f"QWK mean={float(np.mean(qwks)):.4f} std={float(np.std(qwks)):.4f} | "
        f"acc mean={float(np.mean(accs)):.4f} std={float(np.std(accs)):.4f} | "
        f"loss mean={float(np.mean(losses)):.4f}"
    )
    print("=" * 60)
    print(summary)
    for fid, bq, bl, ba in fold_results:
        print(f"  Fold {fid}: best_QWK={bq:.4f} best_acc={ba:.4f} best_loss={bl:.4f}")
    print("=" * 60)

    cv_summary_path = os.path.join(args.log_dir, "contrast_cv_summary.txt")
    with open(cv_summary_path, "w", encoding="utf-8") as f:
        f.write(summary + "\n")
        for fid, bq, bl, ba in fold_results:
            f.write(f"Fold {fid}: best_qwk={bq:.6f} best_acc={ba:.6f} best_loss={bl:.6f}\n")
    with open(txt_path, "a", encoding="utf-8") as f:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"[{ts}] {summary}\n")
        f.write(f"  明细已写入: {cv_summary_path}\n")


if __name__ == "__main__":
    main()

