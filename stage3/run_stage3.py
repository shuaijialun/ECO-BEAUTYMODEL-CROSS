"""
阶段三：Concept Bottleneck Model

图像 → 阶段二冻结 backbone + 11 指标头 → 11 维概念 → 可训练 beauty_classifier（五分类）。
*_best.pth：双指标择优（QWK 超 tolerance 提升，或 QWK 持平且 val_loss 下降）。
早停计数：本 epoch 若 val_loss 创「全局最低」或 QWK 创「全局最高」（与 dual-best 解耦的棘轮），满足其一即清零；否则累加。

用法：python stage3/run_stage3.py --config stage3/stage3_config.yaml
"""

from __future__ import annotations

import argparse
import datetime
import os
import shutil
import sys

import numpy as np
import torch

try:
    from torch.utils.tensorboard import SummaryWriter

    HAS_TENSORBOARD = True
except ImportError:
    SummaryWriter = None  # type: ignore[misc, assignment]
    HAS_TENSORBOARD = False
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

ROOT_DIR = os.path.dirname(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.utils import set_seed  # noqa: E402
from stage3.config_stage3 import Stage3Cfg, load_stage3_cfg  # noqa: E402
from stage3.data_stage3 import (  # noqa: E402
    build_stage3_image_loaders,
    build_stage3_image_loaders_from_indices,
    collect_paths_labels_from_dataframe,
    load_master_dataframe_for_kfold,
    prepare_stage3_train_val_paths,
)
from stage3.model_stage3 import Stage3ConceptBottleneckModel  # noqa: E402
from stage3.trainer_stage3 import (  # noqa: E402
    collect_val_predictions,
    load_stage3_training_state,
    save_stage3_checkpoint,
    save_stage3_confusion_matrix_png,
    train_epoch,
    validate,
)


def _resolve_holdout_split_mode(cfg: Stage3Cfg) -> tuple[bool, bool]:
    if cfg.k_folds != 1:
        return False, False
    if cfg.auto_split_from_csv:
        return True, False
    tr_ok = os.path.isfile(cfg.train_csv)
    va_ok = os.path.isfile(cfg.val_csv)
    if tr_ok and va_ok:
        return False, False
    if os.path.isfile(cfg.csv_path):
        if not tr_ok and not va_ok:
            return True, True
        raise FileNotFoundError(
            "auto_split_from_csv=false 时需要同时存在 train_csv 与 val_csv；"
            f"当前 train 存在={tr_ok}, val 存在={va_ok}。若只使用总表，请设 auto_split_from_csv: true。"
        )
    raise FileNotFoundError(
        "单次训练未找到总表 csv_path，且 train_csv/val_csv 不完整。请配置 data.csv_path 或提供 train/val CSV。"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage3 Concept Bottleneck 生态美五分类")
    p.add_argument("--config", type=str, default="stage3/stage3_config.yaml")
    p.add_argument(
        "--resume-last",
        action="store_true",
        help="从当前任务对应的 *_last.pth 续训（等价 YAML resume_stage3_from_last；不再交互询问）",
    )
    p.add_argument(
        "--non-interactive",
        action="store_true",
        help="禁止交互：存在断点时不询问，未显式指定续训则从头训练（适合脚本/后台）",
    )
    return p.parse_args()


def _want_resume_from_last(
    last_path: str,
    fold_tag: str,
    *,
    resume_explicit: bool,
    non_interactive: bool,
) -> bool:
    """显式要求续训则直接 True；否则若存在 last 检查点则在终端询问（默认否）。"""
    if resume_explicit:
        return True
    if not os.path.isfile(last_path):
        return False
    if non_interactive or not sys.stdin.isatty():
        print(
            f"  [{fold_tag}] 存在断点但未续训（非交互）。"
            f"续训请使用: --resume-last 或 train.resume_stage3_from_last: true"
        )
        print(f"    {last_path}")
        return False
    try:
        ans = input(
            f"  [{fold_tag}] 检测到断点文件，是否从此继续训练？\n    {last_path}\n  [y/N] "
        ).strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes", "1", "是")


def _prompt_kfold_resume_once(
    save_dir: str,
    k_folds: int,
    *,
    non_interactive: bool,
) -> bool:
    """K 折：未显式指定续训时，若 save_dir 下存在任意折的 last，则整次 CV 只询问一次。"""
    folds_with_last = [
        k
        for k in range(1, int(k_folds) + 1)
        if os.path.isfile(os.path.join(save_dir, f"stage3_cbm_fold{k}_last.pth"))
    ]
    if not folds_with_last:
        return False
    if non_interactive or not sys.stdin.isatty():
        print(
            "[Stage3] K 折：检测到断点但未续训（非交互）。"
            "续训请使用: --resume-last 或 train.resume_stage3_from_last: true"
        )
        print(f"  存在断点的折: {folds_with_last} | save_dir={save_dir}")
        return False
    try:
        ans = input(
            f"[Stage3] K 折：检测到断点（折 {folds_with_last}），是否在**有断点的折**上续训？[y/N] "
        ).strip().lower()
    except EOFError:
        return False
    return ans in ("y", "yes", "1", "是")


def _epoch_snapshot_path(last_path: str, epoch_one_based: int) -> str:
    d = os.path.dirname(last_path)
    base = os.path.basename(last_path)
    if base.endswith("_last.pth"):
        stem = base[: -len("_last.pth")]
    else:
        stem = os.path.splitext(base)[0]
    return os.path.join(d, f"{stem}_epoch{epoch_one_based:04d}.pth")


def _cm_file_stem_from_fold_tag(fold_tag: str) -> str:
    s = fold_tag.strip()
    if s == "Single split":
        return "single"
    if s.startswith("Fold "):
        rest = s.replace("Fold ", "", 1).strip()
        parts = rest.split("/")
        if parts and parts[0].strip().isdigit():
            return f"fold{parts[0].strip()}"
    import re

    safe = re.sub(r"[^\w]+", "_", s).strip("_")
    return (safe[:64] if safe else "unknown")


def _export_stage3_confusion_matrix(
    model: torch.nn.Module,
    val_loader,
    device: torch.device,
    best_path: str,
    fold_tag: str,
    txt_path: str,
    cfg: Stage3Cfg,
) -> None:
    cm_dir = os.path.dirname(txt_path)
    cm_png = os.path.join(cm_dir, f"stage3_confusion_matrix_{_cm_file_stem_from_fold_tag(fold_tag)}.png")
    try:
        if os.path.isfile(best_path):
            ck_cm = torch.load(best_path, map_location=device, weights_only=False)
            model.load_state_dict(ck_cm["model_state_dict"], strict=True)
        y_t, y_p = collect_val_predictions(model, val_loader, device)
        if len(y_t) > 0:
            save_stage3_confusion_matrix_png(
                y_t,
                y_p,
                num_classes=cfg.num_classes,
                class_names=cfg.class_names,
                save_path=cm_png,
            )
            print(f"  [{fold_tag}] 混淆矩阵（验证集，best 权重）-> {cm_png}")
            with open(txt_path, "a", encoding="utf-8") as tf:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                tf.write(f"[{ts}] {fold_tag} confusion_matrix_png={cm_png}\n")
        else:
            print(f"  ⚠️ [{fold_tag}] 验证集为空，跳过混淆矩阵")
    except OSError as e:
        print(f"  ⚠️ [{fold_tag}] 混淆矩阵保存失败: {e}")
    except Exception as e:
        print(f"  ⚠️ [{fold_tag}] 混淆矩阵导出失败: {e}")


def _dual_metric_is_better(
    qwk: float,
    va_loss: float,
    best_qwk: float,
    best_loss: float,
    qwk_tol: float,
) -> tuple[bool, str]:
    """
    双指标择优（仅用于是否写入 *_best.pth）：
    1) QWK 相对历史 best 提升超过 qwk_tol；
    2) QWK 与 best 差距在 ±qwk_tol 内（视为持平），且 val_loss 低于历史 best_loss。
    首轮（尚无 best）视为有进步。
    早停是否累加计数见训练循环（棘轮：全局最低 val_loss / 全局最高 QWK）。
    """
    tol = float(qwk_tol)
    if best_loss == float("inf") and best_qwk == float("-inf"):
        return True, "init"
    if qwk > best_qwk + tol:
        return True, "qwk_up"
    if abs(qwk - best_qwk) <= tol and va_loss < best_loss:
        return True, "qwk_flat_loss_down"
    return False, ""


def _make_model_and_train_one_fold(
    cfg: Stage3Cfg,
    device: torch.device,
    train_loader,
    val_loader,
    fold_tag: str,
    best_path: str,
    last_path: str,
    txt_path: str,
    args_config: str,
    *,
    resume_stage3_from_last: bool,
    tb_log_dir: str | None,
) -> tuple[float, float, float]:
    model = Stage3ConceptBottleneckModel(
        backbone_name=cfg.backbone,
        pretrained=cfg.pretrained,
        num_metrics=cfg.num_metrics,
        num_beauty_classes=cfg.num_classes,
        beauty_hidden_dim=int(cfg.beauty_hidden_dim),
        beauty_dropout=cfg.beauty_dropout,
    ).to(device)

    ce_kw: dict = {"label_smoothing": float(cfg.ce_label_smoothing)}
    if cfg.ce_class_weights is not None:
        ce_kw["weight"] = torch.tensor(
            list(cfg.ce_class_weights), dtype=torch.float32, device=device
        )
    criterion = nn.CrossEntropyLoss(**ce_kw)
    head_params: list = []
    if hasattr(model, "concept_bn"):
        head_params.extend(list(model.concept_bn.parameters()))
    head_params.extend(list(model.beauty_classifier.parameters()))
    optimizer = optim.AdamW(
        head_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=cfg.lr_plateau_factor,
        patience=cfg.lr_plateau_patience,
        min_lr=cfg.lr_plateau_min,
    )

    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = None
    if use_amp:
        try:
            scaler = torch.amp.GradScaler("cuda")
        except (TypeError, AttributeError):
            from torch.cuda.amp import GradScaler as _LegacyGradScaler

            scaler = _LegacyGradScaler()

    best_acc = -1.0
    best_loss = float("inf")
    best_qwk = float("-inf")
    # 早停专用棘轮：与 dual-best 解耦，避免「长期低于曾绑定在 best 上的 loss」导致计数永不增长
    absolute_lowest_loss = float("inf")
    absolute_best_qwk = float("-inf")
    early_stop_counter = 0
    es_patience = cfg.early_stop_patience if cfg.early_stop_enabled else 0

    start_epoch = 0
    s3_resumed = False
    if resume_stage3_from_last and os.path.isfile(last_path):
        ck_meta = load_stage3_training_state(
            last_path, model, optimizer, scheduler, device, scaler=scaler if use_amp else None
        )
        start_epoch = int(ck_meta["epoch"]) + 1
        best_acc = float(ck_meta.get("best_acc_so_far", best_acc))
        best_loss = float(ck_meta.get("best_loss_so_far", best_loss))
        best_qwk = float(ck_meta.get("best_qwk_so_far", best_qwk))
        if "es_absolute_lowest_loss" in ck_meta:
            absolute_lowest_loss = float(ck_meta["es_absolute_lowest_loss"])
        else:
            _bl = float(ck_meta.get("best_loss_so_far", float("inf")))
            absolute_lowest_loss = _bl if _bl < float("inf") else float("inf")
        if "es_absolute_best_qwk" in ck_meta:
            absolute_best_qwk = float(ck_meta["es_absolute_best_qwk"])
        else:
            _bq = float(ck_meta.get("best_qwk_so_far", float("-inf")))
            absolute_best_qwk = _bq if _bq > float("-inf") else float("-inf")
        prev_meta = ck_meta.get("meta")
        if isinstance(prev_meta, dict) and prev_meta.get("early_stop_metric") == "qwk_loss_dual":
            if "early_stop_num_bad_epochs" in ck_meta:
                early_stop_counter = int(ck_meta["early_stop_num_bad_epochs"])
        else:
            early_stop_counter = 0
            if isinstance(prev_meta, dict) and prev_meta.get("early_stop_metric") not in (
                None,
                "qwk_loss_dual",
            ):
                print(
                    f"  [{fold_tag}] 断点 meta.early_stop_metric={prev_meta.get('early_stop_metric')!r} "
                    f"与当前双指标(qwk_loss_dual)不一致，已重置早停计数。"
                )
            elif not isinstance(prev_meta, dict) and (
                "early_stop_best" in ck_meta or "early_stop_num_bad_epochs" in ck_meta
            ):
                print(
                    f"  [{fold_tag}] 断点无 qwk_loss_dual 早停标记，已重置早停计数。"
                )
        s3_resumed = True
        print(
            f"  [{fold_tag}] 已从阶段三断点续训: {last_path} | 下一轮 epoch {start_epoch + 1}/{cfg.epochs} "
            f"| best_qwk={best_qwk:.4f} best_acc={best_acc:.4f}"
        )
    else:
        if cfg.resume and os.path.isfile(cfg.resume):
            stats = model.load_stage2_weights(cfg.resume, device=device)
            print(f"  [{fold_tag}] 已加载阶段二概念提取器: {cfg.resume} | {stats}")
        else:
            print(f"  ⚠️ [{fold_tag}] 未找到阶段二权重，backbone/指标头随机初始化")

    model.freeze_concept_extractor()

    with open(txt_path, "a", encoding="utf-8") as txt_f:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        txt_f.write(
            f"\n[{ts}] {fold_tag} Concept Bottleneck | config={args_config} | "
            f"num_metrics={cfg.num_metrics} stage2_resume={cfg.resume} | "
            f"s3_resumed_from_last={s3_resumed} | start_epoch={start_epoch}\n"
        )

    if start_epoch >= cfg.epochs:
        print(f"  [{fold_tag}] checkpoint 已覆盖全部 epoch，跳过训练。")
        _export_stage3_confusion_matrix(
            model, val_loader, device, best_path, fold_tag, txt_path, cfg
        )
        return best_acc, best_loss, best_qwk

    tb_writer = None
    if tb_log_dir and HAS_TENSORBOARD:
        os.makedirs(tb_log_dir, exist_ok=True)
        tb_writer = SummaryWriter(log_dir=tb_log_dir)
        print(f"  [{fold_tag}] TensorBoard -> {tb_log_dir}")

    try:
        for epoch in range(start_epoch, cfg.epochs):
            tr_loss = train_epoch(
                model=model,
                dataloader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                epoch=epoch,
                grad_clip=cfg.grad_clip,
                scaler=scaler,
                use_amp=use_amp,
                accumulation_steps=cfg.accumulation_steps,
            )
            va_loss, va_acc, vm = validate(
                model, val_loader, criterion, device, num_classes=cfg.num_classes
            )
            scheduler.step(va_loss)
            lr_now = optimizer.param_groups[0]["lr"]

            print(
                f"  [{fold_tag}] Epoch {epoch+1}/{cfg.epochs} | "
                f"train_loss={tr_loss:.4f} val_loss={va_loss:.4f} val_acc={va_acc:.4f} | "
                f"Macro-F1={vm['macro_f1']:.4f} QWK={vm['qwk']:.4f} MAE={vm['mae']:.4f} RMSE={vm['rmse']:.4f} R²={vm['r2']:.4f} | "
                f"lr={lr_now:.2e}"
            )

            with open(txt_path, "a", encoding="utf-8") as txt_f:
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                txt_f.write(
                    f"[{ts}] {fold_tag} Epoch {epoch+1}/{cfg.epochs} "
                    f"train_loss={tr_loss:.6f} val_loss={va_loss:.6f} val_acc={va_acc:.6f} "
                    f"macro_f1={vm['macro_f1']:.6f} qwk={vm['qwk']:.6f} mae={vm['mae']:.6f} rmse={vm['rmse']:.6f} r2={vm['r2']:.6f} "
                    f"lr={lr_now:.6f}\n"
                )

            if tb_writer is not None:
                tb_writer.add_scalar("Loss/Train", tr_loss, epoch)
                tb_writer.add_scalar("Loss/Val", va_loss, epoch)
                tb_writer.add_scalar("Metrics/Val_Acc", va_acc, epoch)
                tb_writer.add_scalar("Metrics/MacroF1", vm["macro_f1"], epoch)
                tb_writer.add_scalar("Metrics/QWK", vm["qwk"], epoch)
                tb_writer.add_scalar("Metrics/MAE", vm["mae"], epoch)
                tb_writer.add_scalar("Metrics/RMSE", vm["rmse"], epoch)
                tb_writer.add_scalar("Metrics/R2", vm["r2"], epoch)
                # 与 visualize_transfer.py 中从 TB 读取的 tag 一致
                tb_writer.add_scalar("R2/Val", vm["r2"], epoch)
                tb_writer.add_scalar("LR", lr_now, epoch)

            qwk = float(vm["qwk"])
            prev_abs_loss = absolute_lowest_loss
            prev_abs_qwk = absolute_best_qwk
            loss_improved_ratchet = va_loss < absolute_lowest_loss
            qwk_improved_ratchet = qwk > absolute_best_qwk
            if loss_improved_ratchet:
                absolute_lowest_loss = va_loss
            if qwk_improved_ratchet:
                absolute_best_qwk = qwk

            prev_best_qwk = best_qwk
            prev_best_loss = best_loss
            is_best_model, dual_reason = _dual_metric_is_better(
                qwk,
                va_loss,
                best_qwk,
                best_loss,
                cfg.early_stop_qwk_tolerance,
            )

            stop = False
            if is_best_model:
                if dual_reason == "qwk_up":
                    print(
                        f"    [best] QWK 创新高: {prev_best_qwk:.4f} -> {qwk:.4f} "
                        f"(tol={cfg.early_stop_qwk_tolerance})"
                    )
                elif dual_reason == "qwk_flat_loss_down":
                    print(
                        f"    [best] QWK 持平({qwk:.4f})，val_loss 下降: "
                        f"{prev_best_loss:.4f} -> {va_loss:.4f}"
                    )
                elif dual_reason == "init":
                    print(f"    [best] 首轮基准 QWK={qwk:.4f} val_loss={va_loss:.4f}")
                best_qwk = qwk
                best_acc = va_acc
                best_loss = va_loss
                early_stop_counter = 0
            elif es_patience > 0:
                if loss_improved_ratchet or qwk_improved_ratchet:
                    early_stop_counter = 0
                    parts: list[str] = []
                    if loss_improved_ratchet:
                        if prev_abs_loss < float("inf"):
                            parts.append(
                                f"val_loss 全局新低 ({va_loss:.4f} < {prev_abs_loss:.4f})"
                            )
                        else:
                            parts.append(f"val_loss 首记 ({va_loss:.4f})")
                    if qwk_improved_ratchet:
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

            common_kw = dict(
                scaler=scaler if use_amp else None,
                meta={
                    "fold_tag": fold_tag,
                    "config": args_config,
                    "early_stop_metric": "qwk_loss_dual",
                },
                best_acc_so_far=best_acc,
                best_loss_so_far=best_loss,
                best_qwk_so_far=best_qwk,
                early_stop_num_bad_epochs=early_stop_counter,
                es_absolute_lowest_loss=absolute_lowest_loss,
                es_absolute_best_qwk=absolute_best_qwk,
            )

            if is_best_model:
                save_stage3_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    va_acc,
                    va_loss,
                    kind="best",
                    **common_kw,
                )
                print(
                    f"    ✅ best -> {best_path} (QWK={best_qwk:.4f} val_loss={best_loss:.4f} acc={best_acc:.4f})"
                )

            save_stage3_checkpoint(
                last_path,
                model,
                optimizer,
                scheduler,
                epoch,
                va_acc,
                va_loss,
                kind="last",
                **common_kw,
            )

            if cfg.save_every_epochs > 0 and (epoch + 1) % cfg.save_every_epochs == 0:
                snap_p = _epoch_snapshot_path(last_path, epoch + 1)
                save_stage3_checkpoint(
                    snap_p,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    va_acc,
                    va_loss,
                    kind="epoch",
                    **common_kw,
                )
                print(f"    epoch 快照 -> {snap_p}")
            if stop:
                print(
                    f"    早停：连续 {es_patience} 个 epoch 未出现全局新低 val_loss 且未出现全局新高 QWK。"
                )
                break
    finally:
        if tb_writer is not None:
            tb_writer.close()

    _export_stage3_confusion_matrix(
        model, val_loader, device, best_path, fold_tag, txt_path, cfg
    )

    return best_acc, best_loss, best_qwk


def main() -> None:
    args = parse_args()

    set_seed(42)
    cfg = load_stage3_cfg(args.config)
    set_seed(cfg.seed)

    os.makedirs(cfg.save_dir, exist_ok=True)
    os.makedirs(cfg.log_dir, exist_ok=True)

    if cfg.save_config_snapshot and os.path.isfile(args.config):
        snap = os.path.join(cfg.save_dir, "stage3_config_snapshot.yaml")
        try:
            shutil.copy2(args.config, snap)
            print(f"[Stage3] 配置快照: {snap}")
        except OSError as e:
            print(f"⚠️ 无法写入配置快照 {snap}: {e}")

    resume_s3_last = bool(args.resume_last or cfg.resume_stage3_from_last)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    txt_path = os.path.join(cfg.log_dir, "experiment_stage3.txt")
    tb_root = os.path.join(cfg.log_dir, "tensorboard")
    tb_enabled = bool(cfg.use_tensorboard and HAS_TENSORBOARD)
    if cfg.use_tensorboard and not HAS_TENSORBOARD:
        print("⚠️ log.use_tensorboard=true 但未安装 tensorboard，已跳过 TB。可执行: pip install tensorboard")
    elif cfg.use_tensorboard:
        print(f"[Stage3] TensorBoard 根目录: {tb_root} （查看: tensorboard --logdir {tb_root}）")

    path_info = f"images_dir={cfg.images_dir} | image_path_col={cfg.image_path_col}"
    print(f"[Stage3] Concept Bottleneck | {path_info}")
    with open(txt_path, "a", encoding="utf-8") as txt_f:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        txt_f.write(f"\n[{ts}] Stage3 Concept Bottleneck 启动 | {path_info}\n")

    use_auto_split, split_inferred = _resolve_holdout_split_mode(cfg)
    if split_inferred:
        print(
            "⚠️ 未检测到 train_csv/val_csv，已自动从 data.csv_path 总表划分（等价 auto_split_from_csv=true）。"
        )

    if cfg.k_folds > 1:
        from sklearn.model_selection import KFold, StratifiedKFold

        df_master = load_master_dataframe_for_kfold(
            cfg.csv_path,
            cfg.train_csv,
            cfg.val_csv,
            cfg.image_path_col,
            cfg.label_col,
        )
        all_paths, y = collect_paths_labels_from_dataframe(
            df_master,
            images_dir=cfg.images_dir,
            path_col=cfg.image_path_col,
            label_col=cfg.label_col,
            num_classes=cfg.num_classes,
            label_offset=cfg.label_offset,
            drop_missing_images=cfg.drop_missing_images,
        )
        n = len(y)
        if n < cfg.k_folds:
            raise ValueError(f"样本数 {n} 小于折数 k_folds={cfg.k_folds}，请减小 k_folds 或增加数据。")

        X_idx = np.arange(n)
        y_arr = np.asarray(y, dtype=np.int64)

        if cfg.stratified_kfold:
            try:
                splitter = StratifiedKFold(
                    n_splits=cfg.k_folds,
                    shuffle=True,
                    random_state=cfg.seed,
                )
                split_iter = splitter.split(X_idx, y_arr)
            except ValueError as e:
                print(f"⚠️ StratifiedKFold 不可用（{e}），回退为普通 KFold。")
                splitter = KFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)
                split_iter = splitter.split(X_idx)
        else:
            splitter = KFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)
            split_iter = splitter.split(X_idx)

        fold_results: list[tuple[int, float, float, float]] = []

        if os.path.isfile(cfg.csv_path):
            print(f"[Stage3] K 折：总表 csv_path={cfg.csv_path}")
        else:
            print("[Stage3] K 折：合并 train_csv + val_csv")

        print(
            f"[Stage3] {cfg.k_folds} 折 | n={n} | 概念维={cfg.num_metrics} | "
            f"stratified={cfg.stratified_kfold} | label_col={cfg.label_col} | {path_info}"
        )
        with open(txt_path, "a", encoding="utf-8") as txt_f:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            txt_f.write(
                f"\n[{ts}] Stage3 {cfg.k_folds}-Fold CV | n={n} stratified={cfg.stratified_kfold}\n"
            )

        kfold_resume_if_last_exists = False
        if not resume_s3_last:
            kfold_resume_if_last_exists = _prompt_kfold_resume_once(
                cfg.save_dir, cfg.k_folds, non_interactive=args.non_interactive
            )

        for fold_id, (train_idx, val_idx) in enumerate(split_iter):
            fold_tag = f"Fold {fold_id + 1}/{cfg.k_folds}"
            print("=" * 60)
            print(fold_tag)
            print("=" * 60)

            train_loader, val_loader = build_stage3_image_loaders_from_indices(
                all_paths,
                y,
                train_idx=np.asarray(train_idx),
                val_idx=np.asarray(val_idx),
                batch_size=cfg.batch_size,
                num_workers=cfg.num_workers,
                use_color_jitter=cfg.use_color_jitter,
                persistent_workers=cfg.persistent_workers,
            )

            best_path = os.path.join(cfg.save_dir, f"stage3_cbm_fold{fold_id + 1}_best.pth")
            last_path = os.path.join(cfg.save_dir, f"stage3_cbm_fold{fold_id + 1}_last.pth")
            tb_fold_dir = os.path.join(tb_root, f"fold{fold_id + 1}") if tb_enabled else None
            if resume_s3_last:
                resume_this_fold = True
            else:
                resume_this_fold = kfold_resume_if_last_exists and os.path.isfile(last_path)

            best_acc, best_loss, best_qwk = _make_model_and_train_one_fold(
                cfg=cfg,
                device=device,
                train_loader=train_loader,
                val_loader=val_loader,
                fold_tag=fold_tag,
                best_path=best_path,
                last_path=last_path,
                txt_path=txt_path,
                args_config=args.config,
                resume_stage3_from_last=resume_this_fold,
                tb_log_dir=tb_fold_dir,
            )
            fold_results.append((fold_id + 1, best_acc, best_loss, best_qwk))
            print(
                f"  [{fold_tag}] 结束 best_QWK={best_qwk:.4f} best_acc={best_acc:.4f} best_loss={best_loss:.4f}"
            )

        accs = [r[1] for r in fold_results]
        losses = [r[2] for r in fold_results]
        qwks = [r[3] for r in fold_results]
        mean_acc = float(np.mean(accs))
        std_acc = float(np.std(accs))
        mean_loss = float(np.mean(losses))
        mean_qwk = float(np.mean(qwks))
        std_qwk = float(np.std(qwks))

        summary = (
            f"[Stage3] {cfg.k_folds}-Fold 汇总（best 权重按 QWK 选取）: "
            f"QWK mean={mean_qwk:.4f} std={std_qwk:.4f} | "
            f"val_acc mean={mean_acc:.4f} std={std_acc:.4f} | val_loss mean={mean_loss:.4f}"
        )
        print("=" * 60)
        print(summary)
        for fid, ba, bl, bq in fold_results:
            print(f"  Fold {fid}: best_QWK={bq:.4f} best_acc={ba:.4f} best_loss={bl:.4f}")
        print("=" * 60)

        cv_summary_path = os.path.join(cfg.log_dir, "stage3_cv_summary.txt")
        with open(cv_summary_path, "w", encoding="utf-8") as f:
            f.write(summary + "\n")
            for fid, ba, bl, bq in fold_results:
                f.write(
                    f"Fold {fid}: best_qwk={bq:.6f} best_acc={ba:.6f} best_loss={bl:.6f}\n"
                )

        with open(txt_path, "a", encoding="utf-8") as txt_f:
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            txt_f.write(f"[{ts}] {summary}\n")
            txt_f.write(f"  明细已写入: {cv_summary_path}\n")

        return

    train_csv, val_csv = prepare_stage3_train_val_paths(
        csv_path=cfg.csv_path,
        train_csv=cfg.train_csv,
        val_csv=cfg.val_csv,
        auto_split_from_csv=use_auto_split,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        split_dropna_label=cfg.split_dropna_label,
        label_col=cfg.label_col,
        images_dir=cfg.images_dir,
        image_path_col=cfg.image_path_col,
        log_dir=cfg.log_dir,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        stratified_holdout=cfg.stratified_holdout,
        drop_missing_images=cfg.drop_missing_images,
    )

    train_loader, val_loader = build_stage3_image_loaders(
        train_csv=train_csv,
        val_csv=val_csv,
        images_dir=cfg.images_dir,
        image_path_col=cfg.image_path_col,
        label_col=cfg.label_col,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        use_color_jitter=cfg.use_color_jitter,
        drop_missing_images=cfg.drop_missing_images,
        persistent_workers=cfg.persistent_workers,
    )

    print(
        f"[Stage3] 单次划分 train_csv={train_csv}, val_csv={val_csv}, "
        f"label_col={cfg.label_col}, label_offset={cfg.label_offset}, "
        f"auto_split={use_auto_split}, {path_info}"
    )

    best_path = os.path.join(cfg.save_dir, "stage3_cbm_best.pth")
    last_path = os.path.join(cfg.save_dir, "stage3_cbm_last.pth")
    tb_single_dir = tb_root if tb_enabled else None
    resume_single = _want_resume_from_last(
        last_path,
        "Single split",
        resume_explicit=resume_s3_last,
        non_interactive=args.non_interactive,
    )

    best_acc, best_loss, best_qwk = _make_model_and_train_one_fold(
        cfg=cfg,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        fold_tag="Single split",
        best_path=best_path,
        last_path=last_path,
        txt_path=txt_path,
        args_config=args.config,
        resume_stage3_from_last=resume_single,
        tb_log_dir=tb_single_dir,
    )

    print("=" * 60)
    print(
        f"[Stage3] 完成。best 按 QWK | best_QWK={best_qwk:.4f} best_acc={best_acc:.4f} | "
        f"best_path={best_path}, last_path={last_path}"
    )
    print("=" * 60)


if __name__ == "__main__":
    main()
