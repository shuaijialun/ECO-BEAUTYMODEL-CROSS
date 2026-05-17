"""阶段三：Concept Bottleneck — 图像 → 冻结概念提取 → 仅 beauty_classifier 参与 CE 与准确率。"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from tqdm import tqdm


def _params_for_clip(model: nn.Module) -> List[torch.nn.Parameter]:
    # 必须物化为 list：clip_grad_norm_ 会耗尽生成器，多 batch 时第二次起会变成「空」。
    out: List[torch.nn.Parameter] = []
    if hasattr(model, "concept_bn"):
        out.extend(list(model.concept_bn.parameters()))
    if hasattr(model, "beauty_classifier"):
        out.extend(list(model.beauty_classifier.parameters()))
    return out if out else list(model.parameters())


def _set_stage3_train_mode(model: nn.Module) -> None:
    model.train()
    if hasattr(model, "backbone"):
        model.backbone.eval()
    if hasattr(model, "metric_heads"):
        for h in model.metric_heads:
            h.eval()
    if hasattr(model, "concept_bn"):
        model.concept_bn.train()
    if hasattr(model, "beauty_classifier"):
        model.beauty_classifier.train()


def train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    grad_clip: float,
    scaler: Optional[Any],
    use_amp: bool,
    accumulation_steps: int,
) -> float:
    _set_stage3_train_mode(model)
    params_clip = _params_for_clip(model)
    total_loss = 0.0
    n_batches = 0
    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Stage3 Train]")

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels) / accumulation_steps
            if torch.isnan(loss):
                continue
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params_clip, max_norm=grad_clip)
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
                torch.nn.utils.clip_grad_norm_(params_clip, max_norm=grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.item()) * accumulation_steps
        n_batches += 1
        pbar.set_postfix({"loss": f"{float(loss.item()) * accumulation_steps:.4f}"})

    if len(dataloader) % accumulation_steps != 0:
        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params_clip, max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(params_clip, max_norm=grad_clip)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return total_loss / n_batches if n_batches else float("inf")


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    *,
    num_classes: int,
) -> Tuple[float, float, Dict[str, float]]:
    """验证集：CE 损失与准确率；序数视角下 MAE/RMSE/R²、Macro-F1、QWK（二次加权 Kappa）。"""
    model.eval()
    total_loss = 0.0
    n_batches = 0
    correct = 0
    total = 0
    y_true_chunks: list[np.ndarray] = []
    y_pred_chunks: list[np.ndarray] = []

    for images, labels in tqdm(dataloader, desc="[Stage3 Val]"):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        total_loss += float(loss.item())
        n_batches += 1
        pred = logits.argmax(dim=1)
        correct += int((pred == labels).sum().item())
        total += labels.numel()
        y_true_chunks.append(labels.detach().cpu().numpy())
        y_pred_chunks.append(pred.detach().cpu().numpy())

    acc = correct / total if total else 0.0
    avg_loss = total_loss / n_batches if n_batches else float("inf")

    if total == 0:
        extra = {"macro_f1": 0.0, "mae": 0.0, "rmse": 0.0, "r2": 0.0, "qwk": 0.0}
        return avg_loss, acc, extra

    y_true = np.concatenate(y_true_chunks).astype(np.int64, copy=False)
    y_pred = np.concatenate(y_pred_chunks).astype(np.int64, copy=False)
    labels_all = np.arange(int(num_classes), dtype=np.int64)
    macro_f1 = float(
        f1_score(y_true, y_pred, average="macro", labels=labels_all, zero_division=0)
    )
    yt = y_true.astype(np.float64)
    yp = y_pred.astype(np.float64)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    if np.var(yt) < 1e-12:
        r2 = 1.0 if np.allclose(yt, yp) else 0.0
    else:
        r2_v = r2_score(yt, yp)
        r2 = float(r2_v) if np.isfinite(r2_v) else 0.0

    try:
        qwk_v = cohen_kappa_score(
            y_true, y_pred, weights="quadratic", labels=labels_all
        )
        qwk = float(qwk_v) if np.isfinite(qwk_v) else 0.0
    except ValueError:
        qwk = 0.0

    extra = {"macro_f1": macro_f1, "mae": mae, "rmse": rmse, "r2": r2, "qwk": qwk}
    return avg_loss, acc, extra


@torch.no_grad()
def collect_val_predictions(
    model: nn.Module,
    dataloader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """在验证集上收集真实标签与 argmax 预测（用于混淆矩阵）。"""
    model.eval()
    y_true_chunks: List[np.ndarray] = []
    y_pred_chunks: List[np.ndarray] = []
    for images, labels in tqdm(dataloader, desc="[Stage3 ConfusionMatrix]"):
        images = images.to(device)
        logits = model(images)
        pred = logits.argmax(dim=1)
        y_true_chunks.append(labels.detach().cpu().numpy())
        y_pred_chunks.append(pred.detach().cpu().numpy())
    if not y_true_chunks:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.concatenate(y_true_chunks), np.concatenate(y_pred_chunks)


def _configure_matplotlib_fonts_cm() -> None:
    """混淆矩阵出图：优先使用含中文与数字的系统字体，避免方框/缺字。"""
    import os
    import platform

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    plt.rcParams["axes.unicode_minus"] = False

    if platform.system() == "Windows":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        for fname in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "msjhl.ttc"):
            fpath = os.path.join(windir, "Fonts", fname)
            if not os.path.isfile(fpath):
                continue
            try:
                font_manager.fontManager.addfont(fpath)
                fam = font_manager.FontProperties(fname=fpath).get_name()
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [fam, "SimHei", "Microsoft YaHei", "DejaVu Sans"]
                return
            except Exception:
                continue

    candidates = [
        "Microsoft YaHei",
        "Microsoft JhengHei",
        "SimHei",
        "PingFang SC",
        "Heiti SC",
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "Source Han Sans SC",
        "Noto Sans CJK JP",
    ]
    for name in candidates:
        try:
            p = font_manager.findfont(
                font_manager.FontProperties(family=name),
                fallback_to_default=False,
            )
            if p and os.path.isfile(p) and "dejavu" not in p.lower():
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans", "sans-serif"]
                return
        except Exception:
            continue

    plt.rcParams.setdefault("font.sans-serif", ["DejaVu Sans", "Arial", "sans-serif"])


def save_stage3_confusion_matrix_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    num_classes: int,
    class_names: Optional[List[str]],
    save_path: str,
    title: Optional[str] = None,
) -> None:
    """将混淆矩阵保存为 PNG（counts）。"""
    _configure_matplotlib_fonts_cm()
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    labels = np.arange(int(num_classes), dtype=np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp_labels: Optional[List[str]] = None
    if class_names is not None and len(class_names) == int(num_classes):
        disp_labels = [str(x) for x in class_names]

    n = int(num_classes)
    fig_w = max(6.0, n * 1.15)
    fig_h = max(5.0, n * 0.95)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=disp_labels)
    disp.plot(ax=ax, cmap="Blues", values_format="d", colorbar=True)
    ax.set_title(title or "阶段三 混淆矩阵（验证集，best 权重）")
    fig.tight_layout()
    d = os.path.dirname(save_path)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_stage3_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    epoch: int,
    val_acc: float,
    val_loss: float,
    *,
    scaler: Optional[Any] = None,
    meta: Optional[Dict[str, Any]] = None,
    kind: str = "last",
    best_acc_so_far: Optional[float] = None,
    best_loss_so_far: Optional[float] = None,
    best_qwk_so_far: Optional[float] = None,
    early_stop_best: Optional[float] = None,
    early_stop_num_bad_epochs: Optional[int] = None,
    es_absolute_lowest_loss: Optional[float] = None,
    es_absolute_best_qwk: Optional[float] = None,
) -> None:
    """保存完整训练状态，便于续训与追溯。"""
    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "val_acc": float(val_acc),
        "val_loss": float(val_loss),
        "kind": kind,
    }
    if best_acc_so_far is not None:
        payload["best_acc_so_far"] = float(best_acc_so_far)
    if best_loss_so_far is not None:
        payload["best_loss_so_far"] = float(best_loss_so_far)
    if best_qwk_so_far is not None:
        payload["best_qwk_so_far"] = float(best_qwk_so_far)
    if early_stop_best is not None:
        payload["early_stop_best"] = float(early_stop_best)
    if early_stop_num_bad_epochs is not None:
        payload["early_stop_num_bad_epochs"] = int(early_stop_num_bad_epochs)
    if es_absolute_lowest_loss is not None:
        payload["es_absolute_lowest_loss"] = float(es_absolute_lowest_loss)
    if es_absolute_best_qwk is not None:
        payload["es_absolute_best_qwk"] = float(es_absolute_best_qwk)
    if scaler is not None:
        try:
            payload["scaler_state_dict"] = scaler.state_dict()
        except Exception:
            pass
    if meta:
        payload["meta"] = meta
    torch.save(payload, path)


def load_stage3_training_state(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    scaler: Optional[Any] = None,
) -> Dict[str, Any]:
    """从 *_last.pth 恢复训练状态。返回 dict：epoch(已完成最后一轮索引)、best_acc_so_far 等。"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    sd = ckpt.get("scheduler_state_dict")
    if isinstance(sd, dict):
        scheduler.load_state_dict(sd)
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        try:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        except Exception:
            pass
    out: Dict[str, Any] = {"epoch": int(ckpt.get("epoch", -1))}
    if "best_acc_so_far" in ckpt:
        out["best_acc_so_far"] = float(ckpt["best_acc_so_far"])
    if "best_loss_so_far" in ckpt:
        out["best_loss_so_far"] = float(ckpt["best_loss_so_far"])
    if "best_qwk_so_far" in ckpt:
        out["best_qwk_so_far"] = float(ckpt["best_qwk_so_far"])
    if "early_stop_best" in ckpt:
        out["early_stop_best"] = float(ckpt["early_stop_best"])
    if "early_stop_num_bad_epochs" in ckpt:
        out["early_stop_num_bad_epochs"] = int(ckpt["early_stop_num_bad_epochs"])
    if "es_absolute_lowest_loss" in ckpt:
        out["es_absolute_lowest_loss"] = float(ckpt["es_absolute_lowest_loss"])
    if "es_absolute_best_qwk" in ckpt:
        out["es_absolute_best_qwk"] = float(ckpt["es_absolute_best_qwk"])
    meta_ck = ckpt.get("meta")
    if isinstance(meta_ck, dict):
        out["meta"] = dict(meta_ck)
    return out


# 兼容旧调用名
def save_checkpoint(path: str, model: nn.Module, optimizer, epoch: int, val_acc: float, val_loss: float) -> None:
    """仅模型+优化器（无 scheduler）；保留给极简脚本；新代码请用 save_stage3_checkpoint。"""
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "val_loss": val_loss,
        },
        path,
    )
