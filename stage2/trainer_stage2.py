from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from stage1.mathmetrics import calculate_all_metrics


def train_epoch(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    grad_clip: float,
    scaler: Optional[Any],
    use_amp: bool,
    accumulation_steps: int,
    loss_weights: Optional[List[float]],
    metric_columns: List[str],
) -> Tuple[float, Dict[str, float]]:
    model.train()
    total_loss = 0.0
    num_batches = 0
    metric_losses_dict: Dict[str, float] = {name: 0.0 for name in metric_columns}
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1} [Train]")
    optimizer.zero_grad()

    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device)
        labels = labels.to(device)

        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                metrics_pred = model(images, task="joint")
                metrics_loss = 0.0
                for i, pred in enumerate(metrics_pred):
                    single_loss = criterion(pred.squeeze(), labels[:, i])
                    w = 1.0 if (loss_weights is None) else float(loss_weights[i])
                    metrics_loss += w * single_loss
                    if i < len(metric_columns):
                        metric_losses_dict[metric_columns[i]] += float(single_loss.item()) * accumulation_steps
                loss = metrics_loss / accumulation_steps
            if torch.isnan(loss):
                continue
            scaler.scale(loss).backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
        else:
            metrics_pred = model(images, task="joint")
            metrics_loss = 0.0
            for i, pred in enumerate(metrics_pred):
                single_loss = criterion(pred.squeeze(), labels[:, i])
                w = 1.0 if (loss_weights is None) else float(loss_weights[i])
                metrics_loss += w * single_loss
                if i < len(metric_columns):
                    metric_losses_dict[metric_columns[i]] += float(single_loss.item()) * accumulation_steps
            loss = metrics_loss / accumulation_steps
            if torch.isnan(loss):
                continue
            loss.backward()
            if (batch_idx + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                optimizer.zero_grad()

        total_loss += loss.item() * accumulation_steps
        num_batches += 1
        pbar.set_postfix({"loss": f"{loss.item() * accumulation_steps:.4f}"})

    if len(dataloader) % accumulation_steps != 0:
        if use_amp and scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
        optimizer.zero_grad()

    avg_metric_losses = {k: (v / num_batches) for k, v in metric_losses_dict.items()} if num_batches > 0 else {}
    return (total_loss / num_batches if num_batches > 0 else float("inf")), avg_metric_losses


def validate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    loss_weights: Optional[List[float]],
    metric_columns: List[str],
) -> Tuple[float, float, float, float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_metrics_pred = []
    all_metrics_true = []
    metric_losses_dict: Dict[str, float] = {name: 0.0 for name in metric_columns}

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="[Val]"):
            images = images.to(device)
            labels = labels.to(device)
            metrics_pred = model(images, task="joint")
            metrics_loss = 0.0
            for i, pred in enumerate(metrics_pred):
                single_loss = criterion(pred.squeeze(), labels[:, i])
                w = 1.0 if (loss_weights is None) else float(loss_weights[i])
                metrics_loss += w * single_loss
                if i < len(metric_columns):
                    metric_losses_dict[metric_columns[i]] += float(single_loss.item())
            total_loss += metrics_loss.item()
            num_batches += 1

            pred_cat = torch.cat(metrics_pred, dim=1)
            all_metrics_pred.append(pred_cat.cpu().numpy())
            all_metrics_true.append(labels.cpu().numpy())

    pred_all = np.concatenate(all_metrics_pred, axis=0)  # [N, M]
    true_all = np.concatenate(all_metrics_true, axis=0)  # [N, M]

    if pred_all.shape != true_all.shape:
        raise ValueError(
            f"验证集 pred/true 形状不一致: pred {pred_all.shape}, true {true_all.shape}"
        )
    n_metrics = pred_all.shape[1]
    if n_metrics != len(metric_columns):
        raise ValueError(
            f"验证输出维数 {n_metrics} 与 metric_columns 长度 {len(metric_columns)} 不一致"
        )

    r2_list, plcc_list, srcc_list = [], [], []
    # 逐个指标计算 R2 / PLCC / SRCC，再宏平均 (Macro-Average)
    for i in range(n_metrics):
        p_single = pred_all[:, i]
        t_single = true_all[:, i]
        metrics_single = calculate_all_metrics(p_single, t_single)
        r2_list.append(float(metrics_single.get("r2", 0.0)))
        plcc_list.append(float(metrics_single.get("plcc", 0.0)))
        srcc_list.append(float(metrics_single.get("srcc", 0.0)))

    r2 = float(np.mean(r2_list)) if r2_list else 0.0
    plcc = float(np.mean(plcc_list)) if plcc_list else 0.0
    srcc = float(np.mean(srcc_list)) if srcc_list else 0.0

    avg_metric_losses = {k: (v / num_batches) for k, v in metric_losses_dict.items()} if num_batches > 0 else {}
    return total_loss / num_batches, r2, plcc, srcc, avg_metric_losses


def save_best_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    epoch: int,
    val_loss: float,
    r2_score: float,
    best_path: str,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": val_loss,
            "r2_score": r2_score,
        },
        best_path,
    )
    print(
        f"[OK] 保存最佳模型: {best_path} (val_loss={val_loss:.4f}, macro R2={r2_score:.4f})"
    )


def save_last_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: Any,
    epoch: int,
    val_loss: float,
    r2_score: float,
    last_path: str,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": val_loss,
            "r2_score": r2_score,
        },
        last_path,
    )


def append_and_plot_history(
    visualizer,
    log_dir: str,
    epoch: int,
    train_loss: float,
    val_loss: float,
    r2: float,
    lr: float,
    plcc: Optional[float] = None,
    srcc: Optional[float] = None,
) -> None:
    visualizer.history["epoch"].append(int(epoch + 1))
    visualizer.history["train_loss"].append(float(train_loss))
    visualizer.history["val_loss"].append(float(val_loss))
    visualizer.history["lr"].append(float(lr))
    if "r2_score" not in visualizer.history:
        visualizer.history["r2_score"] = []
    visualizer.history["r2_score"].append(float(r2))
    if plcc is not None:
        if "plcc_macro" not in visualizer.history:
            visualizer.history["plcc_macro"] = []
        visualizer.history["plcc_macro"].append(float(plcc))
    if srcc is not None:
        if "srcc_macro" not in visualizer.history:
            visualizer.history["srcc_macro"] = []
        visualizer.history["srcc_macro"].append(float(srcc))

    history_path = os.path.join(log_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(visualizer.history, f, indent=2)
    visualizer._plot()

