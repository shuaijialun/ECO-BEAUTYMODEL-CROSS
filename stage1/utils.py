"""
通用工具模块（工具层）。

当前主要提供给阶段一独立表征训练使用：
  - read_csv_multi_encoding: 兼容多种编码读取 CSV
  - load_config: 读取 YAML/JSON 配置文件
  - set_seed: 固定随机种子
  - WeightedMSELoss: 非零样本加权 MSE
  - build_train_loader: 按需禁用 ColorJitter 的训练 DataLoader
  - update_all_metrics_checkpoint: （可选）训练过程中增量同步单指标 head；阶段一默认可改用
    stage1/merge_stage1_checkpoints.py 离线合并各 pretrain_*_best.pth
  - WarmupCosineScheduler: （历史保留）线性预热 + 余弦退火学习率调度器
  - EarlyStopping: 通用早停机制（基于验证损失）
  - create_optimizer_and_scheduler_for_metric: 为单指标构建 AdamW + ReduceLROnPlateau 调度器
"""

from typing import Dict, List, Tuple
import os
import json
import random

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
import numpy as np
import pandas as pd

from stage1.dataset import LandscapeDataset, create_dataloader


def read_csv_multi_encoding(path: str, encodings: List[str] = None) -> pd.DataFrame:
    encodings = encodings or ["utf-8-sig", "utf-8", "gbk", "gb2312"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"✅ 使用编码 {enc} 读取 {path} 成功")
            return df
        except Exception as e:
            last_err = e
    raise ValueError(f"无法读取CSV文件，请检查文件编码: {path}, last_error={last_err}")


def load_config(path: str) -> Dict:
    """
    从 YAML 或 JSON 文件加载配置。
    - 后缀 .yml/.yaml -> YAML（需要安装 pyyaml）
    - 其他 -> JSON
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")

    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as f:
        if ext in [".yml", ".yaml"]:
            try:
                import yaml  # type: ignore
            except ImportError:
                raise ImportError(
                    "需要安装 pyyaml 才能解析 YAML 配置，请先安装: pip install pyyaml"
                )
            cfg = yaml.safe_load(f)
        else:
            cfg = json.load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"配置文件格式错误，应为字典: {path}")
    return cfg


def set_seed(seed: int) -> None:
    """
    固定随机种子，提升可复现性。
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False


class WeightedMSELoss(nn.Module):
    """
    用于大量 0 的长尾分布：对非零样本加权的 MSE。
    默认：非零样本权重 = 1 + pos_weight，零样本权重 = 1
    """

    def __init__(self, pos_weight: float = 4.0, zero_thr: float = 1e-8):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.zero_thr = float(zero_thr)

    def forward(self, input, target):
        diff = input - target
        base = diff * diff
        w = torch.where(target.abs() > self.zero_thr, 1.0 + self.pos_weight, 1.0)
        return (w * base).mean()


def build_train_loader(
    csv_path: str,
    images_dir: str,
    batch_size: int,
    num_workers: int,
    use_color_jitter: bool,
    pin_memory: bool,
    prefetch_factor: int,
    persistent_workers: bool,
) -> DataLoader:
    """
    训练集 DataLoader（按指标动态开关 ColorJitter）
    - use_color_jitter=True：使用默认训练增强（含 ColorJitter）
    - use_color_jitter=False：禁用 ColorJitter，但保留基础几何增强
    """
    return create_dataloader(
        csv_path=csv_path,
        images_dir=images_dir,
        task="metrics",
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        is_train=True,
        use_color_jitter=use_color_jitter,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
    )


def update_all_metrics_checkpoint(
    model: nn.Module,
    save_dir: str,
    metric_idx: int,
    metric_en_name: str,
    metric_en_names: List[str],
) -> None:
    """
    在不修改 backbone 和其他指标 head 的前提下，
    将当前模型中指定指标（metric_heads[metric_idx]）的权重
    同步到总体的 pretrain_all_metrics_best.pth 中。
    """
    all_path = os.path.join(save_dir, "pretrain_all_metrics_best.pth")
    state_dict = model.state_dict()

    # 如果总体权重已存在，则只覆盖对应指标的 head 参数
    if os.path.exists(all_path):
        try:
            base_ckpt = torch.load(all_path, map_location="cpu", weights_only=False)
            base_state = base_ckpt.get("model_state_dict", base_ckpt)
        except Exception as e:
            print(
                f"⚠️ 加载总体权重 {all_path} 失败，将使用当前模型初始化新的总体权重: {e}"
            )
            base_ckpt = None
            base_state = None
    else:
        base_ckpt = None
        base_state = None

    # 初始化总体 checkpoint（第一次或加载失败时）
    if base_ckpt is None or base_state is None:
        base_state = {k: v.detach().cpu() for k, v in state_dict.items()}
        base_ckpt = {
            "epoch": 0,
            "model_state_dict": base_state,
            "loss": None,
            "metric_columns": metric_en_names,
        }
        print(f"🆕 创建新的总体权重文件: {all_path}")
    else:
        # 确保 metric_columns 信息存在，用于后续阶段识别指标顺序
        if "metric_columns" not in base_ckpt or not base_ckpt["metric_columns"]:
            base_ckpt["metric_columns"] = metric_en_names

    # 构建从指标英文名到索引的映射，保证按名字对齐
    metric_columns = base_ckpt.get("metric_columns", metric_en_names)
    name_to_idx = {name: i for i, name in enumerate(metric_columns)}

    if metric_en_name not in name_to_idx:
        print(
            f"⚠️ 指标名 {metric_en_name} 不在总体权重的 metric_columns 中，跳过同步。"
        )
        return

    target_idx = name_to_idx[metric_en_name]

    # 从当前模型中拷贝该指标对应 head 的参数到总体权重
    src_prefix = f"metric_heads.{metric_idx}."
    dst_prefix = f"metric_heads.{target_idx}."
    updated_keys = 0
    for k, v in state_dict.items():
        if k.startswith(src_prefix):
            suffix = k[len(src_prefix) :]
            dst_key = dst_prefix + suffix
            base_state[dst_key] = v.detach().cpu()
            updated_keys += 1

    if updated_keys == 0:
        print(
            f"⚠️ 未在当前模型中找到前缀 {src_prefix} 的参数，未同步到总体权重。"
        )
        return

    base_ckpt["model_state_dict"] = base_state
    base_ckpt["last_updated_metric"] = metric_en_name

    torch.save(base_ckpt, all_path)
    print(
        f"  🔁 已将指标 {metric_en_name} 的 head 权重同步到总体权重: {all_path}（更新 {updated_keys} 个参数）"
    )


class WarmupCosineScheduler:
    """
    线性预热 + 余弦退火学习率调度器封装。

    - 前 warmup_epochs 轮：学习率从 0 线性增加到 base_lr
    - 之后：使用 CosineAnnealingLR 从 base_lr 衰减到 base_lr * eta_min_ratio
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lr: float,
        total_epochs: int,
        warmup_epochs: int = 0,
        eta_min_ratio: float = 0.01,
    ) -> None:
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = max(0, int(warmup_epochs))

        cosine_t_max = max(1, self.total_epochs - self.warmup_epochs)
        self.eta_min_ratio = float(eta_min_ratio)
        self._cosine = CosineAnnealingLR(
            self.optimizer,
            T_max=cosine_t_max,
            eta_min=self.base_lr * self.eta_min_ratio,
        )

    def step(self, epoch: int) -> None:
        """在每个 epoch 开始或结束时调用一次，更新学习率。"""
        epoch = int(epoch)
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            warmup_factor = float(epoch + 1) / float(self.warmup_epochs)
            lr = self.base_lr * warmup_factor
            for pg in self.optimizer.param_groups:
                pg["lr"] = lr
        else:
            local_epoch = max(0, epoch - self.warmup_epochs)
            # 显式传入“局部 epoch”，避免把预热阶段计入余弦周期
            self._cosine.step(local_epoch)

    def get_last_lr(self) -> float:
        if not self.optimizer.param_groups:
            return self.base_lr
        return float(self.optimizer.param_groups[0].get("lr", self.base_lr))

    # 兼容 checkpoint 保存 / 加载
    def state_dict(self) -> Dict:
        return {
            "base_lr": self.base_lr,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "eta_min_ratio": self.eta_min_ratio,
            "cosine_state_dict": self._cosine.state_dict(),
        }

    def load_state_dict(self, state: Dict) -> None:
        if not isinstance(state, dict):
            return
        self.base_lr = float(state.get("base_lr", self.base_lr))
        self.total_epochs = int(state.get("total_epochs", self.total_epochs))
        self.warmup_epochs = int(state.get("warmup_epochs", self.warmup_epochs))
        self.eta_min_ratio = float(state.get("eta_min_ratio", self.eta_min_ratio))
        cosine_sd = state.get("cosine_state_dict")
        if isinstance(cosine_sd, dict):
            self._cosine.load_state_dict(cosine_sd)


class EarlyStopping:
    """
    早停机制：根据验证集损失自动停止训练。

    - patience: 连续多少轮没有明显提升后触发早停（0 表示关闭早停）
    - min_delta: 认为“有提升”的最小下降幅度
    """

    def __init__(self, patience: int = 0, min_delta: float = 0.0) -> None:
        self.patience = max(0, int(patience))
        self.min_delta = float(min_delta)
        self.best: float | None = None
        self.num_bad_epochs: int = 0

    def step(self, value: float) -> Tuple[bool, bool]:
        """
        更新一个新的验证损失。

        返回:
        - is_best: 本轮是否刷新了最佳损失
        - should_stop: 是否触发早停
        """
        v = float(value)
        if self.best is None or v < self.best - self.min_delta:
            self.best = v
            self.num_bad_epochs = 0
            return True, False

        self.num_bad_epochs += 1
        if self.patience > 0 and self.num_bad_epochs >= self.patience:
            return False, True
        return False, False


def create_optimizer_and_scheduler_for_metric(
    model: nn.Module,
    metric_idx: int,
    lr: float,
    weight_decay: float,
    epochs: int,
    warmup_epochs: int,
    include_backbone: bool = True,
    eta_min_ratio: float = 0.01,
) -> Tuple[torch.optim.Optimizer, ReduceLROnPlateau]:
    """
    为单个指标构建 AdamW 优化器 + ReduceLROnPlateau 调度器。

    ReduceLROnPlateau 以验证损失为依据自动降低学习率：
    - patience=3
    - factor=0.5
    - mode='min'（val_loss 越小越好）
    """
    head_params = list(model.metric_heads[metric_idx].parameters())
    if include_backbone:
        params = list(model.backbone.parameters()) + head_params
    else:
        params = head_params
    # AdamW：将权重衰减从梯度更新中解耦，通常比 Adam+L2 更符合预期
    optimizer = torch.optim.AdamW(params, lr=float(lr), weight_decay=float(weight_decay))
    # 注意：warmup_epochs / epochs / eta_min_ratio 在此调度器策略下不再使用
    scheduler = ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )
    return optimizer, scheduler

