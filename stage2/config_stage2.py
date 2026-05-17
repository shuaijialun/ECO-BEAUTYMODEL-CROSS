from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from stage1.utils import load_config


@dataclass(frozen=True)
class Stage2Cfg:
    # data
    seed: int
    csv_path: str
    train_csv: str
    val_csv: str
    images_dir: str
    # True：从 csv_path（prepare_mtl_labels 总表）按路径覆盖 train/val 的 11 维标签
    attach_mtl_labels: bool
    # True：标签已就绪，compute_label_scales 全 1（不在数据层再做变换；与 attach 常同时为 true）
    preprocessed_labels: bool
    # True：仅使用 csv_path 总表，在 log_dir 自动生成 train/val（忽略 train_csv/val_csv 作为输入）
    auto_split_from_csv: bool
    val_ratio: float
    # 自动划分前是否剔除 11 指标任一为 NaN 的行
    split_dropna_metrics: bool

    # model
    backbone: str
    pretrained: bool
    resume: str
    freeze_backbone: bool

    # train
    epochs: int
    batch_size: int
    # 兼容旧配置：仅写 train.lr 时 backbone / heads 使用同一学习率
    lr: float
    lr_backbone: float
    lr_metric_heads: float
    weight_decay: float
    grad_clip: float
    use_amp: bool
    accumulation_steps: int
    num_workers: int
    warmup_epochs: int
    use_color_jitter: bool
    # loss function type（如 smooth_l1 / mse）
    loss_fn: str
    loss_weights: Dict[str, float]
    use_ema: bool
    ema_decay: float
    early_stop_enabled: bool
    early_stop_patience: int

    # log
    device: str
    save_dir: str
    log_dir: str


def load_stage2_cfg(path: str) -> Stage2Cfg:
    cfg = load_config(path)
    data: Dict[str, Any] = cfg.get("data", {}) or {}
    model: Dict[str, Any] = cfg.get("model", {}) or {}
    train: Dict[str, Any] = cfg.get("train", {}) or {}
    log: Dict[str, Any] = cfg.get("log", {}) or {}

    return Stage2Cfg(
        # data
        seed=int(data.get("seed", 42)),
        csv_path=str(data.get("csv_path", "data/Labels/all_metrics_utf8.csv")),
        train_csv=str(data.get("train_csv", "logs/stage1_train_split.csv")),
        val_csv=str(data.get("val_csv", "logs/stage1_val_split.csv")),
        images_dir=str(data.get("images_dir", "data/images")),
        attach_mtl_labels=bool(data.get("attach_mtl_labels", False)),
        preprocessed_labels=bool(data.get("preprocessed_labels", False)),
        auto_split_from_csv=bool(data.get("auto_split_from_csv", False)),
        val_ratio=float(data.get("val_ratio", 0.2)),
        split_dropna_metrics=bool(data.get("split_dropna_metrics", True)),
        # model
        backbone=str(model.get("backbone", "vit_base_patch16_224")),
        pretrained=bool(model.get("pretrained", False)),
        resume=str(model.get("resume", "checkpoints/pretrain_all_metrics_best.pth")),
        freeze_backbone=bool(model.get("freeze_backbone", False)),
        # train
        epochs=int(train.get("epochs", 30)),
        batch_size=int(train.get("batch_size", 32)),
        lr=float(train.get("lr", 1e-5)),
        lr_backbone=float(train.get("lr_backbone", float(train.get("lr", 1e-5)))),
        lr_metric_heads=float(train.get("lr_metric_heads", float(train.get("lr", 1e-5)))),
        weight_decay=float(train.get("weight_decay", 1e-4)),
        grad_clip=float(train.get("grad_clip", 1.0)),
        use_amp=bool(train.get("use_amp", True)),
        accumulation_steps=int(train.get("accumulation_steps", 2)),
        num_workers=int(train.get("num_workers", 4)),
        warmup_epochs=int(train.get("warmup_epochs", 0)),
        use_color_jitter=bool(train.get("use_color_jitter", True)),
        loss_fn=str(train.get("loss_fn", "smooth_l1")),
        loss_weights=dict(train.get("loss_weights", {}) or {}),
        use_ema=bool(train.get("use_ema", True)),
        ema_decay=float(train.get("ema_decay", 0.999)),
        early_stop_enabled=bool(train.get("early_stop_enabled", False)),
        early_stop_patience=max(1, int(train.get("early_stop_patience", 10))),
        # log
        device=str(log.get("device", "cuda")),
        save_dir=str(log.get("save_dir", "./checkpoints")),
        log_dir=str(log.get("log_dir", "./logs_joint")),
    )

