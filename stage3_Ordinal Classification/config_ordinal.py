from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.utils import load_config  # noqa: E402


@dataclass(frozen=True)
class OrdinalStage3Cfg:
    seed: int
    train_csv: str
    val_csv: str
    test_csv: str
    image_path_col: str
    label_col: str
    label_offset: int
    num_classes: int
    images_dir: str
    drop_missing_images: bool
    input_encoding: str
    class_names: Optional[List[str]]

    backbone: str
    pretrained: bool
    stage2_checkpoint: str
    num_metrics: int
    ordinal_hidden_dim: int
    ordinal_dropout: float

    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    grad_clip: float
    use_amp: bool
    accumulation_steps: int
    num_workers: int
    persistent_workers: bool
    use_color_jitter: bool
    optimizer: str
    loss: str
    pos_weight: str | Tuple[float, ...]
    pos_weight_max: Optional[float]
    lr_plateau_factor: float
    lr_plateau_patience: int
    lr_plateau_min: float
    early_stop_enabled: bool
    early_stop_patience: int
    qwk_tolerance: float
    calibrate_thresholds: bool
    threshold_min: float
    threshold_max: float
    threshold_steps: int
    save_every_epochs: int
    resume_from_last: bool

    device: str
    save_dir: str
    log_dir: str
    use_tensorboard: bool
    save_config_snapshot: bool


def _as_class_names(raw: Any, num_classes: int) -> Optional[List[str]]:
    if isinstance(raw, list) and len(raw) == int(num_classes):
        return [str(x) for x in raw]
    return None


def _parse_pos_weight(raw: Any, num_classes: int) -> str | Tuple[float, ...]:
    if raw is None:
        return "auto"
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in {"auto", "none"}:
            return val
        raise ValueError("train.pos_weight must be 'auto', 'none', or a list of num_classes - 1 values")
    if isinstance(raw, list):
        expected = int(num_classes) - 1
        if len(raw) != expected:
            raise ValueError(f"train.pos_weight length must be {expected}, got {len(raw)}")
        return tuple(float(x) for x in raw)
    raise ValueError("train.pos_weight must be 'auto', 'none', or a list")


def load_ordinal_stage3_cfg(path: str) -> OrdinalStage3Cfg:
    cfg = load_config(path)
    data: Dict[str, Any] = cfg.get("data", {}) or {}
    model: Dict[str, Any] = cfg.get("model", {}) or {}
    train: Dict[str, Any] = cfg.get("train", {}) or {}
    log: Dict[str, Any] = cfg.get("log", {}) or {}

    num_classes = int(data.get("num_classes", 5))
    if num_classes < 2:
        raise ValueError("data.num_classes must be at least 2")

    num_metrics = int(model.get("num_metrics", 11))
    if num_metrics <= 0:
        raise ValueError("model.num_metrics must be positive")

    pos_weight_max_raw = train.get("pos_weight_max", None)
    pos_weight_max = None if pos_weight_max_raw in (None, "", "none") else float(pos_weight_max_raw)
    threshold_min = float(train.get("threshold_min", 0.3))
    threshold_max = float(train.get("threshold_max", 0.9))
    threshold_steps = max(2, int(train.get("threshold_steps", 13)))
    if threshold_min >= threshold_max:
        raise ValueError("train.threshold_min must be smaller than train.threshold_max")

    return OrdinalStage3Cfg(
        seed=int(data.get("seed", 42)),
        train_csv=str(data.get("train_csv", "train_set.csv")),
        val_csv=str(data.get("val_csv", "val_set.csv")),
        test_csv=str(data.get("test_csv", "test_set.csv")),
        image_path_col=str(data.get("image_path_col", "image_path")),
        label_col=str(data.get("label_col", "Ordinal_Label")),
        label_offset=int(data.get("label_offset", 1)),
        num_classes=num_classes,
        images_dir=str(data.get("images_dir", "")),
        drop_missing_images=bool(data.get("drop_missing_images", True)),
        input_encoding=str(data.get("input_encoding", "")),
        class_names=_as_class_names(data.get("class_names"), num_classes),
        backbone=str(model.get("backbone", "vit_base_patch16_224")),
        pretrained=bool(model.get("pretrained", False)),
        stage2_checkpoint=str(model.get("stage2_checkpoint", "./checkpoints/joint_best.pth")),
        num_metrics=num_metrics,
        ordinal_hidden_dim=int(model.get("ordinal_hidden_dim", 128)),
        ordinal_dropout=float(model.get("ordinal_dropout", 0.1)),
        epochs=int(train.get("epochs", 100)),
        batch_size=int(train.get("batch_size", 64)),
        lr=float(train.get("lr", 1e-3)),
        weight_decay=float(train.get("weight_decay", 1e-2)),
        grad_clip=float(train.get("grad_clip", 1.0)),
        use_amp=bool(train.get("use_amp", False)),
        accumulation_steps=max(1, int(train.get("accumulation_steps", 1))),
        num_workers=max(0, int(train.get("num_workers", 0))),
        persistent_workers=bool(train.get("persistent_workers", True)),
        use_color_jitter=bool(train.get("use_color_jitter", False)),
        optimizer=str(train.get("optimizer", "adamw")).lower().strip(),
        loss=str(train.get("loss", "coral_bce")).lower().strip(),
        pos_weight=_parse_pos_weight(train.get("pos_weight", "auto"), num_classes),
        pos_weight_max=pos_weight_max,
        lr_plateau_factor=float(train.get("lr_plateau_factor", 0.5)),
        lr_plateau_patience=max(1, int(train.get("lr_plateau_patience", 5))),
        lr_plateau_min=float(train.get("lr_plateau_min", 1e-5)),
        early_stop_enabled=bool(train.get("early_stop_enabled", True)),
        early_stop_patience=max(1, int(train.get("early_stop_patience", 15))),
        qwk_tolerance=float(train.get("qwk_tolerance", 0.001)),
        calibrate_thresholds=bool(train.get("calibrate_thresholds", True)),
        threshold_min=threshold_min,
        threshold_max=threshold_max,
        threshold_steps=threshold_steps,
        save_every_epochs=max(0, int(train.get("save_every_epochs", 0))),
        resume_from_last=bool(train.get("resume_from_last", False)),
        device=str(log.get("device", "cuda")),
        save_dir=str(log.get("save_dir", "./checkpoints_ordinal")),
        log_dir=str(log.get("log_dir", "./logs_ordinal")),
        use_tensorboard=bool(log.get("use_tensorboard", True)),
        save_config_snapshot=bool(log.get("save_config_snapshot", True)),
    )
