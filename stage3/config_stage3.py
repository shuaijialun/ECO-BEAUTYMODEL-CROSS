"""阶段三 YAML 配置加载（Concept Bottleneck：图 → 阶段二概念 → 分类头）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from stage1.utils import load_config

# 与 stage2/stage2_config.yaml 中 train.loss_weights 键顺序一致（仅核对 num_metrics；训练不读 CSV 指标列）
DEFAULT_METRIC_COLS: List[str] = [
    "green_view_ratio",
    "sky_openness",
    "water_openness",
    "artificial_element_ratio",
    "plant_layering",
    "visual_entropy_norm",
    "colour_entropy_norm",
    "rms_contrast",
    "brightness",
    "saturation",
    "color_density",
]


@dataclass(frozen=True)
class Stage3Cfg:
    seed: int
    csv_path: str
    train_csv: str
    val_csv: str
    auto_split_from_csv: bool
    stratified_holdout: bool
    val_ratio: float
    split_dropna_label: bool
    label_col: str
    num_classes: int
    label_offset: int
    metric_cols: List[str]
    images_dir: str
    image_path_col: str
    drop_missing_images: bool
    class_names: Optional[List[str]]
    k_folds: int
    stratified_kfold: bool

    backbone: str
    pretrained: bool
    resume: str
    num_metrics: int
    beauty_hidden_dim: float
    beauty_dropout: float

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
    lr_plateau_factor: float
    lr_plateau_patience: int
    lr_plateau_min: float
    early_stop_enabled: bool
    early_stop_patience: int
    early_stop_qwk_tolerance: float
    save_every_epochs: int
    resume_stage3_from_last: bool
    ce_class_weights: Optional[Tuple[float, ...]]
    ce_label_smoothing: float

    device: str
    save_dir: str
    log_dir: str
    save_config_snapshot: bool
    use_tensorboard: bool


def load_stage3_cfg(path: str) -> Stage3Cfg:
    cfg = load_config(path)
    data: Dict[str, Any] = cfg.get("data", {}) or {}
    model: Dict[str, Any] = cfg.get("model", {}) or {}
    train: Dict[str, Any] = cfg.get("train", {}) or {}
    log: Dict[str, Any] = cfg.get("log", {}) or {}

    class_names = data.get("class_names", None)
    if class_names is not None and not isinstance(class_names, list):
        class_names = None

    raw_metrics = data.get("metric_cols", None)
    if isinstance(raw_metrics, list) and len(raw_metrics) > 0:
        metric_cols = [str(x) for x in raw_metrics]
    else:
        metric_cols = list(DEFAULT_METRIC_COLS)

    image_path_col = data.get("image_path_col", None)
    if image_path_col is None or str(image_path_col).strip() == "":
        image_path_col = data.get("image_name_col", "image_name")
    image_path_col = str(image_path_col).strip()

    num_metrics_cfg = int(model.get("num_metrics", len(metric_cols)))
    if num_metrics_cfg != len(metric_cols):
        raise ValueError(
            f"model.num_metrics={num_metrics_cfg} 与 data.metric_cols 长度 {len(metric_cols)} 不一致，请对齐。"
        )

    num_classes_val = int(data.get("num_classes", 5))
    raw_ce_w = train.get("ce_class_weights", None)
    if raw_ce_w is None:
        ce_class_weights_t: Optional[Tuple[float, ...]] = None
    else:
        if not isinstance(raw_ce_w, list) or len(raw_ce_w) == 0:
            raise ValueError("train.ce_class_weights 须为非空数字列表，或省略表示各类等权")
        ce_class_weights_t = tuple(float(x) for x in raw_ce_w)
        if len(ce_class_weights_t) != num_classes_val:
            raise ValueError(
                f"train.ce_class_weights 长度 {len(ce_class_weights_t)} 与 data.num_classes={num_classes_val} 不一致"
            )

    # 默认值与 stage3_config.yaml、stage2（backbone / joint 输出路径）对齐；缺省 YAML 时行为一致
    return Stage3Cfg(
        seed=int(data.get("seed", 42)),
        csv_path=str(data.get("csv_path", "testdata/eco-scoring-train.csv")),
        train_csv=str(data.get("train_csv", "testdata/train.csv")),
        val_csv=str(data.get("val_csv", "testdata/val.csv")),
        auto_split_from_csv=bool(data.get("auto_split_from_csv", True)),
        stratified_holdout=bool(data.get("stratified_holdout", True)),
        val_ratio=float(data.get("val_ratio", 0.2)),
        split_dropna_label=bool(data.get("split_dropna_label", True)),
        label_col=str(data.get("label_col", "beauty_class")),
        num_classes=num_classes_val,
        label_offset=int(data.get("label_offset", 0)),
        metric_cols=metric_cols,
        images_dir=str(data.get("images_dir", "testdata/eco-scoring_images")),
        image_path_col=image_path_col,
        drop_missing_images=bool(data.get("drop_missing_images", True)),
        class_names=class_names,
        k_folds=max(1, int(data.get("k_folds", 10))),
        stratified_kfold=bool(data.get("stratified_kfold", True)),
        backbone=str(model.get("backbone", "vit_base_patch16_224")),
        pretrained=bool(model.get("pretrained", False)),
        # 与 stage2/stage2_config.yaml 中 log.save_dir 下的 joint_best 一致（阶段二默认 ./checkpoints）
        resume=str(model.get("resume", "./checkpoints/joint_best.pth")),
        num_metrics=num_metrics_cfg,
        beauty_hidden_dim=float(model.get("beauty_hidden_dim", 128)),
        beauty_dropout=float(model.get("beauty_dropout", 0.1)),
        epochs=int(train.get("epochs", 50)),
        batch_size=int(train.get("batch_size", 32)),
        lr=float(train.get("lr", 1e-3)),
        weight_decay=float(train.get("weight_decay", 1e-2)),
        grad_clip=float(train.get("grad_clip", 1.0)),
        use_amp=bool(train.get("use_amp", True)),
        accumulation_steps=int(train.get("accumulation_steps", 1)),
        num_workers=int(train.get("num_workers", 0)),
        # num_workers>0 时 DataLoader 可复用 worker 进程，减少每 epoch 重启开销
        persistent_workers=bool(train.get("persistent_workers", True)),
        # 与 stage2 train.use_color_jitter 默认 false 对齐（Concept Bottleneck 少动颜色）
        use_color_jitter=bool(train.get("use_color_jitter", False)),
        lr_plateau_factor=float(train.get("lr_plateau_factor", 0.5)),
        lr_plateau_patience=max(1, int(train.get("lr_plateau_patience", 3))),
        lr_plateau_min=float(train.get("lr_plateau_min", 1e-6)),
        early_stop_enabled=bool(train.get("early_stop_enabled", True)),
        early_stop_patience=max(1, int(train.get("early_stop_patience", 10))),
        early_stop_qwk_tolerance=float(train.get("early_stop_qwk_tolerance", 0.001)),
        save_every_epochs=max(0, int(train.get("save_every_epochs", 0))),
        resume_stage3_from_last=bool(train.get("resume_stage3_from_last", False)),
        ce_class_weights=ce_class_weights_t,
        ce_label_smoothing=float(train.get("ce_label_smoothing", 0.1)),
        device=str(log.get("device", "cuda")),
        save_dir=str(log.get("save_dir", "./checkpoints_transfer")),
        log_dir=str(log.get("log_dir", "./logs_transfer")),
        save_config_snapshot=bool(log.get("save_config_snapshot", True)),
        use_tensorboard=bool(log.get("use_tensorboard", True)),
    )
