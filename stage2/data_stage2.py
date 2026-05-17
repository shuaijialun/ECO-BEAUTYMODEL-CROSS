from __future__ import annotations

"""
阶段二数据入口。

- 图像：仍由 stage1.dataset 的 transform（Resize/增强/Normalize）处理。
- 标签：若已通过 stage2/prepare_mtl_labels.py 写入总表 csv_path，可配置 attach_mtl_labels：
  用总表中的 11 维标签按图片路径覆盖 train_csv/val_csv 中的同名列（仅「传输」变换后的标签，不再做数学变换）。
- 仅有一张总表时：设 auto_split_from_csv=true，按 val_ratio + seed 在 log_dir 生成 train/val CSV。
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from stage1.dataset import create_dataloader


METRICS_11: List[str] = [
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

_PATH_COLUMNS = ("file_path", "image_path", "image", "image_name")


def read_csv_multi_encoding(path: str) -> pd.DataFrame:
    """读取单个 CSV（多编码兜底）。"""
    encodings = ["utf-8-sig", "utf-8", "gbk", "gb2312"]
    last_err = None
    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[data_stage2] 读取 {path} 成功 (编码 {enc})")
            return df
        except Exception as e:
            last_err = e
    raise ValueError(f"无法读取 CSV: {path}, last_error={last_err}")


def read_train_val_csv_multi_encoding(train_csv: str, val_csv: str) -> pd.DataFrame:
    """读取 train/val CSV 并纵向合并，用于检查列或统计。"""
    df_train = read_csv_multi_encoding(train_csv)
    df_val = read_csv_multi_encoding(val_csv)
    return pd.concat([df_train, df_val], axis=0).reset_index(drop=True)


def _detect_path_column(df: pd.DataFrame) -> str:
    for c in _PATH_COLUMNS:
        if c in df.columns:
            return c
    raise ValueError(
        "CSV 缺少路径列，需要之一: " + ", ".join(_PATH_COLUMNS)
    )


def _norm_join_key(val, images_dir: str) -> str:
    """与 LandscapeDataset._resolve_image_path 一致的路径语义，用于与 MTL 总表对齐。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = str(val).strip()
    if not s:
        return ""
    if os.path.isabs(s):
        full = s
    else:
        full = os.path.join(images_dir, s)
    return os.path.normcase(os.path.normpath(full))


def _add_join_key(df: pd.DataFrame, images_dir: str) -> Tuple[pd.DataFrame, str]:
    col = _detect_path_column(df)
    out = df.copy()
    out["_join_key"] = out[col].map(lambda v: _norm_join_key(v, images_dir))
    return out, col


def split_master_csv_to_train_val(
    master_csv: str,
    log_dir: str,
    val_ratio: float,
    seed: int,
    dropna_metrics: bool = True,
) -> Tuple[str, str]:
    """
    从单张总表随机划分 train/val，写出到 log_dir/stage2_auto_train.csv 与 stage2_auto_val.csv。
    与阶段一划分逻辑一致：shuffle 后前 val_ratio 比例为验证集（至少 1 条）。
    """
    df = read_csv_multi_encoding(master_csv)
    _detect_path_column(df)

    for m in METRICS_11:
        if m not in df.columns:
            raise ValueError(f"总表缺少指标列: {m}")

    if dropna_metrics:
        n0 = len(df)
        df = df.dropna(subset=METRICS_11).reset_index(drop=True)
        dropped = n0 - len(df)
        if dropped:
            print(
                f"[data_stage2] auto_split: 已剔除 11 指标含 NaN 的行 {dropped}，剩余 {len(df)}"
            )

    n = len(df)
    if n < 2:
        raise ValueError(f"总表有效行数不足 2，无法划分: n={n}")

    vr = float(val_ratio)
    if not (0.0 < vr < 1.0):
        raise ValueError(f"val_ratio 应在 (0,1) 内，当前: {vr}")

    rng = np.random.RandomState(int(seed))
    indices = np.arange(n)
    rng.shuffle(indices)

    val_size = max(1, int(n * vr))
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]
    if len(train_idx) == 0:
        train_idx = val_idx[:1]
        val_idx = val_idx[1:]

    df_train = df.iloc[train_idx].reset_index(drop=True)
    df_val = df.iloc[val_idx].reset_index(drop=True)

    os.makedirs(log_dir, exist_ok=True)
    out_train = os.path.join(log_dir, "stage2_auto_train.csv")
    out_val = os.path.join(log_dir, "stage2_auto_val.csv")
    df_train.to_csv(out_train, index=False, encoding="utf-8-sig")
    df_val.to_csv(out_val, index=False, encoding="utf-8-sig")
    print(
        f"[data_stage2] auto_split: train={len(df_train)}, val={len(df_val)}, "
        f"val_ratio≈{len(df_val)/n:.3f}\n"
        f"  -> {out_train}\n  -> {out_val}"
    )
    return out_train, out_val


def merge_split_with_mtl_labels(
    split_df: pd.DataFrame,
    mtl_df: pd.DataFrame,
    images_dir: str,
    split_name: str,
) -> pd.DataFrame:
    """
    用 MTL 总表中的 METRICS_11 列覆盖 split 表中对应列（按规范化路径匹配）。
    合并后丢弃无法匹配到标签的行（避免训练出现 NaN label）。
    """
    for m in METRICS_11:
        if m not in mtl_df.columns:
            raise ValueError(f"MTL 总表缺少指标列: {m}")

    split_aug, _ = _add_join_key(split_df, images_dir)
    mtl_aug, _ = _add_join_key(mtl_df, images_dir)

    mtl_small = mtl_aug[["_join_key"] + METRICS_11].drop_duplicates("_join_key", keep="first")

    # 去掉 split 里旧的 11 维，避免 merge 列名冲突
    drop_m = [c for c in METRICS_11 if c in split_aug.columns]
    base = split_aug.drop(columns=drop_m, errors="ignore")
    merged = base.merge(mtl_small, on="_join_key", how="left")
    merged = merged.drop(columns=["_join_key"])

    n_before = len(merged)
    merged = merged.dropna(subset=METRICS_11).reset_index(drop=True)
    n_drop = n_before - len(merged)
    if n_drop:
        print(
            f"[data_stage2] {split_name}: 与 MTL 总表合并后剔除标签缺失行 {n_drop}，"
            f"保留 {len(merged)}"
        )
    return merged


def resolve_stage2_train_val_csv(
    train_csv: str,
    val_csv: str,
    mtl_labels_csv: Optional[str],
    attach_mtl_labels: bool,
    images_dir: str,
    log_dir: str,
) -> Tuple[str, str]:
    """
    若 attach_mtl_labels 且提供 mtl_labels_csv，则生成
    log_dir/stage2_train_mtl_labels.csv 与 stage2_val_mtl_labels.csv 并返回其路径；
    否则返回原始的 train_csv, val_csv。
    """
    if not attach_mtl_labels:
        return train_csv, val_csv
    if not mtl_labels_csv or not str(mtl_labels_csv).strip():
        raise ValueError("attach_mtl_labels=true 时需要配置 data.csv_path（MTL 标签总表）")
    if not os.path.isfile(mtl_labels_csv):
        raise FileNotFoundError(f"MTL 标签总表不存在: {mtl_labels_csv}")

    os.makedirs(log_dir, exist_ok=True)
    out_train = os.path.join(log_dir, "stage2_train_mtl_labels.csv")
    out_val = os.path.join(log_dir, "stage2_val_mtl_labels.csv")

    df_mtl = read_csv_multi_encoding(mtl_labels_csv)
    df_train = read_csv_multi_encoding(train_csv)
    df_val = read_csv_multi_encoding(val_csv)

    train_m = merge_split_with_mtl_labels(df_train, df_mtl, images_dir, "train")
    val_m = merge_split_with_mtl_labels(df_val, df_mtl, images_dir, "val")

    train_m.to_csv(out_train, index=False, encoding="utf-8-sig")
    val_m.to_csv(out_val, index=False, encoding="utf-8-sig")
    print(f"[data_stage2] 已写出带 MTL 标签的划分表:\n  train -> {out_train}\n  val   -> {out_val}")
    return out_train, out_val


def prepare_stage2_train_val_paths(
    csv_path: str,
    train_csv: str,
    val_csv: str,
    *,
    auto_split_from_csv: bool,
    val_ratio: float,
    seed: int,
    split_dropna_metrics: bool,
    attach_mtl_labels: bool,
    images_dir: str,
    log_dir: str,
) -> Tuple[str, str]:
    """
    统一入口：
    - auto_split_from_csv：只读 csv_path 总表，划分后返回生成的 train/val 路径；
    - 否则若 attach_mtl_labels：用总表覆盖划分表标签；
    - 否则：返回配置的 train_csv, val_csv。
    """
    if auto_split_from_csv:
        if not csv_path or not str(csv_path).strip():
            raise ValueError("auto_split_from_csv=true 时必须配置 data.csv_path（总表路径）")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"总表不存在: {csv_path}")
        t, v = split_master_csv_to_train_val(
            master_csv=csv_path,
            log_dir=log_dir,
            val_ratio=val_ratio,
            seed=seed,
            dropna_metrics=split_dropna_metrics,
        )
        if attach_mtl_labels:
            print(
                "[data_stage2] 已在总表上 auto_split，标签无需再 attach，已忽略 attach_mtl_labels。"
            )
        return t, v

    if attach_mtl_labels:
        return resolve_stage2_train_val_csv(
            train_csv=train_csv,
            val_csv=val_csv,
            mtl_labels_csv=csv_path,
            attach_mtl_labels=True,
            images_dir=images_dir,
            log_dir=log_dir,
        )
    return train_csv, val_csv


def compute_label_scales(
    df_all: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    preprocessed_labels: bool = False,
) -> Dict[str, float]:
    """
    若 preprocessed_labels=True：假定标签已在 prepare_mtl_labels 中与 Stage1 一致（约 0~1），
    返回全 1，不在此做任何缩放（数据集亦原样读取标签）。

    否则：按列 max_abs 估计量纲（兼容未做 MTL 变换的旧 CSV，仅作日志/兼容）。
    """
    metrics = metrics or METRICS_11
    cols_all = set(df_all.columns.astype(str))
    if not all(c in cols_all for c in metrics):
        missing = [c for c in metrics if c not in cols_all]
        raise ValueError(f"阶段二 CSV 缺少指标列: {missing}")

    if preprocessed_labels:
        return {col: 1.0 for col in metrics}

    label_scales: Dict[str, float] = {}
    for col in metrics:
        max_abs = float(df_all[col].abs().max())
        label_scales[col] = 1.0 if (max_abs <= 1.0 or np.isclose(max_abs, 0.0)) else max_abs
    return label_scales


def build_stage2_loaders(
    train_csv: str,
    val_csv: str,
    images_dir: str,
    batch_size: int,
    num_workers: int,
    use_color_jitter: bool,
):
    """
    构建阶段二 DataLoader。标签直接来自 CSV 数值；图像由 create_dataloader 内 transform 处理。
    （stage1.dataset 不在此处对标签做额外缩放。）
    """
    train_loader = create_dataloader(
        csv_path=train_csv,
        images_dir=images_dir,
        task="metrics",
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        is_train=True,
        use_color_jitter=use_color_jitter,
    )
    val_loader = create_dataloader(
        csv_path=val_csv,
        images_dir=images_dir,
        task="metrics",
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        is_train=False,
        use_color_jitter=use_color_jitter,
    )
    metric_columns = getattr(train_loader.dataset, "metric_columns", None)
    if not metric_columns:
        raise RuntimeError("无法从数据集中获取 metric_columns，请检查 stage1/dataset.py。")
    return train_loader, val_loader, list(metric_columns)


def map_loss_weights(metric_columns: List[str], loss_weights_cfg: Dict[str, float]) -> List[float]:
    """将 loss_weights 配置（dict）映射到与 metric_columns 对齐的列表。"""
    return [float(loss_weights_cfg.get(name, 1.0)) for name in metric_columns]
