"""阶段三数据：CSV 图片路径 + 生态美标签；指标由模型从图像前向得到（不在 CSV 中作为训练输入）。"""

from __future__ import annotations

import os
from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from stage1.utils import read_csv_multi_encoding

_PATH_FALLBACK = ("file_path", "image_path", "image", "image_name", "new_image_name")


def _detect_path_column(df: pd.DataFrame, preferred: str) -> str:
    p = str(preferred).strip() if preferred else ""
    if p and p in df.columns:
        return p
    for c in _PATH_FALLBACK:
        if c in df.columns:
            return c
    raise ValueError("CSV 缺少图片路径列，可配置 data.image_path_col 或使用列名: " + ", ".join(_PATH_FALLBACK))


def _resolve_image_path(row: dict, images_dir: str, path_col: str) -> str:
    raw = row.get(path_col)
    if raw is None or not str(raw).strip():
        return ""
    raw = str(raw).strip()
    if os.path.isabs(raw):
        return os.path.normpath(raw)
    return os.path.normpath(os.path.join(images_dir, raw))


def filter_valid_image_label_rows(
    df: pd.DataFrame,
    images_dir: str,
    path_col: str,
    label_col: str,
    num_classes: int,
    label_offset: int,
    *,
    dropna_label: bool = True,
    drop_missing_images: bool = True,
) -> pd.DataFrame:
    if label_col not in df.columns:
        raise ValueError(f"CSV 缺少标签列 {label_col}")
    pc = _detect_path_column(df, path_col)

    out = df.copy()
    if dropna_label:
        out = out.dropna(subset=[label_col])
    out = out.reset_index(drop=True)

    paths: List[str] = []
    keep_rows: List[int] = []
    for i in range(len(out)):
        row = out.iloc[i]
        rd = row.to_dict()
        p = _resolve_image_path(rd, images_dir, pc)
        try:
            y_raw = int(row[label_col])
        except Exception:
            continue
        y = y_raw - int(label_offset)
        if y < 0 or y >= int(num_classes):
            continue
        if drop_missing_images and (not p or not os.path.isfile(p)):
            continue
        paths.append(p)
        keep_rows.append(i)

    if not keep_rows:
        raise RuntimeError(
            "无有效 (图片路径, 标签) 行，请检查 images_dir、路径列、label_offset 与 num_classes"
        )
    out = out.iloc[keep_rows].reset_index(drop=True)
    out["_stage3_abs_path"] = paths
    return out


def split_master_csv_to_train_val(
    master_csv: str,
    log_dir: str,
    val_ratio: float,
    seed: int,
    label_col: str,
    images_dir: str,
    image_path_col: str,
    num_classes: int,
    label_offset: int,
    *,
    split_dropna_label: bool = True,
    stratified_holdout: bool = True,
    drop_missing_images: bool = True,
) -> Tuple[str, str]:
    df = read_csv_multi_encoding(master_csv)
    df = filter_valid_image_label_rows(
        df,
        images_dir=images_dir,
        path_col=image_path_col,
        label_col=label_col,
        num_classes=num_classes,
        label_offset=label_offset,
        dropna_label=split_dropna_label,
        drop_missing_images=drop_missing_images,
    )
    n = len(df)
    if n < 2:
        raise ValueError(f"有效样本不足 2: n={n}")

    vr = float(val_ratio)
    if not (0.0 < vr < 1.0):
        raise ValueError(f"val_ratio 应在 (0,1)，当前: {vr}")

    train_idx: np.ndarray
    val_idx: np.ndarray
    used_stratified = False

    if stratified_holdout:
        try:
            from sklearn.model_selection import train_test_split

            y_strat = (pd.to_numeric(df[label_col], errors="coerce") - int(label_offset)).astype(int).to_numpy()
            train_df, val_df = train_test_split(
                df,
                test_size=vr,
                random_state=int(seed),
                shuffle=True,
                stratify=y_strat,
            )
            train_idx = train_df.index.to_numpy()
            val_idx = val_df.index.to_numpy()
            used_stratified = True
        except Exception as e:
            print(f"[stage3] 分层 hold-out 不可用（{e}），改用随机划分。")

    if not used_stratified:
        rng = np.random.RandomState(int(seed))
        indices = np.arange(n)
        rng.shuffle(indices)
        val_size = max(1, int(n * vr))
        val_idx = indices[:val_size]
        train_idx = indices[val_size:]
        if len(train_idx) == 0:
            train_idx = val_idx[:1]
            val_idx = val_idx[1:]

    os.makedirs(log_dir, exist_ok=True)
    out_train = os.path.join(log_dir, "stage3_auto_train.csv")
    out_val = os.path.join(log_dir, "stage3_auto_val.csv")
    df_out = df.drop(columns=["_stage3_abs_path"], errors="ignore")
    df_out.iloc[train_idx].reset_index(drop=True).to_csv(out_train, index=False, encoding="utf-8-sig")
    df_out.iloc[val_idx].reset_index(drop=True).to_csv(out_val, index=False, encoding="utf-8-sig")
    mode = "stratified" if used_stratified else "random"
    print(
        f"[stage3] auto_split ({mode}) -> train={out_train} ({len(train_idx)}), val={out_val} ({len(val_idx)})"
    )
    return out_train, out_val


def prepare_stage3_train_val_paths(
    csv_path: str,
    train_csv: str,
    val_csv: str,
    *,
    auto_split_from_csv: bool,
    val_ratio: float,
    seed: int,
    split_dropna_label: bool,
    label_col: str,
    images_dir: str,
    image_path_col: str,
    log_dir: str,
    num_classes: int,
    label_offset: int,
    stratified_holdout: bool = True,
    drop_missing_images: bool = True,
) -> Tuple[str, str]:
    if auto_split_from_csv:
        if not csv_path or not str(csv_path).strip():
            raise ValueError("auto_split_from_csv=true 时必须配置 data.csv_path")
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(f"总表不存在: {csv_path}")
        return split_master_csv_to_train_val(
            master_csv=csv_path,
            log_dir=log_dir,
            val_ratio=val_ratio,
            seed=seed,
            label_col=label_col,
            images_dir=images_dir,
            image_path_col=image_path_col,
            num_classes=num_classes,
            label_offset=label_offset,
            split_dropna_label=split_dropna_label,
            stratified_holdout=stratified_holdout,
            drop_missing_images=drop_missing_images,
        )
    return train_csv, val_csv


def build_transform(is_train: bool, use_color_jitter: bool) -> transforms.Compose:
    if is_train:
        if not use_color_jitter:
            return transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225],
                    ),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class BeautyConceptBottleneckDataset(Dataset):
    """图像 + 生态美整数标签（0..C-1）。"""

    def __init__(
        self,
        csv_path: str,
        images_dir: str,
        path_col: str,
        label_col: str,
        num_classes: int,
        label_offset: int,
        is_train: bool,
        use_color_jitter: bool,
        drop_missing_images: bool = True,
    ) -> None:
        df = read_csv_multi_encoding(csv_path)
        df = filter_valid_image_label_rows(
            df,
            images_dir=images_dir,
            path_col=path_col,
            label_col=label_col,
            num_classes=num_classes,
            label_offset=label_offset,
            dropna_label=True,
            drop_missing_images=drop_missing_images,
        )
        self.paths = df["_stage3_abs_path"].tolist()
        yr = pd.to_numeric(df[label_col], errors="coerce")
        self.labels = (yr - int(label_offset)).astype(np.int64).to_numpy()
        df.drop(columns=["_stage3_abs_path"], inplace=True, errors="ignore")
        self.transform = build_transform(is_train=is_train, use_color_jitter=use_color_jitter)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        y = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return img, y


class BeautyConceptListDataset(Dataset):
    """由路径列表与标签数组子集构造（K 折）。"""

    def __init__(
        self,
        paths: Sequence[str],
        labels: Sequence[int],
        is_train: bool,
        use_color_jitter: bool,
    ) -> None:
        self.paths = list(paths)
        self.labels = list(labels)
        self.transform = build_transform(is_train=is_train, use_color_jitter=use_color_jitter)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, y


def collect_paths_labels_from_dataframe(
    df: pd.DataFrame,
    images_dir: str,
    path_col: str,
    label_col: str,
    num_classes: int,
    label_offset: int,
    *,
    drop_missing_images: bool = True,
) -> Tuple[List[str], np.ndarray]:
    df = filter_valid_image_label_rows(
        df,
        images_dir=images_dir,
        path_col=path_col,
        label_col=label_col,
        num_classes=num_classes,
        label_offset=label_offset,
        dropna_label=True,
        drop_missing_images=drop_missing_images,
    )
    paths = df["_stage3_abs_path"].tolist()
    yr = pd.to_numeric(df[label_col], errors="coerce")
    y = (yr - int(label_offset)).astype(np.int64).to_numpy()
    return paths, y


def load_master_dataframe_for_kfold(
    csv_path: str,
    train_csv: str,
    val_csv: str,
    image_path_col: str,
    label_col: str,
) -> pd.DataFrame:
    if csv_path and str(csv_path).strip() and os.path.isfile(csv_path):
        df = read_csv_multi_encoding(csv_path)
    elif os.path.isfile(train_csv) and os.path.isfile(val_csv):
        d1 = read_csv_multi_encoding(train_csv)
        d2 = read_csv_multi_encoding(val_csv)
        df = pd.concat([d1, d2], axis=0).reset_index(drop=True)
    else:
        raise ValueError(
            "K 折需要 data.csv_path（全集），或同时提供有效的 train_csv 与 val_csv 以合并。"
        )
    pc = _detect_path_column(df, image_path_col)
    if label_col not in df.columns:
        raise ValueError(f"全集 CSV 缺少标签列: {label_col}")
    df = df.drop_duplicates(subset=[pc, label_col], keep="first").reset_index(drop=True)
    return df


def build_stage3_image_loaders_from_indices(
    all_paths: List[str],
    all_labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    batch_size: int,
    num_workers: int,
    use_color_jitter: bool,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    tr_paths = [all_paths[i] for i in train_idx]
    tr_y = [int(all_labels[i]) for i in train_idx]
    va_paths = [all_paths[i] for i in val_idx]
    va_y = [int(all_labels[i]) for i in val_idx]
    train_ds = BeautyConceptListDataset(tr_paths, tr_y, is_train=True, use_color_jitter=use_color_jitter)
    val_ds = BeautyConceptListDataset(va_paths, va_y, is_train=False, use_color_jitter=False)

    dl_common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    if int(num_workers) > 0:
        dl_common["prefetch_factor"] = int(prefetch_factor)
        dl_common["persistent_workers"] = bool(persistent_workers)

    return (
        DataLoader(train_ds, shuffle=True, **dl_common),
        DataLoader(val_ds, shuffle=False, **dl_common),
    )


def build_stage3_image_loaders(
    train_csv: str,
    val_csv: str,
    images_dir: str,
    image_path_col: str,
    label_col: str,
    num_classes: int,
    label_offset: int,
    batch_size: int,
    num_workers: int,
    use_color_jitter: bool,
    *,
    drop_missing_images: bool = True,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = BeautyConceptBottleneckDataset(
        csv_path=train_csv,
        images_dir=images_dir,
        path_col=image_path_col,
        label_col=label_col,
        num_classes=num_classes,
        label_offset=label_offset,
        is_train=True,
        use_color_jitter=use_color_jitter,
        drop_missing_images=drop_missing_images,
    )
    val_ds = BeautyConceptBottleneckDataset(
        csv_path=val_csv,
        images_dir=images_dir,
        path_col=image_path_col,
        label_col=label_col,
        num_classes=num_classes,
        label_offset=label_offset,
        is_train=False,
        use_color_jitter=False,
        drop_missing_images=drop_missing_images,
    )
    dl_common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory)
    if int(num_workers) > 0:
        dl_common["prefetch_factor"] = int(prefetch_factor)
        dl_common["persistent_workers"] = bool(persistent_workers)
    return (
        DataLoader(train_ds, shuffle=True, **dl_common),
        DataLoader(val_ds, shuffle=False, **dl_common),
    )
