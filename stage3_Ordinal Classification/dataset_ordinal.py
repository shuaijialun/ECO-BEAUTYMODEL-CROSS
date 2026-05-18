from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


DEFAULT_ENCODINGS = (
    "utf-8",
    "utf-8-sig",
    "gb18030",
    "gbk",
    "cp936",
    "utf-16",
    "utf-16-le",
    "utf-16-be",
    "big5",
    "latin1",
)
PATH_FALLBACKS = ("image_path", "file_path", "image", "image_name", "new_image_name")


def read_csv_with_fallback(csv_path: str | os.PathLike[str], encoding: Optional[str] = None) -> pd.DataFrame:
    path = Path(csv_path)
    encodings = (encoding,) if encoding else DEFAULT_ENCODINGS
    errors: list[str] = []
    for enc in encodings:
        if not enc:
            continue
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeError as exc:
            errors.append(f"{enc}: {exc}")
    detail = "\n".join(errors[-5:])
    raise UnicodeError(f"Could not decode CSV {path}. Recent errors:\n{detail}")


def detect_path_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred and preferred in df.columns:
        return preferred
    for col in PATH_FALLBACKS:
        if col in df.columns:
            return col
    raise ValueError(f"CSV is missing an image path column. Tried: {', '.join(PATH_FALLBACKS)}")


def resolve_image_path(raw: object, images_dir: str) -> str:
    if raw is None or not str(raw).strip():
        return ""
    raw_s = str(raw).strip()
    if os.path.isabs(raw_s):
        return os.path.normpath(raw_s)
    if images_dir:
        return os.path.normpath(os.path.join(images_dir, raw_s))
    return os.path.normpath(raw_s)


def build_transform(is_train: bool, use_color_jitter: bool) -> transforms.Compose:
    ops: list = [transforms.Resize((224, 224))]
    if is_train:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
        if use_color_jitter:
            ops.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(ops)


def load_ordinal_dataframe(
    csv_path: str,
    *,
    image_path_col: str,
    label_col: str,
    label_offset: int,
    num_classes: int,
    images_dir: str,
    drop_missing_images: bool,
    encoding: Optional[str] = None,
) -> pd.DataFrame:
    df = read_csv_with_fallback(csv_path, encoding=encoding)
    if label_col not in df.columns:
        raise ValueError(f"CSV {csv_path} is missing label column {label_col}")
    pc = detect_path_column(df, image_path_col)
    out = df.dropna(subset=[label_col]).copy().reset_index(drop=True)
    labels = pd.to_numeric(out[label_col], errors="coerce")
    keep: list[int] = []
    paths: list[str] = []
    label_indices: list[int] = []
    for i, row in out.iterrows():
        if pd.isna(labels.iloc[i]):
            continue
        raw_label = int(labels.iloc[i])
        idx = raw_label - int(label_offset)
        if idx < 0 or idx >= int(num_classes):
            continue
        path = resolve_image_path(row[pc], images_dir)
        if drop_missing_images and (not path or not os.path.isfile(path)):
            continue
        keep.append(i)
        paths.append(path)
        label_indices.append(idx)
    if not keep:
        raise RuntimeError(f"No valid image-label rows found in {csv_path}")
    out = out.iloc[keep].reset_index(drop=True)
    out["_abs_image_path"] = paths
    out["_label_index"] = np.asarray(label_indices, dtype=np.int64)
    return out


class OrdinalImageDataset(Dataset):
    def __init__(
        self,
        csv_path: str,
        *,
        image_path_col: str,
        label_col: str,
        label_offset: int,
        num_classes: int,
        images_dir: str,
        is_train: bool,
        use_color_jitter: bool,
        drop_missing_images: bool = True,
        encoding: Optional[str] = None,
    ) -> None:
        self.df = load_ordinal_dataframe(
            csv_path,
            image_path_col=image_path_col,
            label_col=label_col,
            label_offset=label_offset,
            num_classes=num_classes,
            images_dir=images_dir,
            drop_missing_images=drop_missing_images,
            encoding=encoding,
        )
        self.paths = self.df["_abs_image_path"].tolist()
        self.labels = self.df["_label_index"].astype(np.int64).to_numpy()
        self.transform = build_transform(is_train=is_train, use_color_jitter=use_color_jitter)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(image), torch.tensor(int(self.labels[idx]), dtype=torch.long)


def build_loaders(
    train_csv: str,
    val_csv: str,
    test_csv: str,
    *,
    image_path_col: str,
    label_col: str,
    label_offset: int,
    num_classes: int,
    images_dir: str,
    batch_size: int,
    num_workers: int,
    use_color_jitter: bool,
    drop_missing_images: bool,
    persistent_workers: bool,
    encoding: Optional[str] = None,
) -> tuple[DataLoader, DataLoader, DataLoader, OrdinalImageDataset]:
    train_ds = OrdinalImageDataset(
        train_csv,
        image_path_col=image_path_col,
        label_col=label_col,
        label_offset=label_offset,
        num_classes=num_classes,
        images_dir=images_dir,
        is_train=True,
        use_color_jitter=use_color_jitter,
        drop_missing_images=drop_missing_images,
        encoding=encoding,
    )
    val_ds = OrdinalImageDataset(
        val_csv,
        image_path_col=image_path_col,
        label_col=label_col,
        label_offset=label_offset,
        num_classes=num_classes,
        images_dir=images_dir,
        is_train=False,
        use_color_jitter=False,
        drop_missing_images=drop_missing_images,
        encoding=encoding,
    )
    test_ds = OrdinalImageDataset(
        test_csv,
        image_path_col=image_path_col,
        label_col=label_col,
        label_offset=label_offset,
        num_classes=num_classes,
        images_dir=images_dir,
        is_train=False,
        use_color_jitter=False,
        drop_missing_images=drop_missing_images,
        encoding=encoding,
    )
    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    if int(num_workers) > 0:
        common["persistent_workers"] = bool(persistent_workers)
        common["prefetch_factor"] = 2
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
        train_ds,
    )


def label_counts(labels: Sequence[int], num_classes: int) -> dict[int, int]:
    arr = np.asarray(labels, dtype=np.int64)
    return {int(i): int((arr == i).sum()) for i in range(int(num_classes))}
