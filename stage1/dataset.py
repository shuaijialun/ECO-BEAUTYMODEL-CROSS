"""阶段一数据集（训练适配版 A 模式）：读图 + 输出 Tensor 标签。

注意：
- 这里只做“读取”，不做标签缩放、MinMax、Yeo-Johnson 等数学变换（避免重复变换导致数值混乱）。
- 图像 transform 与 DataLoader 组装也统一放在本文件，外部脚本只调用 `create_dataloader`。
"""

import os
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


class LandscapeDataset(Dataset):
    """景观图像数据集：指标预训练(task=metrics)或评分微调(task=scoring)。"""

    def __init__(
        self,
        csv_path: str,
        images_dir: str,
        task: str = "metrics",
        transform=None,
        drop_missing_images: bool = True,
        max_missing_report: int = 5,
    ):
        # 1) 临时读取 CSV（只用于初始化解析）
        try:
            df_temp = pd.read_csv(csv_path, encoding="utf-8-sig")
        except Exception:
            df_temp = pd.read_csv(csv_path)

        self.images_dir = images_dir
        self.task = task
        self.transform = transform
        self.drop_missing_images = bool(drop_missing_images)

        # 指标列（11 指标优先；否则兼容旧 5 指标；否则取候选交集）
        metrics_11 = [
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
        metrics_5_legacy = [
            "green_view",
            "sky_openness",
            "water_openness",
            "habitat_diversity",
            "natural_element",
        ]

        if self.task == "metrics":
            cols = set(df_temp.columns.astype(str))
            if all(c in cols for c in metrics_11):
                self.metric_columns = metrics_11
            elif all(c in cols for c in metrics_5_legacy):
                self.metric_columns = metrics_5_legacy
            else:
                candidates = metrics_11 + metrics_5_legacy
                self.metric_columns = [c for c in candidates if c in cols]
                if len(self.metric_columns) == 0:
                    raise ValueError(
                        "未在CSV中找到可用的指标列。请确认CSV包含 11指标列或旧版5指标列。"
                    )

        # 2) 抽离为最极简的数据结构
        # A. 图片路径：解析为 Python List[str]
        temp_paths: List[str] = []
        for _, row in df_temp.iterrows():
            try:
                p = self._resolve_image_path(row.to_dict())
            except Exception:
                p = ""
            temp_paths.append(p)

        # B. 标签：一次性提取为紧凑的 NumPy 数组（float32）
        if self.task == "metrics":
            temp_labels = df_temp[self.metric_columns].values.astype(np.float32)
        else:
            score_col = "score" if "score" in df_temp.columns else "final_score"
            temp_labels = df_temp[score_col].values.astype(np.float32)

        # 释放 pandas 占用
        del df_temp

        # 3) 缺失图片过滤（避免训练中途崩溃）
        self.image_paths: List[str] = []
        valid_labels: List[Any] = []
        missing_examples: List[str] = []
        missing_n = 0

        for i, p in enumerate(temp_paths):
            ok = bool(p) and os.path.exists(p)
            if ok:
                self.image_paths.append(p)
                valid_labels.append(temp_labels[i])
            else:
                missing_n += 1
                if len(missing_examples) < int(max_missing_report):
                    missing_examples.append(p or "<empty_path>")

        if missing_n > 0:
            print(
                f"⚠️ 发现缺失图片: {missing_n}/{len(temp_paths)} 条。"
                + (" 已自动剔除缺失样本。" if self.drop_missing_images else " 将在读取时触发报错。")
            )
            if missing_examples:
                print("  缺失示例(前几条):")
                for ex in missing_examples:
                    print(f"   - {ex}")

            if not self.drop_missing_images:
                self.image_paths = temp_paths
                self.labels = temp_labels
            else:
                # 保证连续内存，便于快速索引
                self.labels = np.asarray(valid_labels, dtype=np.float32)
        else:
            self.image_paths = temp_paths
            self.labels = temp_labels

    def __len__(self):
        return len(self.image_paths)

    def _resolve_image_path(self, row: Dict[str, Any]) -> str:
        # 兼容 file_path / image_path / image / image_name
        def _has_value(k: str) -> bool:
            if k not in row:
                return False
            v = row.get(k)
            if v is None:
                return False
            try:
                if pd.isna(v):
                    return False
            except Exception:
                pass
            s = str(v).strip()
            return len(s) > 0

        if _has_value("file_path"):
            raw = str(row["file_path"]).strip()
        elif _has_value("image_path"):
            raw = str(row["image_path"]).strip()
        elif _has_value("image"):
            raw = str(row["image"]).strip()
        elif _has_value("image_name"):
            raw = str(row["image_name"]).strip()
        else:
            raise ValueError("CSV文件中必须包含 file_path/image_path 或 image/image_name 列")

        # 绝对路径直接用；相对路径挂到 images_dir 下
        if os.path.isabs(raw):
            return raw
        return os.path.join(self.images_dir, raw)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label_tensor = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label_tensor


def build_transform(is_train: bool, use_color_jitter: Optional[bool] = None):
    """构建默认 transform（只做图像增强，不做任何标签变换）。"""
    if is_train:
        if use_color_jitter is False:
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
                transforms.ColorJitter(
                    brightness=0.1,
                    contrast=0.1,
                    saturation=0.1,
                    hue=0.05,
                ),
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
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def create_dataloader(
    csv_path: str,
    images_dir: str,
    task: str = "metrics",
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    is_train: bool = True,
    use_color_jitter: Optional[bool] = None,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    persistent_workers: bool = True,
):
    """给训练脚本用的统一 DataLoader 入口。"""
    transform = build_transform(is_train=is_train, use_color_jitter=use_color_jitter)
    dataset = LandscapeDataset(
        csv_path=csv_path,
        images_dir=images_dir,
        task=task,
        transform=transform,
    )
    dl_kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    # 只有 num_workers>0 时，prefetch_factor/persistent_workers 才有效（否则会抛参数校验错误）
    if int(num_workers) > 0:
        dl_kwargs["prefetch_factor"] = int(prefetch_factor)
        dl_kwargs["persistent_workers"] = bool(persistent_workers)
    return DataLoader(dataset, **dl_kwargs)