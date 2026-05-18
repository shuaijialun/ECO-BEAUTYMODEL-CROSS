#该脚本主要功能是从一个CSV文件中读取图片路径，找到对应的图片文件，调整其大小为256x256，并将调整后的图片保存到一个新的目录中。脚本会处理路径的兼容性问题，并且在处理过程中会统计成功调整大小的图片数量和缺失或失败的图片数量。最终输出调整后的图片目录路径。
import os
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm


def pick_path_col(df: pd.DataFrame) -> str:
    # 兼容你数据里常见的列名
    for c in ["file_path", "image_path", "image", "image_name"]:
        if c in df.columns:
            return c
    raise ValueError(f"CSV中找不到路径列，现有列: {list(df.columns)}")


def resolve_src_path(raw: str, old_images_dir: Path) -> Path:
    raw = str(raw).strip()
    p = Path(raw)
    if p.is_absolute():
        return p
    return old_images_dir / raw


def compute_rel_path(src_path: Path, old_images_dir: Path) -> Path:
    """
    目标：在 images_256 下复刻 old_images_dir 下的相对结构。
    - 若 src_path 在 old_images_dir 内：用相对路径
    - 否则：退化成只保留最后两级/文件名，避免写到同名冲突（你也可按需改）
    """
    try:
        return src_path.relative_to(old_images_dir)
    except Exception:
        # 退化策略：保留末两级目录 + 文件名（可按你的数据再调整）
        parts = src_path.parts
        if len(parts) >= 3:
            return Path(parts[-3]) / parts[-2] / parts[-1]
        return Path(src_path.name)


def resize_one(src: Path, dst: Path, size=(256, 256)) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return True
    with Image.open(src) as im:
        im = im.convert("RGB")
        im = im.resize(size, resample=Image.BICUBIC)
        im.save(dst, format="JPEG", quality=95, subsampling=0, optimize=True)
    return True


def main():
    # 你总表（包含所有训练会用到的图片路径）
    csv_path = Path(r"D:\deeplearning\testmodel 1229\data\Labels\all_metrics_utf8.csv")
    # 旧图像根目录（当前训练用的 images_dir）
    old_images_dir = Path(r"D:\deeplearning\testmodel 1229\data\images")
    # 新图像根目录（输出）
    new_images_dir = Path(r"D:\deeplearning\testmodel 1229\data\images_256")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    path_col = pick_path_col(df)

    miss = 0
    ok = 0
    seen = set()

    for raw in tqdm(df[path_col].tolist(), desc="Resizing"):
        if raw in seen:
            continue
        seen.add(raw)

        src = resolve_src_path(raw, old_images_dir)
        if not src.exists():
            miss += 1
            continue

        rel = compute_rel_path(src, old_images_dir)
        # 统一后缀为 .jpg（你也可保留原后缀）
        dst = (new_images_dir / rel).with_suffix(".jpg")

        try:
            resize_one(src, dst, size=(256, 256))
            ok += 1
        except Exception:
            miss += 1

    print(f"done. resized_ok={ok}, missing_or_failed={miss}, unique={len(seen)}")
    print(f"output_dir: {new_images_dir}")


if __name__ == "__main__":
    main()