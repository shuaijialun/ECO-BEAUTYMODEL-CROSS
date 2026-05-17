#!/usr/bin/env python
"""
离线生成阶段三混淆矩阵（无需训练）。

将训练机上的「配置 YAML + checkpoint + 验证集 CSV + 图片目录」拷到本机后执行即可。

示例（在项目根目录）::

    python stage3/generate_confusion_matrix_offline.py ^
      --config stage3/stage3_config.yaml ^
      --checkpoint checkpoints_transfer/stage3_cbm_best.pth ^
      --val-csv testdata/val.csv ^
      --images-dir testdata/eco-scoring_images ^
      --output confusion_matrix.png

checkpoint 须为阶段三保存的完整 state（含 backbone / metric_heads / concept_bn / beauty_classifier），
与当前模型结构一致；仅分类头权重时 load 会报错，需使用完整 .pth。
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage3.config_stage3 import load_stage3_cfg  # noqa: E402
from stage3.data_stage3 import BeautyConceptBottleneckDataset  # noqa: E402
from stage3.model_stage3 import Stage3ConceptBottleneckModel  # noqa: E402
from stage3.trainer_stage3 import (  # noqa: E402
    collect_val_predictions,
    save_stage3_confusion_matrix_png,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="离线：阶段三 checkpoint → 验证集混淆矩阵 PNG")
    p.add_argument("--config", type=str, default="stage3/stage3_config.yaml", help="阶段三 YAML")
    p.add_argument("--checkpoint", type=str, required=True, help="*.pth（含 model_state_dict）")
    p.add_argument(
        "--val-csv",
        type=str,
        default="",
        help="验证集 CSV（列与训练时一致）；不填则尝试用配置中的 val_csv 路径",
    )
    p.add_argument(
        "--images-dir",
        type=str,
        default="",
        help="图片根目录；不填则用配置 data.images_dir",
    )
    p.add_argument(
        "--output",
        "-o",
        type=str,
        default="",
        help="输出 PNG 路径；默认当前目录 stage3_confusion_matrix.png",
    )
    p.add_argument("--batch-size", type=int, default=0, help="0 表示使用配置中的 batch_size")
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers，离线默认 0")
    p.add_argument(
        "--device",
        type=str,
        default="",
        help="cuda / cpu；不填则 cuda 可用时用 cuda",
    )
    p.add_argument(
        "--no-strict",
        action="store_true",
        help="load_state_dict(strict=False)，仅当键不完全对齐时尝试",
    )
    return p.parse_args()


def _resolve_val_csv(cfg, val_csv_arg: str) -> str:
    if val_csv_arg and str(val_csv_arg).strip():
        path = os.path.abspath(str(val_csv_arg).strip())
        if not os.path.isfile(path):
            raise FileNotFoundError(f"--val-csv 不存在: {path}")
        return path
    cand = os.path.abspath(cfg.val_csv) if cfg.val_csv else ""
    if cand and os.path.isfile(cand):
        return cand
    raise FileNotFoundError(
        "未找到验证集 CSV。请用 --val-csv 指定（离线环境建议始终显式传入）。"
        f" 配置中的 val_csv={cfg.val_csv!r}"
    )


def _resolve_images_dir(cfg, images_dir_arg: str) -> str:
    if images_dir_arg and str(images_dir_arg).strip():
        path = os.path.abspath(str(images_dir_arg).strip())
        if not os.path.isdir(path):
            raise FileNotFoundError(f"--images-dir 不是目录: {path}")
        return path
    path = os.path.abspath(cfg.images_dir)
    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"图片目录不存在: {path}。请用 --images-dir 指定拷贝后的图片根目录。"
        )
    return path


def main() -> None:
    args = parse_args()
    cfg = load_stage3_cfg(args.config)
    ckpt_path = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt_path}")

    val_csv = _resolve_val_csv(cfg, args.val_csv)
    images_dir = _resolve_images_dir(cfg, args.images_dir)

    if args.device.strip():
        device = torch.device(args.device.strip())
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    bs = int(cfg.batch_size) if int(args.batch_size) <= 0 else int(args.batch_size)
    nw = max(0, int(args.num_workers))

    out_png = args.output.strip()
    if not out_png:
        out_png = os.path.join(os.getcwd(), "stage3_confusion_matrix.png")
    else:
        out_png = os.path.abspath(out_png)

    print(f"[CM] config={args.config}")
    print(f"[CM] checkpoint={ckpt_path}")
    print(f"[CM] val_csv={val_csv}")
    print(f"[CM] images_dir={images_dir}")
    print(f"[CM] device={device} batch_size={bs} num_workers={nw}")

    model = Stage3ConceptBottleneckModel(
        backbone_name=cfg.backbone,
        pretrained=cfg.pretrained,
        num_metrics=cfg.num_metrics,
        num_beauty_classes=cfg.num_classes,
        beauty_hidden_dim=int(cfg.beauty_hidden_dim),
        beauty_dropout=cfg.beauty_dropout,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    if not isinstance(state, dict):
        raise TypeError("checkpoint 中未找到 model_state_dict 或顶层 state dict")

    load_strict = not bool(args.no_strict)
    incompatible = model.load_state_dict(state, strict=load_strict)
    if not load_strict:
        print(f"[CM] load_state_dict(strict=False) missing_keys={len(incompatible.missing_keys)} "
              f"unexpected={len(incompatible.unexpected_keys)}")

    val_ds = BeautyConceptBottleneckDataset(
        csv_path=val_csv,
        images_dir=images_dir,
        path_col=cfg.image_path_col,
        label_col=cfg.label_col,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        is_train=False,
        use_color_jitter=False,
        drop_missing_images=cfg.drop_missing_images,
    )
    if len(val_ds) == 0:
        raise RuntimeError("验证集样本数为 0，请检查 CSV 与 images_dir")

    dl_kw: dict = dict(batch_size=bs, shuffle=False, num_workers=nw, pin_memory=device.type == "cuda")
    if nw > 0:
        dl_kw["persistent_workers"] = False
        dl_kw["prefetch_factor"] = 2
    val_loader = DataLoader(val_ds, **dl_kw)

    y_t, y_p = collect_val_predictions(model, val_loader, device)
    save_stage3_confusion_matrix_png(
        y_t,
        y_p,
        num_classes=cfg.num_classes,
        class_names=cfg.class_names,
        save_path=out_png,
    )
    print(f"[CM] 已写入: {out_png}")


if __name__ == "__main__":
    main()
