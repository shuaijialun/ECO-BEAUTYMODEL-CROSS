"""
对比模型（Backbone + 分类头）五折集成混淆矩阵生成脚本。

复用：
- 数据读取与 transform：stage3/data_stage3.py（CSV 图片路径 + 标签）
- 混淆矩阵绘图与中文字体：stage3/trainer_stage3.py::save_stage3_confusion_matrix_png

默认约定：
- stage3 配置：stage3/stage3_config.yaml（提供 val_csv/train_csv、label_offset、class_names 等）
- 对比模型权重：checkpoints_contrast/contrast_fold{K}_best.pth (K=1..5)

用法：
  python models_contrast/generate_confusion_matrix_contrast.py --split val
  python models_contrast/generate_confusion_matrix_contrast.py --split train
  python models_contrast/generate_confusion_matrix_contrast.py --device cpu
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# 允许从 models_contrast/ 子目录直接运行
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models_contrast.model_stage3_contrast import Stage3BackboneContrastModel
from stage3.config_stage3 import load_stage3_cfg
from stage3.data_stage3 import build_stage3_image_loaders, prepare_stage3_train_val_paths
from stage3.trainer_stage3 import save_stage3_confusion_matrix_png


def _default_device(cfg_device: str) -> str:
    return cfg_device if torch.cuda.is_available() else "cpu"


def _resolve_fold_ckpts(ckpt_dir: str, folds: int) -> List[str]:
    return [os.path.join(ckpt_dir, f"contrast_fold{k}_best.pth") for k in range(1, int(folds) + 1)]


def _load_model_from_ckpt(cfg, ckpt_path: str, device: torch.device) -> Stage3BackboneContrastModel:
    m = Stage3BackboneContrastModel(
        backbone_name=cfg.backbone,
        pretrained=False,
        num_beauty_classes=int(cfg.num_classes),
        beauty_hidden_dim=256,
        beauty_dropout=0.1,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    m.load_state_dict(state, strict=True)
    m.eval()
    return m


@torch.inference_mode()
def collect_predictions_ensemble(
    *,
    cfg,
    dataloader,
    ckpts: Sequence[str],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    对 dataloader 的样本顺序做五折集成预测，返回 y_true/y_pred（均为 0..C-1）。
    实现策略：逐 fold 加载模型，按样本顺序累加全量概率矩阵，避免逐 batch 反复 load 权重。
    """
    n = len(dataloader.dataset)  # type: ignore[attr-defined]
    c = int(cfg.num_classes)
    sum_probs = np.zeros((n, c), dtype=np.float64)
    y_true = np.zeros((n,), dtype=np.int64)

    # 先取一遍 y_true（只依赖 dataloader 的顺序，不依赖模型）
    cursor = 0
    for images, labels in dataloader:
        b = int(labels.shape[0])
        y_true[cursor : cursor + b] = labels.detach().cpu().numpy().astype(np.int64, copy=False)
        cursor += b
    if cursor != n:
        raise RuntimeError(f"样本计数不一致：dataset={n} collected={cursor}")

    # 每折跑一遍 dataloader，累加 probs
    for fold_i, ckpt_path in enumerate(ckpts, start=1):
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"未找到权重: {ckpt_path}")
        print(f"[Contrast CM] 加载 Fold {fold_i}: {ckpt_path}")
        model = _load_model_from_ckpt(cfg, ckpt_path, device)
        cursor = 0
        for images, _labels in dataloader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1).detach().cpu().numpy().astype(np.float64, copy=False)  # [B,C]
            b = int(probs.shape[0])
            sum_probs[cursor : cursor + b] += probs
            cursor += b
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if cursor != n:
            raise RuntimeError(f"Fold {fold_i} 样本计数不一致：dataset={n} collected={cursor}")

    avg_probs = sum_probs / float(len(ckpts))
    y_pred = np.argmax(avg_probs, axis=1).astype(np.int64)
    return y_true, y_pred


def main() -> None:
    ap = argparse.ArgumentParser(description="对比模型五折集成混淆矩阵生成")
    ap.add_argument(
        "--stage3_config",
        type=str,
        default=os.path.join("stage3", "stage3_config.yaml"),
        help="复用 stage3 配置（数据路径/label_offset/class_names/transform）",
    )
    ap.add_argument("--ckpt_dir", type=str, default="./checkpoints_contrast", help="对比模型权重目录")
    ap.add_argument("--folds", type=int, default=5, help="折数（默认 5）")
    ap.add_argument(
        "--fold",
        type=int,
        default=None,
        help="仅使用指定 fold（1..K）。不指定则使用 --folds 的全集成",
    )
    ap.add_argument("--device", type=str, default="", help="cuda/cpu（默认自动）")
    ap.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "train"],
        help="在哪个集合上画混淆矩阵（val/train）",
    )
    ap.add_argument("--batch_size", type=int, default=64, help="推理 batch size（默认 64）")
    ap.add_argument("--num_workers", type=int, default=-1, help="覆盖 stage3_config 的 num_workers（-1 表示不覆盖）")
    ap.add_argument(
        "--log_dir",
        type=str,
        default="./logs_contrast",
        help="用于自动划分时写入 train/val CSV 的目录（默认 ./logs_contrast）",
    )
    ap.add_argument(
        "--out_png",
        type=str,
        default="contrast_confusion_matrix.png",
        help="输出 PNG 路径",
    )
    args = ap.parse_args()

    cfg = load_stage3_cfg(args.stage3_config)
    device_str = args.device.strip() or _default_device(cfg.device)
    device = torch.device(device_str)

    ckpts_all = _resolve_fold_ckpts(args.ckpt_dir, int(args.folds))
    if args.fold is not None:
        k = int(args.fold)
        if not (1 <= k <= int(args.folds)):
            raise SystemExit(f"[错误] --fold 需在 1..{int(args.folds)}，当前: {k}")
        ckpts = [ckpts_all[k - 1]]
    else:
        ckpts = ckpts_all
    missing = [p for p in ckpts if not os.path.isfile(p)]
    if missing:
        print("[错误] 缺少权重文件：")
        for p in missing:
            print(f"  - {p}")
        raise SystemExit(2)

    bs = max(1, int(args.batch_size))
    nw = int(cfg.num_workers) if int(args.num_workers) < 0 else int(args.num_workers)

    # 与 run_stage3 对齐：若 train_csv/val_csv 不存在，自动从 csv_path 划分生成
    train_csv, val_csv = prepare_stage3_train_val_paths(
        csv_path=cfg.csv_path,
        train_csv=cfg.train_csv,
        val_csv=cfg.val_csv,
        auto_split_from_csv=cfg.auto_split_from_csv,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
        split_dropna_label=cfg.split_dropna_label,
        label_col=cfg.label_col,
        images_dir=cfg.images_dir,
        image_path_col=cfg.image_path_col,
        log_dir=args.log_dir,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        stratified_holdout=cfg.stratified_holdout,
        drop_missing_images=cfg.drop_missing_images,
    )

    # 复用 stage3 的 loader 构建（val 端无 jitter/flip）
    train_loader, val_loader = build_stage3_image_loaders(
        train_csv=train_csv,
        val_csv=val_csv,
        images_dir=cfg.images_dir,
        image_path_col=cfg.image_path_col,
        label_col=cfg.label_col,
        num_classes=cfg.num_classes,
        label_offset=cfg.label_offset,
        batch_size=bs,
        num_workers=nw,
        use_color_jitter=cfg.use_color_jitter,
        drop_missing_images=cfg.drop_missing_images,
        persistent_workers=cfg.persistent_workers,
    )
    loader = val_loader if args.split == "val" else train_loader

    print(
        f"[Contrast CM] split={args.split} | n={len(loader.dataset)} | batch_size={bs} | device={device_str} | folds={len(ckpts)}"
    )
    y_true, y_pred = collect_predictions_ensemble(cfg=cfg, dataloader=loader, ckpts=ckpts, device=device)

    fold_part = (
        f"fold{int(args.fold)}" if args.fold is not None else f"ensemble_{len(ckpts)}fold"
    )
    title = f"对比模型 混淆矩阵（{args.split}，{fold_part}）"

    save_stage3_confusion_matrix_png(
        y_true,
        y_pred,
        num_classes=int(cfg.num_classes),
        class_names=cfg.class_names,
        save_path=args.out_png,
        title=title,
    )
    print(f"[完成] 混淆矩阵已保存: {os.path.abspath(args.out_png)}")


if __name__ == "__main__":
    main()

