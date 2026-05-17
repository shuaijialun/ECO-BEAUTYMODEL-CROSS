"""
对比模型（Backbone + 分类头）五折集成预测脚本。

输入：
- 单张图片：--image path/to.jpg
- 文件夹：  --image_dir path/to/folder [--recursive]

输出：
- 控制台打印预测结果
- 批量预测可写 CSV：--out_csv preds.csv

默认约定：
- 配置（用于 label_offset/class_names/transform）：stage3/stage3_config.yaml
- 权重目录：./checkpoints_contrast
  - 五折：contrast_fold{K}_best.pth  (K=1..5)

用法示例：
  python models_contrast/predict_contrast_ensemble.py --image path/to.jpg
  python models_contrast/predict_contrast_ensemble.py --image_dir path/to/folder --out_csv contrast_preds.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# 允许从 models_contrast/ 子目录直接运行
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from models_contrast.model_stage3_contrast import Stage3BackboneContrastModel
from stage3.config_stage3 import Stage3Cfg, load_stage3_cfg
from stage3.data_stage3 import build_transform


def _default_device(cfg_device: str) -> str:
    return cfg_device if torch.cuda.is_available() else "cpu"


def _is_image_file(path: str) -> bool:
    ext = os.path.splitext(path)[1].lower()
    return ext in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _collect_images(image_dir: str, recursive: bool) -> List[str]:
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"未找到图片目录: {image_dir}")
    out: List[str] = []
    if recursive:
        for root, _, files in os.walk(image_dir):
            for fn in files:
                p = os.path.join(root, fn)
                if _is_image_file(p):
                    out.append(p)
    else:
        for fn in os.listdir(image_dir):
            p = os.path.join(image_dir, fn)
            if os.path.isfile(p) and _is_image_file(p):
                out.append(p)
    out.sort()
    return out


def _format_class_names(cfg: Stage3Cfg) -> List[str]:
    if cfg.class_names is not None and len(cfg.class_names) == int(cfg.num_classes):
        return [str(x) for x in cfg.class_names]
    return [f"class_{i}" for i in range(int(cfg.num_classes))]


def _resolve_fold_ckpts(ckpt_dir: str, folds: int) -> List[str]:
    return [os.path.join(ckpt_dir, f"contrast_fold{k}_best.pth") for k in range(1, int(folds) + 1)]


def _expected_score_from_probs(probs: np.ndarray, label_offset: int) -> float:
    c = int(probs.shape[0])
    scores = (np.arange(c, dtype=np.float32) + float(label_offset)).astype(np.float32)
    return float(np.sum(probs.astype(np.float32) * scores))


def _load_model_from_ckpt(cfg: Stage3Cfg, ckpt_path: str, device: torch.device) -> Stage3BackboneContrastModel:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}")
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
def predict_ensemble_probs_sequential(
    *,
    cfg: Stage3Cfg,
    ckpts: Sequence[str],
    device: torch.device,
    x: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    逐个加载模型进行推理，显存占用最低。
    返回 (avg_probs, per_model_probs)
    - avg_probs: [C]
    - per_model_probs: [M, C]
    """
    per_probs: List[np.ndarray] = []
    sum_probs: Optional[np.ndarray] = None
    for ckpt_path in ckpts:
        m = _load_model_from_ckpt(cfg, ckpt_path, device)
        logits = m(x)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]  # [C]
        per_probs.append(probs)
        if sum_probs is None:
            sum_probs = probs.astype(np.float64, copy=True)
        else:
            sum_probs += probs.astype(np.float64, copy=False)
        # 释放显存
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if sum_probs is None:
        raise RuntimeError("未产生任何预测概率（ckpts 为空或加载失败）")
    avg_probs = (sum_probs / float(len(per_probs))).astype(np.float32)
    per_arr = np.stack(per_probs, axis=0).astype(np.float32)  # [M,C]
    return avg_probs, per_arr


def _write_csv(rows: List[Dict[str, Any]], out_csv: str) -> None:
    if not rows:
        raise ValueError("无可写入的预测结果行")
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    # 固定字段顺序
    base = [
        "image",
        "pred_idx",
        "pred_score",
        "pred_name",
        "pred_prob",
        "pred_expected_score",
    ]
    extra = sorted({k for r in rows for k in r.keys() if k not in base})
    fields = base + [k for k in extra if k not in base]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser(description="对比模型五折集成预测（生态美五分类）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str, default="", help="输入单张图片路径")
    g.add_argument("--image_dir", type=str, default="", help="输入图片文件夹（批量预测）")
    ap.add_argument(
        "--stage3_config",
        type=str,
        default=os.path.join("stage3", "stage3_config.yaml"),
        help="复用 stage3 配置（用于 label_offset/class_names/transform）",
    )
    ap.add_argument("--ckpt_dir", type=str, default="./checkpoints_contrast", help="权重目录")
    ap.add_argument("--folds", type=int, default=5, help="折数（默认 5）")
    ap.add_argument(
        "--fold",
        type=int,
        default=None,
        help="仅使用指定 fold（1..K）。不指定则使用 --folds 的全集成",
    )
    ap.add_argument("--device", type=str, default="", help="cuda/cpu（默认自动）")
    ap.add_argument("--batch_size", type=int, default=32, help="批量预测 batch size（默认 32）")
    ap.add_argument("--recursive", action="store_true", help="批量预测时递归遍历子目录")
    ap.add_argument("--out_csv", type=str, default="", help="批量预测输出 CSV（仅 image_dir 生效）")
    ap.add_argument("--topk", type=int, default=5, help="打印 top-k（默认 5）")
    ap.add_argument("--json", action="store_true", help="单图输出 JSON")
    args = ap.parse_args()

    cfg = load_stage3_cfg(args.stage3_config)
    device_str = args.device.strip() or _default_device(cfg.device)
    device = torch.device(device_str)
    tfm = build_transform(is_train=False, use_color_jitter=False)
    class_names = _format_class_names(cfg)

    ckpts_all = _resolve_fold_ckpts(str(args.ckpt_dir), int(args.folds))
    if args.fold is not None:
        k = int(args.fold)
        if not (1 <= k <= int(args.folds)):
            raise SystemExit(f"[错误] --fold 需在 1..{int(args.folds)}，当前: {k}")
        ckpts = [ckpts_all[k - 1]]
    else:
        ckpts = ckpts_all
    missing = [p for p in ckpts if not os.path.isfile(p)]
    if missing:
        msg = {
            "error": "missing_checkpoints",
            "missing": missing,
            "hint": "请确认已训练并生成 checkpoints_contrast/contrast_foldK_best.pth",
        }
        if args.json:
            print(json.dumps(msg, ensure_ascii=False, indent=2))
        else:
            print("[错误] 缺少权重文件：")
            for p in missing:
                print(f"  - {p}")
        raise SystemExit(2)

    topk = max(1, min(int(args.topk), int(cfg.num_classes)))
    label_offset = int(cfg.label_offset)

    def predict_one(image_path: str) -> Dict[str, Any]:
        img = Image.open(image_path).convert("RGB")
        x = tfm(img).unsqueeze(0).to(device)
        avg_probs, per = predict_ensemble_probs_sequential(cfg=cfg, ckpts=ckpts, device=device, x=x)
        pred_idx = int(np.argmax(avg_probs))
        pred_score = int(pred_idx + label_offset)
        pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
        per_pred_idx = np.argmax(per, axis=1).astype(int).tolist()
        per_pred = [
            {
                "model_i": int(mi),
                "ckpt": os.path.abspath(ckpts[mi]),
                "idx": int(ii),
                "score": int(ii + label_offset),
                "name": class_names[int(ii)] if int(ii) < len(class_names) else str(int(ii)),
                "prob": float(per[mi, int(ii)]),
                "expected_score": _expected_score_from_probs(per[mi], label_offset),
            }
            for mi, ii in enumerate(per_pred_idx)
        ]
        top_idx = np.argsort(-avg_probs)[:topk].tolist()
        top_items = [
            {
                "idx": int(i),
                "score": int(i + label_offset),
                "name": class_names[i] if i < len(class_names) else str(i),
                "prob": float(avg_probs[i]),
            }
            for i in top_idx
        ]
        return {
            "image": os.path.abspath(image_path),
            "device": device_str,
            "ensemble": f"{len(ckpts)}-fold",
            "checkpoint_paths": [os.path.abspath(p) for p in ckpts],
            "pred": {
                "idx": pred_idx,
                "score": pred_score,
                "name": pred_name,
                "prob": float(avg_probs[pred_idx]),
                "expected_score": _expected_score_from_probs(avg_probs, label_offset),
            },
            "per_model_pred": per_pred,
            "topk": top_items,
            "avg_probs": [float(x) for x in avg_probs.tolist()],
            "class_names": class_names,
        }

    if args.image:
        out = predict_one(args.image)
        if args.json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return
        pred = out["pred"]
        print("=" * 60)
        print("[Contrast Predict] 五折集成预测")
        print("=" * 60)
        print(f"image: {out['image']}")
        print(f"device: {device_str}")
        print("checkpoints:")
        for pth in out["checkpoint_paths"]:
            print(f"  - {pth}")
        print("-" * 60)
        print(
            f"预测 idx={pred['idx']} | score={pred['score']} | name={pred['name']} | "
            f"prob={pred['prob']:.4f} | expected_score={pred['expected_score']:.3f}"
        )
        print("-" * 60)
        print(f"Top-{topk}:")
        for it in out["topk"]:
            print(f"  idx={it['idx']} score={it['score']} name={it['name']:<4} prob={it['prob']:.4f}")
        print("-" * 60)
        print("每折：")
        for it in out["per_model_pred"]:
            print(
                f"  fold{it['model_i']+1}: score={it['score']} name={it['name']:<4} "
                f"prob={it['prob']:.4f} expected_score={it['expected_score']:.3f}"
            )
        print("=" * 60)
        return

    # 批量预测（逐个 fold 推理，避免同时常驻 5 个模型）
    paths = _collect_images(args.image_dir, recursive=bool(args.recursive))
    if not paths:
        raise SystemExit(f"[错误] 目录内未找到图片: {args.image_dir}")

    bs = max(1, int(args.batch_size))
    rows: List[Dict[str, Any]] = []
    print("=" * 60)
    print("[Contrast Predict] 文件夹批量预测（五折集成）")
    print("=" * 60)
    print(f"dir: {os.path.abspath(args.image_dir)} | n={len(paths)} | batch_size={bs} | device={device_str}")
    print(f"out_csv: {args.out_csv or '(未指定)'}")
    print("=" * 60)

    for start in range(0, len(paths), bs):
        chunk = paths[start : start + bs]
        imgs: List[torch.Tensor] = []
        ok_paths: List[str] = []
        for p in chunk:
            try:
                img = Image.open(p).convert("RGB")
                imgs.append(tfm(img))
                ok_paths.append(p)
            except Exception:
                continue
        if not imgs:
            continue
        x = torch.stack(imgs, dim=0).to(device)  # [B,3,224,224]

        # per-model probs: [M,B,C]（逐 fold 累加到 CPU）
        m_cnt = len(ckpts)
        c = int(cfg.num_classes)
        per_np = np.zeros((m_cnt, x.shape[0], c), dtype=np.float32)
        sum_np = np.zeros((x.shape[0], c), dtype=np.float64)
        for mi, ckpt_path in enumerate(ckpts):
            m = _load_model_from_ckpt(cfg, ckpt_path, device)
            logits = m(x)
            probs = F.softmax(logits, dim=1).detach().cpu().numpy()  # [B,C]
            per_np[mi] = probs
            sum_np += probs.astype(np.float64, copy=False)
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()
        avg_np = (sum_np / float(m_cnt)).astype(np.float32)  # [B,C]

        for bi, (p, probs) in enumerate(zip(ok_paths, avg_np)):
            pred_idx = int(np.argmax(probs))
            pred_score = int(pred_idx + label_offset)
            pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
            row: Dict[str, Any] = {
                "image": os.path.abspath(p),
                "pred_idx": pred_idx,
                "pred_score": pred_score,
                "pred_name": pred_name,
                "pred_prob": float(probs[pred_idx]),
                "pred_expected_score": _expected_score_from_probs(probs, label_offset),
            }
            # 每折结果
            for mi in range(per_np.shape[0]):
                p_m = per_np[mi, bi]
                m_idx = int(np.argmax(p_m))
                row[f"model{mi+1}_pred_score"] = int(m_idx + label_offset)
                row[f"model{mi+1}_pred_name"] = class_names[m_idx] if m_idx < len(class_names) else str(m_idx)
                row[f"model{mi+1}_pred_prob"] = float(p_m[m_idx])
                row[f"model{mi+1}_expected_score"] = _expected_score_from_probs(p_m, label_offset)
            rows.append(row)

        done = min(start + bs, len(paths))
        if done % max(bs * 5, 50) == 0 or done == len(paths):
            print(f"  progress: {done}/{len(paths)}")

    if args.out_csv:
        _write_csv(rows, args.out_csv)
        print(f"[完成] 已写入 CSV: {os.path.abspath(args.out_csv)} | rows={len(rows)}")
    else:
        print(f"[完成] 预测结束 | rows={len(rows)}（未写文件，因未指定 --out_csv）")


if __name__ == "__main__":
    main()

