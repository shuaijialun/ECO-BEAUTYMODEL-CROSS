"""
阶段三（Concept Bottleneck 五分类）五折集成预测脚本。

输入：单张图片路径或文件夹路径
输出：五折 softmax 概率平均后的最终类别、score(1~5) 与各类别概率

默认约定（与 stage3/run_stage3.py 一致）：
- 配置：stage3/stage3_config.yaml
- 权重：checkpoints_transfer/stage3_cbm_fold{K}_best.pth  (K=1..5)
  或单次划分：checkpoints_transfer/stage3_cbm_best.pth

用法示例：
  python predict_stage3_ensemble.py --image path/to.jpg
  python predict_stage3_ensemble.py --image path/to.jpg --config stage3/stage3_config.yaml
  python predict_stage3_ensemble.py --image path/to.jpg --ckpt_dir ./checkpoints_transfer --folds 5
  python predict_stage3_ensemble.py --image path/to.jpg --single_best
  python predict_stage3_ensemble.py --image_dir path/to/folder --out_csv stage3_preds.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# 允许从 predict/ 子目录直接运行：把项目根目录加入 sys.path
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from stage3.config_stage3 import Stage3Cfg, load_stage3_cfg
from stage3.data_stage3 import build_transform
from stage3.model_stage3 import Stage3ConceptBottleneckModel


def _default_device(cfg_device: str) -> str:
    if torch.cuda.is_available():
        return str(cfg_device or "cuda")
    return "cpu"


def _load_model_from_ckpt(
    cfg: Stage3Cfg,
    ckpt_path: str,
    device: torch.device,
) -> Stage3ConceptBottleneckModel:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}")
    model = Stage3ConceptBottleneckModel(
        backbone_name=cfg.backbone,
        pretrained=False,
        num_metrics=int(cfg.num_metrics),
        num_beauty_classes=int(cfg.num_classes),
        beauty_hidden_dim=int(cfg.beauty_hidden_dim),
        beauty_dropout=float(cfg.beauty_dropout),
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _resolve_fold_ckpts(ckpt_dir: str, folds: int) -> List[str]:
    out: List[str] = []
    for k in range(1, int(folds) + 1):
        out.append(os.path.join(ckpt_dir, f"stage3_cbm_fold{k}_best.pth"))
    return out


@torch.no_grad()
def predict_ensemble(
    models: Sequence[Stage3ConceptBottleneckModel],
    x: torch.Tensor,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    返回 (avg_probs, per_model_probs)：
    - avg_probs: [C]
    - per_model_probs: [M, C]
    """
    probs_list: List[torch.Tensor] = []
    for m in models:
        logits = m(x)
        probs = F.softmax(logits, dim=1)  # [1,C]
        probs_list.append(probs)
    per = torch.cat(probs_list, dim=0)  # [M,C]
    avg = per.mean(dim=0)  # [C]
    return avg.detach().cpu().numpy(), per.detach().cpu().numpy()


def _format_class_names(cfg: Stage3Cfg) -> List[str]:
    if cfg.class_names is not None and len(cfg.class_names) == int(cfg.num_classes):
        return [str(x) for x in cfg.class_names]
    return [f"class_{i}" for i in range(int(cfg.num_classes))]

def _expected_score_from_probs(probs: np.ndarray, label_offset: int) -> float:
    """
    probs: [C] 概率
    返回期望分数（例如 1~5 的加权平均）。
    """
    c = int(probs.shape[0])
    scores = (np.arange(c, dtype=np.float32) + float(label_offset)).astype(np.float32)
    return float(np.sum(probs.astype(np.float32) * scores))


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


def _write_csv(rows: List[Dict[str, Any]], out_csv: str) -> None:
    import csv

    if not rows:
        raise ValueError("无可写入的预测结果行")
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    # 固定字段顺序，方便后处理
    fieldnames = [
        "image",
        "pred_idx",
        "pred_score",
        "pred_name",
        "pred_prob",
        "top1_prob",
        "top2_prob",
        "top3_prob",
        "top4_prob",
        "top5_prob",
    ]
    # 追加 probs 与 topk 字段（若存在）
    extra = sorted({k for r in rows for k in r.keys() if k not in fieldnames})
    fieldnames = fieldnames + [k for k in extra if k not in fieldnames]
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    p = argparse.ArgumentParser(description="阶段三五折集成预测（输入图片输出分类）")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str, default="", help="输入单张图片路径")
    g.add_argument("--image_dir", type=str, default="", help="输入图片文件夹（批量预测）")
    p.add_argument(
        "--config",
        type=str,
        default=os.path.join("stage3", "stage3_config.yaml"),
        help="阶段三配置 YAML（默认 stage3/stage3_config.yaml）",
    )
    p.add_argument(
        "--ckpt_dir",
        type=str,
        default="./checkpoints_transfer",
        help="权重目录（默认 ./checkpoints_transfer）",
    )
    p.add_argument("--folds", type=int, default=5, help="K 折数量（默认 5）")
    p.add_argument(
        "--device",
        type=str,
        default="",
        help="设备（cuda/cpu）。默认按配置优先 cuda；无 cuda 自动回退 cpu",
    )
    p.add_argument(
        "--single_best",
        action="store_true",
        help="不走 K 折：改用 ckpt_dir/stage3_cbm_best.pth 单模型预测",
    )
    p.add_argument(
        "--topk",
        type=int,
        default=5,
        help="打印 top-k 概率（默认 5）",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 形式输出（便于脚本调用）",
    )
    p.add_argument("--batch_size", type=int, default=32, help="批量预测 batch size（默认 32）")
    p.add_argument(
        "--recursive",
        action="store_true",
        help="批量预测时递归遍历子目录",
    )
    p.add_argument(
        "--out_csv",
        type=str,
        default="",
        help="批量预测输出 CSV 路径（仅 --image_dir 生效）",
    )
    args = p.parse_args()

    cfg = load_stage3_cfg(args.config)
    device_str = args.device.strip() or _default_device(cfg.device)
    device = torch.device(device_str)

    # 验证集 transform（不含 jitter/flip）
    tfm = build_transform(is_train=False, use_color_jitter=False)

    ckpt_dir = str(args.ckpt_dir)
    if args.single_best:
        ckpts = [os.path.join(ckpt_dir, "stage3_cbm_best.pth")]
    else:
        ckpts = _resolve_fold_ckpts(ckpt_dir, args.folds)

    missing = [p for p in ckpts if not os.path.isfile(p)]
    if missing:
        msg = {
            "error": "missing_checkpoints",
            "missing": missing,
            "hint": "请确认已训练并生成 stage3_cbm_foldK_best.pth 或使用 --single_best",
        }
        if args.json:
            print(json.dumps(msg, ensure_ascii=False, indent=2))
        else:
            print("[错误] 缺少权重文件：")
            for m in missing:
                print(f"  - {m}")
        raise SystemExit(2)

    models = [_load_model_from_ckpt(cfg, p, device) for p in ckpts]
    class_names = _format_class_names(cfg)

    topk = max(1, min(int(args.topk), int(cfg.num_classes)))

    def predict_one(image_path: str) -> Dict[str, Any]:
        img = Image.open(image_path).convert("RGB")
        x = tfm(img).unsqueeze(0).to(device)  # [1,3,224,224]
        avg_probs, per = predict_ensemble(models, x)
        pred_idx = int(np.argmax(avg_probs))
        pred_score = int(pred_idx + int(cfg.label_offset))
        pred_name = class_names[pred_idx] if 0 <= pred_idx < len(class_names) else str(pred_idx)
        per_pred_idx = np.argmax(per, axis=1).astype(int).tolist()  # [M]
        per_pred = [
            {
                "model_i": int(mi),
                "ckpt": os.path.abspath(ckpts[mi]),
                "idx": int(ii),
                "score": int(ii + int(cfg.label_offset)),
                "name": class_names[int(ii)] if int(ii) < len(class_names) else str(int(ii)),
                "prob": float(per[mi, int(ii)]),
                "expected_score": _expected_score_from_probs(per[mi], int(cfg.label_offset)),
            }
            for mi, ii in enumerate(per_pred_idx)
        ]
        top_idx = np.argsort(-avg_probs)[:topk].tolist()
        top_items = [
            {
                "idx": int(i),
                "score": int(i + int(cfg.label_offset)),
                "name": class_names[i] if i < len(class_names) else str(i),
                "prob": float(avg_probs[i]),
            }
            for i in top_idx
        ]
        return {
            "image": os.path.abspath(image_path),
            "device": device_str,
            "ensemble": "single_best" if args.single_best else f"{len(models)}-fold",
            "checkpoint_paths": [os.path.abspath(p) for p in ckpts],
            "pred": {
                "idx": pred_idx,
                "score": pred_score,
                "name": pred_name,
                "prob": float(avg_probs[pred_idx]),
                "expected_score": _expected_score_from_probs(avg_probs, int(cfg.label_offset)),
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
        avg_probs = np.asarray(out["avg_probs"], dtype=np.float32)
        print("=" * 60)
        print("[Stage3 Predict] 五折集成预测")
        print("=" * 60)
        print(f"image: {out['image']}")
        print(f"device: {device_str}")
        print(f"ensemble: {out['ensemble']}")
        print("checkpoints:")
        for pth in out["checkpoint_paths"]:
            print(f"  - {pth}")
        print("-" * 60)
        pred = out["pred"]
        print(
            f"预测类别 idx={pred['idx']} | score={pred['score']} | name={pred['name']} | prob={avg_probs[int(pred['idx'])]:.4f}"
        )
        print("-" * 60)
        print(f"Top-{topk}:")
        for it in out["topk"]:
            print(
                f"  idx={it['idx']} score={it['score']} name={it['name']:<4} prob={it['prob']:.4f}"
            )
        print("=" * 60)
        return

    # 批量预测：逐张读取、按 batch 组装 tensor，避免频繁加载权重
    image_paths = _collect_images(args.image_dir, recursive=bool(args.recursive))
    if not image_paths:
        raise SystemExit(f"[错误] 目录内未找到图片: {args.image_dir}")

    bs = max(1, int(args.batch_size))
    rows: List[Dict[str, Any]] = []
    label_offset = int(cfg.label_offset)

    print("=" * 60)
    print("[Stage3 Predict] 文件夹批量预测（五折集成）")
    print("=" * 60)
    print(f"dir: {os.path.abspath(args.image_dir)} | n={len(image_paths)} | batch_size={bs} | device={device_str}")
    print(f"out_csv: {args.out_csv or '(未指定；仅打印进度)'}")
    print("=" * 60)

    for start in range(0, len(image_paths), bs):
        batch_paths = image_paths[start : start + bs]
        imgs: List[torch.Tensor] = []
        ok_paths: List[str] = []
        for pth in batch_paths:
            try:
                img = Image.open(pth).convert("RGB")
                imgs.append(tfm(img))
                ok_paths.append(pth)
            except Exception:
                # 跳过损坏图片
                continue
        if not imgs:
            continue
        x = torch.stack(imgs, dim=0).to(device)  # [B,3,224,224]
        # per-model probs: [M,B,C] -> avg: [B,C]
        per_list: List[torch.Tensor] = []
        for m in models:
            logits = m(x)
            per_list.append(F.softmax(logits, dim=1).unsqueeze(0))
        per = torch.cat(per_list, dim=0)  # [M,B,C]
        avg = per.mean(dim=0)  # [B,C]
        avg_np = avg.detach().cpu().numpy()
        per_np = per.detach().cpu().numpy()  # [M,B,C]

        for pth, probs in zip(ok_paths, avg_np):
            pred_idx = int(np.argmax(probs))
            pred_score = int(pred_idx + label_offset)
            pred_name = class_names[pred_idx] if pred_idx < len(class_names) else str(pred_idx)
            top_idx = np.argsort(-probs)[:topk].tolist()
            row: Dict[str, Any] = {
                "image": os.path.abspath(pth),
                "pred_idx": pred_idx,
                "pred_score": pred_score,
                "pred_name": pred_name,
                "pred_prob": float(probs[pred_idx]),
                "pred_expected_score": _expected_score_from_probs(probs, label_offset),
            }

            # 每个模型（fold）的各自预测与期望分数
            b_i = ok_paths.index(pth)
            for mi in range(per_np.shape[0]):
                p_m = per_np[mi, b_i]  # [C]
                m_idx = int(np.argmax(p_m))
                row[f"model{mi+1}_pred_idx"] = m_idx
                row[f"model{mi+1}_pred_score"] = int(m_idx + label_offset)
                row[f"model{mi+1}_pred_name"] = class_names[m_idx] if m_idx < len(class_names) else str(m_idx)
                row[f"model{mi+1}_pred_prob"] = float(p_m[m_idx])
                row[f"model{mi+1}_expected_score"] = _expected_score_from_probs(p_m, label_offset)

            # 方便快速看：top1~top5 prob（不关心对应类别时也能用）
            for j in range(5):
                key = f"top{j+1}_prob"
                row[key] = float(probs[top_idx[j]]) if j < len(top_idx) else ""
            # 每类概率列
            for i, name in enumerate(class_names):
                row[f"prob_{i}_{name}"] = float(probs[i])
            rows.append(row)

        done = min(start + bs, len(image_paths))
        if done % max(bs * 5, 50) == 0 or done == len(image_paths):
            print(f"  progress: {done}/{len(image_paths)}")

    if args.out_csv:
        _write_csv(rows, args.out_csv)
        print(f"[完成] 已写入 CSV: {os.path.abspath(args.out_csv)} | rows={len(rows)}")
    else:
        print(f"[完成] 预测结束 | rows={len(rows)}（未写文件，因未指定 --out_csv）")


if __name__ == "__main__":
    main()

