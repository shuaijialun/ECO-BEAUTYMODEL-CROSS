#!/usr/bin/env python3
"""
离线「特征头缝合」：以全新 LandscapeModel 为骨架，从首指标 best 提取共享 Backbone（及 score_head），
再逐个指标从 pretrain_<metric>_best.pth 抠出 metric_heads.{i} 装入。

与独立训练假设一致：各指标阶段若冻结 backbone，则各 ckpt 中 backbone 应一致（如 ImageNet 初始化再冻结），
故用指标列表中第 1 个（索引 0）的 best 文件作为共用躯干来源。

用法:
  python stage1/merge_stage1_checkpoints.py --config stage1/stage1_config.yaml
  python stage1/merge_stage1_checkpoints.py --save_dir ./checkpoints --output ./checkpoints/out.pth

兼容模式 full_base（旧逻辑）:
  --merge_style full_base --backbone_from last|first|<metric>
  先整份拷贝某一 best 再按指标覆盖 head。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.model import LandscapeModel  # noqa: E402
from stage1.utils import load_config  # noqa: E402
from stage1.stage1_config import METRICS_11  # noqa: E402


def _per_metric_best_path(save_dir: str, metric_en_name: str) -> str:
    return os.path.join(save_dir, f"pretrain_{metric_en_name}_best.pth")


def _load_model_state_dict(path: str) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and any(k.startswith("backbone.") for k in ckpt):
        return ckpt  # type: ignore[return-value]
    raise KeyError(f"{path} 中未找到 model_state_dict")


def _pick_backbone_base_index(
    save_dir: str,
    metric_en_names: List[str],
    backbone_from: str,
) -> int:
    existing: List[int] = []
    for i, name in enumerate(metric_en_names):
        if os.path.isfile(_per_metric_best_path(save_dir, name)):
            existing.append(i)
    if not existing:
        raise FileNotFoundError(
            f"在 {save_dir} 下未找到任何 pretrain_<metric>_best.pth，无法合并。"
        )

    bf = backbone_from.strip().lower()
    if bf == "last":
        return existing[-1]
    if bf == "first":
        return existing[0]
    if backbone_from in metric_en_names:
        idx = metric_en_names.index(backbone_from)
        if idx not in existing:
            raise FileNotFoundError(
                f"指定 backbone 来源指标 {backbone_from} 的 best 文件不存在: "
                f"{_per_metric_best_path(save_dir, backbone_from)}"
            )
        return idx
    raise ValueError(
        f"--backbone_from 应为 last、first 或指标英文名之一，当前: {backbone_from!r}"
    )


def merge_template_heads(
    save_dir: str,
    metric_en_names: List[str],
    backbone_name: str = "vit_base_patch16_224",
    backbone_metric_index: int = 0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """
    骨架 = 随机初始化 LandscapeModel；backbone（及 score_head）来自 metric_en_names[backbone_metric_index] 的 best；
    各 metric_heads.{i} 来自对应指标的 best；缺失则保留骨架中的随机 head 并记录。
    """
    save_dir = os.path.abspath(save_dir)
    num_metrics = len(metric_en_names)
    if not (0 <= backbone_metric_index < num_metrics):
        raise ValueError(f"backbone_metric_index 需在 [0, {num_metrics - 1}] 内")

    base_name = metric_en_names[backbone_metric_index]
    base_ckpt_path = _per_metric_best_path(save_dir, base_name)
    if not os.path.isfile(base_ckpt_path):
        raise FileNotFoundError(
            f"找不到用于共享 Backbone 的基础模型: {base_ckpt_path}\n"
            f"请确认指标 [{base_name}]（索引 {backbone_metric_index}）已训练并保存 best。"
        )

    print(f"[backbone] 从指标 [{base_name}] 提取共享 backbone / score_head: {base_ckpt_path}")
    model = LandscapeModel(
        backbone_name=backbone_name, pretrained=False, num_metrics=num_metrics
    )
    merged: Dict[str, torch.Tensor] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }

    base_state = _load_model_state_dict(base_ckpt_path)
    backbone_keys = 0
    score_keys = 0
    for key, value in base_state.items():
        if key.startswith("backbone."):
            merged[key] = value.detach().cpu().clone()
            backbone_keys += 1
        elif key.startswith("score_head."):
            merged[key] = value.detach().cpu().clone()
            score_keys += 1
    print(f"[backbone] 已注入 backbone 张量数: {backbone_keys}, score_head 张量数: {score_keys}")

    heads_sources: Dict[str, str] = {}
    missing_metrics: List[str] = []

    for idx, metric_name in enumerate(metric_en_names):
        ckpt_path = _per_metric_best_path(save_dir, metric_name)
        head_prefix = f"metric_heads.{idx}."
        if not os.path.isfile(ckpt_path):
            print(
                f"[WARN] 找不到指标 [{metric_name}] 的 best，"
                f"metric_heads.{idx} 保留骨架随机初始化"
            )
            heads_sources[metric_name] = "(missing, random init head)"
            missing_metrics.append(metric_name)
            continue

        metric_state = _load_model_state_dict(ckpt_path)
        n = 0
        for key, value in metric_state.items():
            if key.startswith(head_prefix):
                merged[key] = value.detach().cpu().clone()
                n += 1
        heads_sources[metric_name] = ckpt_path if n else f"{ckpt_path} (no {head_prefix})"
        print(f"[head {idx + 1}/{num_metrics}] {metric_name}: 拼装 {n} 个张量")
        if n == 0:
            print(f"[WARN] {ckpt_path} 中无 {head_prefix} 前缀，该 head 仍为随机初始化")

    meta: Dict[str, object] = {
        "merge_style": "template_heads",
        "backbone_source_metric": base_name,
        "backbone_source_index": backbone_metric_index,
        "backbone_source_path": base_ckpt_path,
        "heads_sources": heads_sources,
        "missing_head_metrics": missing_metrics,
    }
    return merged, meta


def merge_full_base_then_heads(
    save_dir: str,
    metric_en_names: List[str],
    backbone_from: str = "last",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """旧逻辑：整份拷贝 backbone_from 对应 best，再按指标覆盖各 head。"""
    save_dir = os.path.abspath(save_dir)
    base_idx = _pick_backbone_base_index(save_dir, metric_en_names, backbone_from)
    base_name = metric_en_names[base_idx]
    base_path = _per_metric_best_path(save_dir, base_name)
    merged = {k: v.detach().cpu().clone() for k, v in _load_model_state_dict(base_path).items()}

    meta: Dict[str, object] = {
        "merge_style": "full_base",
        "backbone_base_metric": base_name,
        "backbone_base_index": base_idx,
        "backbone_base_path": base_path,
        "heads_sources": {},
    }
    heads_sources: Dict[str, str] = {}

    for i, name in enumerate(metric_en_names):
        path = _per_metric_best_path(save_dir, name)
        prefix = f"metric_heads.{i}."
        if not os.path.isfile(path):
            heads_sources[name] = "(missing, keep from base)"
            continue
        sd = _load_model_state_dict(path)
        n = 0
        for k, v in sd.items():
            if k.startswith(prefix):
                merged[k] = v.detach().cpu().clone()
                n += 1
        heads_sources[name] = path if n else f"{path} (no keys {prefix!r})"
        if n == 0:
            print(f"[WARN] {path} 中未找到 {prefix} 参数，跳过该指标 head 覆盖。")

    meta["heads_sources"] = heads_sources
    return merged, meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="离线合并阶段一各指标 pretrain_*_best.pth")
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML（log.save_dir、metrics_11、可选 model.backbone）",
    )
    p.add_argument("--save_dir", type=str, default=None, help="checkpoints 目录")
    p.add_argument(
        "--metrics",
        type=str,
        nargs="*",
        default=None,
        help="指标英文名顺序；默认 config 或 METRICS_11",
    )
    p.add_argument(
        "--merge_style",
        type=str,
        choices=("template_heads", "full_base"),
        default="template_heads",
        help="template_heads: 随机骨架+首指标 backbone+逐指标 head（默认）；"
        "full_base: 整份基底再覆盖 head",
    )
    p.add_argument(
        "--backbone_metric_index",
        type=int,
        default=0,
        help="merge_style=template_heads 时，用第几个指标的 best 提供 backbone/score_head（默认 0）",
    )
    p.add_argument(
        "--backbone_from",
        type=str,
        default="last",
        help="merge_style=full_base 时基底整网: last|first|<metric_en_name>",
    )
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="默认 save_dir/pretrain_all_metrics_merged.pth（template）或 pretrain_all_metrics_best.pth（full_base）",
    )
    p.add_argument("--dry_run", action="store_true", help="只列文件，不写盘")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    save_dir = args.save_dir
    metric_en_names: Optional[List[str]] = list(args.metrics) if args.metrics else None
    backbone_name = "vit_base_patch16_224"

    if args.config:
        cfg = load_config(args.config)
        log_cfg = cfg.get("log", {})
        model_cfg = cfg.get("model", {})
        if save_dir is None:
            save_dir = log_cfg.get("save_dir", "./checkpoints")
        if metric_en_names is None:
            m = cfg.get("metrics_11")
            if m:
                metric_en_names = list(m)
        backbone_name = str(model_cfg.get("backbone", backbone_name))

    if save_dir is None:
        save_dir = "./checkpoints"
    if metric_en_names is None:
        metric_en_names = list(METRICS_11)

    save_dir = os.path.abspath(save_dir)
    if args.output:
        out_path = args.output
    else:
        if args.merge_style == "template_heads":
            out_path = os.path.join(save_dir, "pretrain_all_metrics_merged.pth")
        else:
            out_path = os.path.join(save_dir, "pretrain_all_metrics_best.pth")

    print("=" * 60)
    print("离线合并 Stage1 各指标 best -> 单 checkpoint")
    print("=" * 60)
    print(f"save_dir: {save_dir}")
    print(f"merge_style: {args.merge_style}")
    print(f"指标顺序 ({len(metric_en_names)}): {', '.join(metric_en_names)}")
    print(f"output: {out_path}")

    if args.dry_run:
        print("[dry_run] per-metric 文件:")
        for name in metric_en_names:
            p = _per_metric_best_path(save_dir, name)
            ex = "ok" if os.path.isfile(p) else "missing"
            print(f"  [{ex}] {p}")
        if args.merge_style == "template_heads":
            bi = args.backbone_metric_index
            if 0 <= bi < len(metric_en_names):
                bp = _per_metric_best_path(save_dir, metric_en_names[bi])
                print(f"[dry_run] backbone 将来自索引 {bi}: {metric_en_names[bi]} -> {bp}")
        else:
            try:
                bi = _pick_backbone_base_index(
                    save_dir, metric_en_names, args.backbone_from
                )
                print(
                    f"[dry_run] full_base 基底: 索引 {bi} {metric_en_names[bi]}"
                )
            except Exception as e:
                print(f"[dry_run] 无法选定基底: {e}")
        print("[dry_run] 未写入文件。")
        return

    if args.merge_style == "template_heads":
        merged, meta = merge_template_heads(
            save_dir=save_dir,
            metric_en_names=metric_en_names,
            backbone_name=backbone_name,
            backbone_metric_index=args.backbone_metric_index,
        )
        description = "Offline merged 11-head MTL baseline (template + backbone from base metric)"
    else:
        merged, meta = merge_full_base_then_heads(
            save_dir=save_dir,
            metric_en_names=metric_en_names,
            backbone_from=args.backbone_from,
        )
        description = "Offline merged via full_base checkpoint + per-metric heads"

    print("各 head 来源摘要:")
    heads_src = meta.get("heads_sources")
    if isinstance(heads_src, dict):
        for name, src in heads_src.items():
            print(f"  {name}: {src}")

    checkpoint = {
        "epoch": 0,
        "model_state_dict": merged,
        "metric_columns": metric_en_names,
        "description": description,
        "merged_offline": True,
        "merge_meta": meta,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    torch.save(checkpoint, out_path)
    print("=" * 60)
    print(f"[OK] 已保存: {out_path}")
    miss = meta.get("missing_head_metrics", [])
    if miss:
        print(f"[WARN] 以下指标缺失 ckpt，对应 head 仍为随机初始化: {miss}")
    print("=" * 60)


if __name__ == "__main__":
    main()
