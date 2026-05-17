"""
Stage1 训练日志（TensorBoard）加载：兼容两种目录布局。

1) 扁平：所有 events 在 log 根目录。
2) 分指标子目录（train_pretrain2 + logger_stage1）：log_dir/<metric_en_name>/events.out.tfevents*
   此时需合并各子目录标量，才能得到与 visualize_stage1_metrics 一致的 tag。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

# 与 train_pretrain2 / 可视化脚本一致的 11 个指标目录名
STAGE1_METRIC_EN_NAMES: Tuple[str, ...] = (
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
)


def _load_tb_scalars_one_dir(log_dir: str) -> Optional[Dict[str, tuple]]:
    """
    仅读取单个目录下的 TB 标量。
    返回 None：路径不存在 / 未安装 tensorboard；
    返回 {}：目录存在但无任何 scalar（或无 events 文件）；
    返回 dict：tag -> (steps, values)
    """
    if not HAS_TENSORBOARD:
        return None
    if not os.path.isdir(log_dir):
        return None
    try:
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
    except Exception:
        return {}
    tags = event_acc.Tags().get("scalars", [])
    if not tags:
        return {}
    scalars: Dict[str, tuple] = {}
    for tag in tags:
        events = event_acc.Scalars(tag)
        steps = [e.step for e in events]
        values = [e.value for e in events]
        scalars[tag] = (steps, values)
    return scalars


def load_tb_scalars_stage1(
    base_log_dir: str,
    metric_en_names: Tuple[str, ...] = STAGE1_METRIC_EN_NAMES,
) -> Optional[Dict[str, tuple]]:
    """
    从 Stage1 的 log 根目录加载 TensorBoard 标量（自动合并各指标子目录）。
    """
    if not os.path.isdir(base_log_dir):
        return None

    merged: Dict[str, tuple] = {}

    root = _load_tb_scalars_one_dir(base_log_dir)
    if root is None:
        return None
    merged.update(root)

    for m in metric_en_names:
        sub = os.path.join(base_log_dir, m)
        part = _load_tb_scalars_one_dir(sub)
        if part:
            merged.update(part)

    return merged if merged else None


def resolve_metric_tb_dir(base_log_dir: str, metric_en_name: str) -> str:
    """单指标可视化：优先使用子目录 base/<metric>/，否则退回 base。"""
    sub = os.path.join(base_log_dir, metric_en_name)
    part = _load_tb_scalars_one_dir(sub)
    if part:
        return sub
    return base_log_dir


def load_tb_scalars_for_metric(
    base_log_dir: str, metric_en_name: str
) -> Optional[Dict[str, tuple]]:
    """在 base 下解析该指标对应的 TB 目录并加载标量（兼容根目录扁平布局）。"""
    path = resolve_metric_tb_dir(base_log_dir, metric_en_name)
    out = _load_tb_scalars_one_dir(path)
    return out if out else None


def inspect_stage1_log_dir(base_log_dir: str) -> str:
    """生成人类可读的 LOG 目录说明（用于 --inspect）。"""
    lines: List[str] = []
    lines.append(f"log 根目录: {os.path.abspath(base_log_dir)}")
    if not os.path.isdir(base_log_dir):
        lines.append("  （不存在或不是目录）")
        return "\n".join(lines)

    json_path = os.path.join(base_log_dir, "training_history.json")
    lines.append(f"  training_history.json: {'有' if os.path.isfile(json_path) else '无'}")

    root_tb = _load_tb_scalars_one_dir(base_log_dir)
    if root_tb is None:
        lines.append("  根目录 TensorBoard: （未安装 tensorboard，跳过检测）")
    elif not root_tb:
        lines.append("  根目录 TensorBoard 标量: 无")
    else:
        lines.append(f"  根目录 TensorBoard 标量: {len(root_tb)} 个 tag")

    lines.append("  指标子目录（与 train_pretrain2 一致）:")
    for m in STAGE1_METRIC_EN_NAMES:
        sub = os.path.join(base_log_dir, m)
        if not os.path.isdir(sub):
            lines.append(f"    [{m}] 无此文件夹")
            continue
        part = _load_tb_scalars_one_dir(sub)
        exp = os.path.join(sub, "experiment.txt")
        has_exp = "experiment.txt" if os.path.isfile(exp) else ""
        if part is None:
            lines.append(f"    [{m}] 存在, TB: 未检测 {has_exp}")
        elif not part:
            lines.append(f"    [{m}] 存在, TB: 无标量 {has_exp}")
        else:
            lines.append(f"    [{m}] 存在, TB: {len(part)} 个 tag {has_exp}")

    return "\n".join(lines)
