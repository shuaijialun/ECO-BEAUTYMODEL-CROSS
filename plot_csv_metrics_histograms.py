#!/usr/bin/env python3
"""
从指定总表 CSV 绘制各指标列的分布直方图（可合并为一张总图）。

默认绘制与 Stage1 一致的 11 个指标列（表中存在的子集）；也可用 --metrics 指定列名，
或 --all_numeric 绘制除路径列外的所有数值列。

用法:
  python plot_csv_metrics_histograms.py --input_csv path/to/all_metrics_utf8.csv
  python plot_csv_metrics_histograms.py --input_csv mtl_stage2_ready.csv --output out.png --bins 50
  python plot_csv_metrics_histograms.py --input_csv data.csv --metrics green_view_ratio brightness
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import warnings
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from data_distributions import _text_kw, setup_chinese_font  # noqa: E402
from stage1.stage1_config import COL2ZH, METRICS_11  # noqa: E402

_SKIP_COLS = {
    "file_path",
    "image_path",
    "image",
    "image_name",
    "path",
    "id",
    "index",
    "score",
    "final_score",
}


def read_csv_multi(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312"):
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[OK] 读取 {path} (编码 {enc}), 行数={len(df)}")
            return df
        except Exception:
            continue
    raise ValueError(f"无法读取 CSV（多种编码均失败）: {path}")


def pick_numeric_columns(
    df: pd.DataFrame,
    metrics_explicit: Optional[List[str]],
    all_numeric: bool,
) -> List[str]:
    if metrics_explicit:
        missing = [c for c in metrics_explicit if c not in df.columns]
        if missing:
            raise ValueError(f"CSV 中不存在列: {missing}")
        return list(metrics_explicit)

    if all_numeric:
        num = df.select_dtypes(include=[np.number]).columns.tolist()
        cols = [c for c in num if str(c).lower() not in _SKIP_COLS]
        if not cols:
            raise ValueError("未找到可用的数值列（已排除常见路径/id 列名）")
        return cols

    found = [c for c in METRICS_11 if c in df.columns]
    if found:
        return found

    warnings.warn(
        "表中未找到预置的 11 指标列，将回退为「除路径列外的所有数值列」。"
        "若需指定列请使用 --metrics 或 --all_numeric。"
    )
    return pick_numeric_columns(df, None, all_numeric=True)


def plot_histograms(
    df: pd.DataFrame,
    columns: list[str],
    out_path: str,
    bins: int,
    kde: bool,
) -> str:
    sns.set_theme(style="whitegrid", context="talk")
    cn_fp = setup_chinese_font()
    if cn_fp is not None:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [cn_fp.get_name(), "DejaVu Sans"]
    tk = _text_kw(cn_fp)

    n = len(columns)
    ncols = min(4, max(1, n))
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.4 * nrows))
    # subplots 在 n=1 或单行时返回标量或 1D，统一展平
    if n == 1:
        flat = [axes]
    else:
        flat = np.asarray(axes).ravel().tolist()

    for idx, col in enumerate(columns):
        ax = flat[idx]
        s = pd.to_numeric(df[col], errors="coerce").dropna()
        title_zh = COL2ZH.get(col, col)
        if len(s) == 0:
            ax.text(0.5, 0.5, "无有效数值", ha="center", va="center", transform=ax.transAxes, **tk)
            ax.set_title(f"{title_zh}\n({col})", fontsize=10, fontweight="bold", **tk)
            continue
        sns.histplot(
            s,
            bins=bins,
            kde=kde,
            stat="density",
            color="steelblue",
            edgecolor="white",
            ax=ax,
        )
        ax.set_title(
            f"{title_zh}\n{col}\nN={len(s)}  min={s.min():.4g}  max={s.max():.4g}",
            fontsize=9,
            fontweight="bold",
            **tk,
        )
        ax.set_xlabel("值", **tk)
        ax.set_ylabel("密度", **tk)

    for j in range(n, len(flat)):
        flat[j].set_visible(False)

    stem = os.path.basename(os.path.abspath(out_path))
    fig.suptitle(
        f"各指标分布直方图（{stem}）",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        **tk,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return os.path.abspath(out_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="总表 CSV 各指标分布直方图")
    p.add_argument("--input_csv", type=str, required=True, help="输入总表 CSV 路径")
    p.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出 PNG 路径；默认与输入同目录，文件名为 <basename>_metrics_hist.png",
    )
    p.add_argument("--bins", type=int, default=40, help="直方图分箱数")
    p.add_argument("--no-kde", action="store_true", help="不叠加 KDE 曲线")
    p.add_argument(
        "--metrics",
        type=str,
        nargs="*",
        default=None,
        help="要绘制的列名（英文）；默认自动选表中存在的 11 指标",
    )
    p.add_argument(
        "--all_numeric",
        action="store_true",
        help="绘制除路径类列外的所有数值列",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    path = os.path.abspath(args.input_csv)
    if not os.path.isfile(path):
        raise FileNotFoundError(path)

    df = read_csv_multi(path)
    columns = pick_numeric_columns(df, args.metrics, args.all_numeric)
    print(f"将绘制 {len(columns)} 列: {', '.join(columns)}")

    if args.output:
        out = args.output
    else:
        base, _ = os.path.splitext(path)
        out = base + "_metrics_hist.png"

    saved = plot_histograms(
        df,
        columns,
        out_path=out,
        bins=max(5, int(args.bins)),
        kde=not args.no_kde,
    )
    print(f"[OK] 已保存: {saved}")


if __name__ == "__main__":
    main()
