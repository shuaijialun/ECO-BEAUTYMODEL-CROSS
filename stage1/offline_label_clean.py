"""
离线标签清洗与导出（Stage1 终极版）
包含完美的物理极值截断、Yeo-Johnson 平滑与 MinMax 封印机制。
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler, PowerTransformer

# 11 个核心景观与视觉指标
METRICS_11 = [
    "green_view_ratio", "sky_openness", "water_openness",
    "artificial_element_ratio", "plant_layering",
    "visual_entropy_norm", "colour_entropy_norm",
    "rms_contrast", "brightness", "saturation", "color_density",
]

# 【核心配置 1】物理极值边界（绝对标尺，不可撼动）
TARGET_RANGES: Dict[str, Tuple[float, float]] = {
    "green_view_ratio": (0.0, 1.0),
    "sky_openness": (0.0, 1.0),
    "water_openness": (0.0, 1.0),
    "artificial_element_ratio": (0.0, 1.0),
    "plant_layering": (0.0, 4.0),
    "visual_entropy_norm": (0.0, 1.0),
    "colour_entropy_norm": (0.0, 1.0),
    "rms_contrast": (0.0, 120.0),    # 涵盖原表 3.8~114.8 的波动
    "brightness": (0.0, 255.0),
    "saturation": (0.0, 255.0),
    "color_density": (0.0, 1.0),
}

# 【核心配置 2】需要进行 Yeo-Johnson 偏态拉伸的指标
YJ_METRICS = {
    "green_view_ratio", "sky_openness", "artificial_element_ratio",
    "color_density", "visual_entropy_norm", "colour_entropy_norm",
}

def read_csv_multi_encoding(path: str) -> pd.DataFrame:
    for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312"]:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"✅ 成功读取 {path} (编码: {enc})")
            return df
        except Exception:
            pass
    raise ValueError(f"无法读取CSV，请检查文件编码: {path}")

def _find_path_col(df: pd.DataFrame) -> str:
    for c in ["file_path", "image_path", "path", "image"]:
        if c in df.columns: return c
    raise ValueError("未找到图片路径列")

def _safe_group_sample(df: pd.DataFrame, group_col: str, max_cap: int, seed: int) -> pd.DataFrame:
    parts = []
    for _, g in df.groupby(group_col):
        parts.append(g.sample(n=max_cap, random_state=seed) if len(g) > max_cap else g)
    return pd.concat(parts, axis=0).reset_index(drop=True)

def preprocess_metric_df(
    df_all: pd.DataFrame, metric: str, use_yj: bool, do_resample: bool, max_cap: int, seed: int
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    
    df = df_all.copy().dropna(subset=[metric]).reset_index(drop=True)
    min_val, max_val = TARGET_RANGES[metric]
    
    # 提取数值，并强制 Clip，防止类似 1.0001 的微小噪声破坏数学边界
    y_raw = np.clip(df[[metric]].values.astype(np.float32), min_val, max_val)

    scaler = MinMaxScaler(feature_range=(0, 1))
    pt = None

    if use_yj:
        # 1. 拟合 Yeo-Johnson (改变数据分布的形状)
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        y_yj = pt.fit_transform(y_raw).astype(np.float32)

        # 2. 计算物理边界在 YJ 空间下的极值
        bounds = np.array([[min_val], [max_val]], dtype=np.float32)
        bounds_yj = pt.transform(bounds)

        # 3. 用 YJ 拉伸过的新边界去拟合 MinMaxScaler
        scaler.fit(bounds_yj)
        
        # 4. 把数据完美压缩回 0~1 的物理标尺！
        y_trans = scaler.transform(y_yj).astype(np.float32)
    else:
        # 直接用原始物理边界规范化
        scaler.fit(np.array([[min_val], [max_val]], dtype=np.float32))
        y_trans = scaler.transform(y_raw).astype(np.float32)

    df[metric] = y_trans

    # 削峰采样逻辑
    if do_resample:
        if metric == "plant_layering" or df[metric].nunique() <= 10:
            df = _safe_group_sample(df, metric, max_cap=max_cap, seed=seed)
        else:
            bins = np.linspace(0.0, 1.0, 11) # 既然都归一化到 0-1 了，直接用 0-1 分箱
            df["_bin"] = pd.cut(df[metric], bins=bins, labels=False, include_lowest=True)
            df = _safe_group_sample(df, "_bin", max_cap=max_cap, seed=seed)
            df = df.drop(columns=["_bin"])

    return df, {"minmax": scaler, "yeo_johnson": pt}

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input_csv", type=str, required=True, help="全量总表 CSV")
    p.add_argument("--output_dir", type=str, required=True, help="输出清洗后的阶段一 CSV 目录")
    p.add_argument("--max_cap", type=int, default=25000, help="削峰上限")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    transformers_dir = os.path.join(args.output_dir, "transformers")
    os.makedirs(transformers_dir, exist_ok=True)

    df_all = read_csv_multi_encoding(args.input_csv)
    path_col = _find_path_col(df_all)
    if "file_name" not in df_all.columns:
        df_all["file_name"] = df_all[path_col].astype(str).apply(lambda x: os.path.basename(x))

    for metric in METRICS_11:
        if metric not in df_all.columns: continue
        
        use_yj = metric in YJ_METRICS
        df_metric, tfs = preprocess_metric_df(
            df_all=df_all, metric=metric, use_yj=use_yj, 
            do_resample=True, max_cap=args.max_cap, seed=42
        )

        out_csv = os.path.join(args.output_dir, f"{metric}_stage1.csv")
        df_export = df_metric[["file_name", path_col, metric]].rename(columns={path_col: "file_path"})
        df_export.to_csv(out_csv, index=False, encoding="utf-8-sig")

        tf_path = os.path.join(transformers_dir, f"{metric}_label_transformers.pkl")
        joblib.dump(tfs, tf_path)
        print(f"✅ [{metric:<25}] 处理完毕. 行数: {len(df_export):<6} | 范围: {df_export[metric].min():.2f} ~ {df_export[metric].max():.2f}")

if __name__ == "__main__":
    main()