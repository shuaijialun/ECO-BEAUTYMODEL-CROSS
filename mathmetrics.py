"""
数学评估指标工具模块。

提供 calculate_all_metrics(preds, targets)：
  - R^2
  - PLCC（Pearson 线性相关系数）
  - SRCC（Spearman 等级相关系数）
  - MAE
"""

from typing import Dict

import numpy as np


def _safe_1d(a):
    a = np.asarray(a, dtype=float).ravel()
    if a.size == 0:
        return a
    # 去掉 NaN
    mask = ~np.isnan(a)
    return a[mask]


def calculate_all_metrics(preds, targets) -> Dict[str, float]:
    """
    计算 R^2、PLCC、SRCC、MAE。

    参数:
        preds: 预测值，一维或可展平的数组
        targets: 真实值，一维或可展平的数组

    返回:
        dict: {'r2': ..., 'plcc': ..., 'srcc': ..., 'mae': ...}
    """
    y_pred = _safe_1d(preds)
    y_true = _safe_1d(targets)

    n = min(y_pred.size, y_true.size)
    if n == 0:
        return {"r2": float("nan"), "plcc": float("nan"), "srcc": float("nan"), "mae": float("nan")}

    y_pred = y_pred[:n]
    y_true = y_true[:n]

    # R^2
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-12:
        r2 = 0.0
    else:
        r2 = 1.0 - ss_res / (ss_tot + 1e-12)

    # PLCC (Pearson)
    if n < 2 or np.std(y_true) < 1e-12 or np.std(y_pred) < 1e-12:
        plcc = 0.0
    else:
        plcc = float(np.corrcoef(y_true, y_pred)[0, 1])

    # SRCC (Spearman) - 简单基于排序的实现
    if n < 2:
        srcc = 0.0
    else:
        # 获取秩（ties 简单处理）
        rank_true = np.argsort(np.argsort(y_true))
        rank_pred = np.argsort(np.argsort(y_pred))
        if np.std(rank_true) < 1e-12 or np.std(rank_pred) < 1e-12:
            srcc = 0.0
        else:
            srcc = float(np.corrcoef(rank_true, rank_pred)[0, 1])

    # MAE
    mae = float(np.mean(np.abs(y_true - y_pred)))

    return {"r2": r2, "plcc": plcc, "srcc": srcc, "mae": mae}

