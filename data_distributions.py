"""
11 指标：原始总表 vs stage1 清洗后 CSV 的分布对比，合并为一张总图。
"""
from __future__ import annotations

import os
import warnings
from typing import Optional

import matplotlib
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ================= 配置区 =================
RAW_CSV_PATH = r"D:\deeplearning\testmodel 1229\data\Labels\all_metrics_utf8.csv"
STAGE1_CSV_DIR = r"D:\deeplearning\testmodel 1229\data\Labels\metrics_stage1_clean"
PLOT_OUTPUT_DIR = r"D:\deeplearning\testmodel 1229\data\Labels"

# 与 stage1 一致的 11 个指标（列名需与总表 / *_stage1.csv 一致）
METRICS_11 = [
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
]

# 子图标题用中文（与 stage1 col2zh 对齐）
METRIC_ZH = {
    "green_view_ratio": "绿视率",
    "sky_openness": "天空开敞度",
    "water_openness": "水体开阔度",
    "artificial_element_ratio": "人工要素率",
    "plant_layering": "植物层次",
    "visual_entropy_norm": "归一化视觉熵",
    "colour_entropy_norm": "归一化色彩熵",
    "rms_contrast": "均方根对比度",
    "brightness": "亮度",
    "saturation": "饱和度",
    "color_density": "颜色密度",
}

# 合并总图文件名
COMBINED_FIG_NAME = "all_11_metrics_distribution.png"

# 模块级：成功加载后的中文字体（显式传给 title/label/legend，避免仍显示方框）
_CN_FONT_PROP: Optional[fm.FontProperties] = None


def _windows_font_file_candidates() -> list[str]:
    """按优先级列出常见中文字体文件（.ttc/.ttf），路径基于 WINDIR。"""
    windir = os.environ.get("WINDIR", r"C:\Windows")
    font_dir = os.path.join(windir, "Fonts")
    # 文件名大小写在部分系统上不一致，同一字体多写几种拼写
    filenames = [
        "msyh.ttc",
        "MSYH.TTC",
        "msyhbd.ttc",
        "MSYHBD.TTC",
        "msyhl.ttc",
        "MSYHL.TTC",
        "simhei.ttf",
        "SIMHEI.TTF",
        "simsun.ttc",
        "SIMSUN.TTC",
        "simsunb.ttf",
        "SIMSUNB.TTF",
        "msjh.ttc",
        "MSJH.TTC",
        "msjhl.ttc",
        "MSJHL.TTC",
        "Deng.ttf",
        "DENG.TTF",
        "STXIHEI.TTF",
        "stkaiti.ttf",
        "STKAITI.TTF",
        "STSONG.TTF",
        "stsong.ttf",
    ]
    out: list[str] = []
    seen: set[str] = set()
    for name in filenames:
        p = os.path.join(font_dir, name)
        if p.lower() in seen:
            continue
        seen.add(p.lower())
        out.append(p)
    return out


def setup_chinese_font() -> Optional[fm.FontProperties]:
    """
    解决中文方框问题（最稳做法）：
    1) 直接从 C:\\Windows\\Fonts 加载 .ttc/.ttf
    2) fontManager.addfont 注册
    3) 同步 rcParams + 返回 FontProperties，供 set_title / suptitle / legend 显式使用

    仅按“字体内部名称”匹配 ttflist 在 Windows 上经常失败，故必须用文件路径。

    可选：设置环境变量 MATPLOTLIB_CN_FONT 为 .ttf/.ttc 的绝对路径，强制使用该字体。
    """
    global _CN_FONT_PROP
    plt.rcParams["axes.unicode_minus"] = False

    custom = os.environ.get("MATPLOTLIB_CN_FONT", "").strip()
    if custom and os.path.isfile(custom):
        try:
            fm.fontManager.addfont(custom)
            prop = fm.FontProperties(fname=custom)
            family_name = prop.get_name()
            if family_name:
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [
                    family_name,
                    "Microsoft YaHei",
                    "SimHei",
                    "DejaVu Sans",
                ]
                _CN_FONT_PROP = prop
                print(f"[字体] 使用环境变量 MATPLOTLIB_CN_FONT: {custom}")
                print(f"[字体] matplotlib family 名称: {family_name}")
                return prop
        except Exception as e:
            print(f"[字体] MATPLOTLIB_CN_FONT 加载失败: {e}")

    for font_path in _windows_font_file_candidates():
        if not os.path.isfile(font_path):
            continue
        try:
            fm.fontManager.addfont(font_path)
        except Exception:
            continue
        try:
            prop = fm.FontProperties(fname=font_path)
            family_name = prop.get_name()
            if not family_name:
                continue
            # 全局：后续 seaborn / 默认文字
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [family_name, "Microsoft YaHei", "SimHei", "DejaVu Sans"]
            _CN_FONT_PROP = prop
            print(f"[字体] 已注册中文字体: {font_path}")
            print(f"[字体] matplotlib 使用 family 名称: {family_name}")
            return prop
        except Exception:
            continue

    print(
        "[字体] 警告: 未在 Windows Fonts 目录找到可用中文字体文件。"
        "请确认存在 msyh.ttc 或 simhei.ttf，或切换到 Agent 模式手动指定 FONT_FILE 路径。"
    )
    _CN_FONT_PROP = None
    return None


def _text_kw(prop: Optional[fm.FontProperties]) -> dict:
    if prop is None:
        return {}
    return {"fontproperties": prop}


def read_raw_metric(path: str, metric: str) -> pd.Series:
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except Exception:
            df = None
    if df is None:
        raise ValueError(f"无法读取: {path}")
    if metric not in df.columns:
        raise KeyError(f"总表缺少列: {metric}")
    return df[metric].dropna()


def read_stage1_metric(stage1_dir: str, metric: str) -> pd.Series:
    csv_path = os.path.join(stage1_dir, f"{metric}_stage1.csv")
    for enc in ("utf-8-sig", "utf-8", "gbk", "gb2312"):
        try:
            df = pd.read_csv(csv_path, encoding=enc)
            break
        except Exception:
            df = None
    if df is None:
        raise ValueError(f"无法读取: {csv_path}")
    if metric not in df.columns:
        raise KeyError(f"{csv_path} 缺少列: {metric}")
    return df[metric].dropna()


def plot_combined_11_metrics() -> Optional[str]:
    """3×4 外网格，每格内再分左右两轴：左=原始物理量纲，右=清洗后 [0,1]，避免同一 x 轴误导。"""
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    # 先设主题再注册字体：避免 seaborn 覆盖部分 rc；注册后再巩固一次 sans-serif
    sns.set_theme(style="whitegrid", context="talk")
    cn_fp = setup_chinese_font()
    if cn_fp is not None:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [cn_fp.get_name(), "DejaVu Sans"]

    fig = plt.figure(figsize=(26, 18))
    outer = gridspec.GridSpec(3, 4, figure=fig, hspace=0.48, wspace=0.32)
    tk = _text_kw(cn_fp)

    for idx, metric in enumerate(METRICS_11):
        title_zh = METRIC_ZH.get(metric, metric)
        try:
            raw_data = read_raw_metric(RAW_CSV_PATH, metric)
            clean_data = read_stage1_metric(STAGE1_CSV_DIR, metric)
        except Exception as e:
            warnings.warn(f"[{metric}] 跳过: {e}")
            ax = fig.add_subplot(outer[idx])
            ax.text(
                0.5,
                0.5,
                f"数据缺失\n{metric}\n{e}",
                ha="center",
                va="center",
                fontsize=10,
                **tk,
            )
            ax.set_title(f"{title_zh}", fontsize=11, fontweight="bold", **tk)
            ax.axis("off")
            continue

        inner = gridspec.GridSpecFromSubplotSpec(
            1, 2, subplot_spec=outer[idx], wspace=0.22
        )
        ax_raw = fig.add_subplot(inner[0, 0])
        ax_clean = fig.add_subplot(inner[0, 1])

        sns.histplot(
            raw_data,
            bins=40,
            color="coral",
            alpha=0.75,
            ax=ax_raw,
            kde=True,
            stat="density",
            edgecolor="white",
        )
        sns.histplot(
            clean_data,
            bins=40,
            color="mediumseagreen",
            alpha=0.75,
            ax=ax_clean,
            kde=True,
            stat="density",
            edgecolor="white",
        )

        rmin, rmax = float(raw_data.min()), float(raw_data.max())
        cmin, cmax = float(clean_data.min()), float(clean_data.max())
        ax_raw.set_xlim(rmin - 0.02 * (rmax - rmin or 1), rmax + 0.02 * (rmax - rmin or 1))
        ax_clean.set_xlim(-0.02, 1.02)

        ax_raw.set_title(
            f"{title_zh}\n原始（物理量纲）\n范围 [{rmin:.3g}, {rmax:.3g}]",
            fontsize=9,
            fontweight="bold",
            **tk,
        )
        ax_clean.set_title(
            f"清洗后（模型输入 0~1）\n范围 [{cmin:.3g}, {cmax:.3g}]",
            fontsize=9,
            fontweight="bold",
            **tk,
        )
        ax_raw.set_xlabel("原始值", **tk)
        ax_clean.set_xlabel("归一化值", **tk)
        ax_raw.set_ylabel("密度", **tk)
        ax_clean.set_ylabel("密度", **tk)

    # 第 12 格空白
    ax_blank = fig.add_subplot(outer[11])
    ax_blank.axis("off")

    fig.suptitle(
        "11 项指标：左=原始总表（物理量纲），右=Stage1 清洗后（0~1）；分列坐标系对比",
        fontsize=16,
        fontweight="bold",
        y=0.995,
        **tk,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = os.path.join(PLOT_OUTPUT_DIR, COMBINED_FIG_NAME)
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"总图已保存: {out_path}")
    return out_path


def main() -> None:
    plot_combined_11_metrics()
    print("完成。")


if __name__ == "__main__":
    main()
