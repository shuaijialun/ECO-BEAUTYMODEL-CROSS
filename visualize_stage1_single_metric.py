"""
可视化第一阶段：单个指标的 Train/Val Loss + R^2 + LR（TensorBoard 标量）

用法示例：
  python visualize_stage1_single_metric.py --log_dir ./LOGS --metric green_view_ratio
  （TB 在 LOGS/green_view_ratio/ 下时，--log_dir 仍指向 LOGS 根目录即可）
"""

import os
import argparse
import matplotlib.pyplot as plt
import numpy as np

# 中文字体与负号
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

from tb_stage1_loader import load_tb_scalars_for_metric


METRICS = [
    ("green_view_ratio", "绿视率"),
    ("sky_openness", "天空开敞度"),
    ("water_openness", "水体开阔度"),
    ("artificial_element_ratio", "人工要素率"),
    ("plant_layering", "植物层次"),
    ("visual_entropy_norm", "归一化视觉熵"),
    ("colour_entropy_norm", "归一化色彩熵"),
    ("rms_contrast", "均方根对比度"),
    ("brightness", "亮度"),
    ("saturation", "饱和度"),
    ("color_density", "颜色密度"),
]
EN2ZH = {en: zh for en, zh in METRICS}


def last_segment(steps, values):
    """取同一 tag 的最后一次训练片段（step 回退视为新段）"""
    if steps is None or values is None:
        return None, None
    if len(steps) == 0:
        return None, None
    seg_start = 0
    for i in range(1, len(steps)):
        if steps[i] < steps[i - 1]:
            seg_start = i
    return steps[seg_start:], values[seg_start:]


def annotate(ax, xs, ys, color, dy=6, fmt="{:.3f}", fontsize=7):
    for x, y in zip(xs, ys):
        ax.annotate(
            fmt.format(y),
            xy=(x, y),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=fontsize,
            color=color,
        )


def main():
    p = argparse.ArgumentParser(description="阶段一：单指标可视化（TB标量）")
    p.add_argument(
        "--log_dir",
        type=str,
        default="./logs",
        help="阶段一 log 根目录（TB 可在根下或各指标子目录，默认 ./logs）",
    )
    p.add_argument("--metric", type=str, required=True, help="指标英文名，例如 green_view_ratio")
    p.add_argument("--output", type=str, default=None, help="输出图片路径（默认自动命名）")
    p.add_argument("--annotate_every", type=int, default=1, help="每隔多少轮标注一次数值（默认1=每轮）")
    args = p.parse_args()

    metric = args.metric.strip()
    zh = EN2ZH.get(metric, metric)

    tb = load_tb_scalars_for_metric(args.log_dir, metric)
    if tb is None:
        print(
            "[ERR] 未找到 TensorBoard 标量日志（或未安装 tensorboard）。\n"
            "   请确认 LOGS 根目录或 LOGS/<指标名>/ 下有 events.out.tfevents 文件；"
            "   可用 visualize_stage1_metrics.py --inspect 检查。"
        )
        return

    train_tag = f"Loss/Train_{metric}"
    val_tag = f"Loss/Val_{metric}"
    r2_tag = f"R2/Val_{metric}"
    lr_tag = f"LR_{metric}"

    train_steps, train_vals = tb.get(train_tag, (None, None))
    val_steps, val_vals = tb.get(val_tag, (None, None))
    r2_steps, r2_vals = tb.get(r2_tag, (None, None))
    lr_steps, lr_vals = tb.get(lr_tag, (None, None))

    train_steps, train_vals = last_segment(train_steps, train_vals)
    val_steps, val_vals = last_segment(val_steps, val_vals)
    r2_steps, r2_vals = last_segment(r2_steps, r2_vals)
    lr_steps, lr_vals = last_segment(lr_steps, lr_vals)

    # 使用本地 epoch 轴（1..N）
    fig, ax = plt.subplots(figsize=(10, 5))

    handles = []
    labels = []

    # R2 有效 mask（过滤历史异常值）
    valid_mask = None
    if r2_vals is not None and len(r2_vals) > 0:
        r2_arr = np.array(r2_vals, dtype=float)
        valid_mask = (r2_arr >= 0.0) & (r2_arr <= 1.0)
        if valid_mask.any():
            r2_arr = r2_arr[valid_mask]
            x_r2 = list(range(1, len(r2_arr) + 1))
            ax2 = ax.twinx()
            h = ax2.plot(x_r2, r2_arr, label=r"R$^2$", color="tab:green", linestyle="--")[0]
            ax2.set_ylabel(r"R$^2$", color="tab:green")
            ax2.tick_params(axis="y", labelcolor="tab:green")
            ax2.axhline(y=0.0, color="gray", linestyle=":", alpha=0.5)

            # 标注
            if args.annotate_every > 0:
                for i, (x, y) in enumerate(zip(x_r2, r2_arr), start=1):
                    if i % args.annotate_every == 0:
                        ax2.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 4),
                                     ha="center", fontsize=7, color="tab:green")
            handles.append(h)
            labels.append(r"R$^2$")
        else:
            valid_mask = None
    else:
        valid_mask = None

    # Loss（如果 r2_mask 长度一致，则同步裁剪）
    if train_vals is not None and len(train_vals) > 0:
        arr = np.array(train_vals, dtype=float)
        if valid_mask is not None and len(valid_mask) == len(arr):
            arr = arr[valid_mask]
        x = list(range(1, len(arr) + 1))
        h = ax.plot(x, arr, label="Train Loss", color="tab:blue")[0]
        if args.annotate_every > 0:
            for i, (xx, yy) in enumerate(zip(x, arr), start=1):
                if i % args.annotate_every == 0:
                    ax.annotate(f"{yy:.3f}", (xx, yy), textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=7, color="tab:blue")
        handles.append(h)
        labels.append("Train Loss")

    if val_vals is not None and len(val_vals) > 0:
        arr = np.array(val_vals, dtype=float)
        if valid_mask is not None and len(valid_mask) == len(arr):
            arr = arr[valid_mask]
        x = list(range(1, len(arr) + 1))
        h = ax.plot(x, arr, label="Val Loss", color="tab:orange")[0]
        if args.annotate_every > 0:
            for i, (xx, yy) in enumerate(zip(x, arr), start=1):
                if i % args.annotate_every == 0:
                    ax.annotate(f"{yy:.3f}", (xx, yy), textcoords="offset points", xytext=(0, -10),
                                ha="center", fontsize=7, color="tab:orange")
        handles.append(h)
        labels.append("Val Loss")

    # LR（可选，放在同一张图上用第三坐标轴会太挤；这里改成右上角文字说明）
    if lr_vals is not None and len(lr_vals) > 0:
        lr_arr = np.array(lr_vals, dtype=float)
        if valid_mask is not None and len(valid_mask) == len(lr_arr):
            lr_arr = lr_arr[valid_mask]
        ax.text(
            0.01,
            0.01,
            f"LR(last)={lr_arr[-1]:.2e}",
            transform=ax.transAxes,
            fontsize=9,
            va="bottom",
        )

    ax.set_title(f"阶段一：{zh}（{metric}）Loss 与 R$^2$", fontsize=13, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)

    if handles:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02),
                   ncol=len(handles), frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])

    out = args.output or os.path.join(args.log_dir, f"stage1_{metric}_single.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[OK] 已保存: {os.path.abspath(out)}")


if __name__ == "__main__":
    main()

