"""
可视化第一阶段 11 个指标的训练/验证损失 和 R^2 曲线，
并给出整体平均损失 / 平均 R^2 的汇总视图。

优先使用 TensorBoard 事件日志；如果没有，再退回到 JSON 总体日志。

日志目录（与 train_pretrain2 一致）：
  <log_dir>/training_history.json          — 总体 loss / lr
  <log_dir>/<指标英文名>/events.out.tfevents* — 各指标 TB 标量（自动合并）

查看目录构成：python visualize_stage1_metrics.py --log_dir LOGS --inspect
"""

import os
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np

# 解决中文不显示和负号乱码问题
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

from tb_stage1_loader import inspect_stage1_log_dir, load_tb_scalars_stage1


def load_json_history(log_dir):
    """读取 logs/training_history.json（总体 train/val loss + lr）"""
    json_path = os.path.join(log_dir, "training_history.json")
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main():
    parser = argparse.ArgumentParser(description="可视化第一阶段 11 个指标的损失与 R^2")
    parser.add_argument(
        "--log_dir", type=str, default="./logs",
        help="第一阶段日志根目录（含 training_history.json；TB 可在根目录或各指标子文件夹，默认 ./logs）",
    )
    parser.add_argument(
        "--output", type=str, default="stage1_metrics_overview.png",
        help="输出图片文件名（默认 stage1_metrics_overview.png）"
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="仅打印 log 目录构成（JSON、各指标子目录、TensorBoard 标量数量）后退出",
    )
    args = parser.parse_args()

    if args.inspect:
        print(inspect_stage1_log_dir(args.log_dir))
        return

    tb_scalars = load_tb_scalars_stage1(args.log_dir)
    history = load_json_history(args.log_dir)

    # 11 个指标（英文名 -> 中文名）
    metrics = [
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
    num_metrics = len(metrics)

    # ========= 1. 先画“总体曲线”（来自 JSON） =========
    if history is not None:
        epochs = history.get("epoch") or list(range(1, len(history.get("train_loss", [])) + 1))
        train_loss = history.get("train_loss")
        val_loss = history.get("val_loss")
        lr = history.get("lr")

        if train_loss or val_loss:
            fig_json, ax_json = plt.subplots(figsize=(8, 5))
            if train_loss:
                ax_json.plot(epochs, train_loss, label="Train Loss", color="tab:blue")
                # 每轮在曲线上方标注数值
                for e, y in zip(epochs, train_loss):
                    ax_json.annotate(
                        f"{y:.3f}",
                        xy=(e, y),
                        xytext=(0, 6),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                        color="tab:blue",
                    )
            if val_loss:
                ax_json.plot(epochs, val_loss, label="Val Loss", color="tab:orange")
                # 每轮在曲线下方标注数值
                for e, y in zip(epochs, val_loss):
                    ax_json.annotate(
                        f"{y:.3f}",
                        xy=(e, y),
                        xytext=(0, -8),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                        color="tab:orange",
                    )
            ax_json.set_xlabel("Epoch")
            ax_json.set_ylabel("Loss")
            ax_json.set_title("阶段一：总体 Train/Val Loss（JSON）", fontsize=12, fontweight="bold")
            ax_json.grid(True, alpha=0.3)
            # 图例放到图形上方，避免遮挡曲线
            handles, labels = ax_json.get_legend_handles_labels()
            if handles:
                fig_json.legend(
                    handles,
                    labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.02),
                    ncol=len(handles),
                    frameon=False,
                    fontsize=9,
                )
            fig_json.tight_layout(rect=[0, 0, 1, 0.95])
            fig_json.savefig("stage1_overall_loss_from_json.png", dpi=150, bbox_inches="tight")
            print(f"[OK] 已保存: {os.path.abspath('stage1_overall_loss_from_json.png')}")

        if lr:
            fig_lr, ax_lr = plt.subplots(figsize=(8, 4))
            ax_lr.plot(epochs, lr, label="LR", color="tab:green")
            for e, y in zip(epochs, lr):
                ax_lr.annotate(
                    f"{y:.1e}",
                    xy=(e, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                    color="tab:green",
                )
            ax_lr.set_yscale("log")
            ax_lr.set_xlabel("Epoch")
            ax_lr.set_ylabel("Learning Rate")
            ax_lr.set_title("阶段一：学习率调度（JSON）", fontsize=12, fontweight="bold")
            ax_lr.grid(True, alpha=0.3)
            handles, labels = ax_lr.get_legend_handles_labels()
            if handles:
                fig_lr.legend(
                    handles,
                    labels,
                    loc="upper center",
                    bbox_to_anchor=(0.5, 1.02),
                    ncol=len(handles),
                    frameon=False,
                    fontsize=9,
                )
            fig_lr.tight_layout(rect=[0, 0, 1, 0.95])
            fig_lr.savefig("stage1_overall_lr_from_json.png", dpi=150, bbox_inches="tight")
            print(f"[OK] 已保存: {os.path.abspath('stage1_overall_lr_from_json.png')}")

    # ========= 2. 再画 11 个指标的详细图（需要 TensorBoard 日志） =========
    if tb_scalars is None:
        print(
            "[WARN] 未找到 TensorBoard 标量日志（或未安装 tensorboard），无法画 11 个指标的详细曲线。\n"
            "   若 TB 在子目录 LOGS/<指标英文名>/ 下，请把 --log_dir 指向 LOGS 根目录；"
            "   运行 python visualize_stage1_metrics.py --log_dir <LOGS> --inspect 查看检测结果。"
        )
        return

    rows = 4
    cols = 3
    fig, axes = plt.subplots(rows, cols, figsize=(18, 12))
    axes = axes.flatten()

    train_curves = []
    val_curves = []
    r2_curves = []

    def _last_segment(steps, vals):
        """
        只取同一 log_dir 下“最后一次训练”的片段：
        当 step 出现回退（例如从 19 -> 0），认为开启了新一轮训练。
        """
        if steps is None or vals is None:
            return None
        if not steps:
            return None
        seg_start = 0
        segments = []
        for i in range(1, len(steps)):
            if steps[i] < steps[i - 1]:
                segments.append((steps[seg_start:i], vals[seg_start:i]))
                seg_start = i
        segments.append((steps[seg_start:], vals[seg_start:]))
        # 只保留最后一段（最新的一次训练）
        last_steps, last_vals = segments[-1]
        return list(last_vals)

    legend_handles = None
    legend_labels = None

    for idx, (en_name, zh_name) in enumerate(metrics):
        ax = axes[idx]

        train_tag = f"Loss/Train_{en_name}"
        val_tag = f"Loss/Val_{en_name}"
        r2_tag = f"R2/Val_{en_name}"

        train_steps, train_vals_raw = tb_scalars.get(train_tag, (None, None))
        val_steps, val_vals_raw = tb_scalars.get(val_tag, (None, None))
        r2_steps, r2_vals_raw = tb_scalars.get(r2_tag, (None, None))

        train_vals = _last_segment(train_steps, train_vals_raw)
        val_vals = _last_segment(val_steps, val_vals_raw)
        r2_vals = _last_segment(r2_steps, r2_vals_raw)

        ax2 = None
        valid_mask = None

        # 如果有 R²，则用 0–1 之间的 R² 作为“有效 epoch 掩码”，同时裁剪对应的 loss
        if r2_vals is not None:
            r2_arr = np.array(r2_vals, dtype=float)
            valid_mask = (r2_arr >= 0.0) & (r2_arr <= 1.0)
            if valid_mask.any():
                r2_arr = r2_arr[valid_mask]
                epochs_local = list(range(1, len(r2_arr) + 1))
                ax2 = ax.twinx()
                ax2.plot(epochs_local, r2_arr, label=r"R$^2$", color="tab:green", linestyle="--")
                ax2.set_ylabel(r"R$^2$", color="tab:green")
                ax2.tick_params(axis="y", labelcolor="tab:green")
                ax2.axhline(y=0.0, color="gray", linestyle=":", alpha=0.5)
                # 每轮在 R^2 曲线上方标注数值
                for e, y in zip(epochs_local, r2_arr):
                    ax2.annotate(
                        f"{y:.3f}",
                        xy=(e, y),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        fontsize=6,
                        color="tab:green",
                    )
                r2_curves.append(r2_arr.tolist())
            else:
                # 全部 R² 都不在 0–1，视为无效
                r2_vals = None
                valid_mask = None

        # 根据 valid_mask（如果有）裁剪 train / val loss
        if train_vals is not None:
            train_arr = np.array(train_vals, dtype=float)
            if valid_mask is not None and len(train_arr) == len(valid_mask):
                train_arr = train_arr[valid_mask]
            if train_arr.size > 0:
                epochs_local = list(range(1, len(train_arr) + 1))
                ax.plot(epochs_local, train_arr, label="Train Loss", color="tab:blue")
                # 每轮在训练损失曲线上方标注数值
                for e, y in zip(epochs_local, train_arr):
                    ax.annotate(
                        f"{y:.3f}",
                        xy=(e, y),
                        xytext=(0, 4),
                        textcoords="offset points",
                        ha="center",
                        fontsize=6,
                        color="tab:blue",
                    )
                train_curves.append(train_arr.tolist())

        if val_vals is not None:
            val_arr = np.array(val_vals, dtype=float)
            if valid_mask is not None and len(val_arr) == len(valid_mask):
                val_arr = val_arr[valid_mask]
            if val_arr.size > 0:
                epochs_local = list(range(1, len(val_arr) + 1))
                ax.plot(epochs_local, val_arr, label="Val Loss", color="tab:orange")
                # 每轮在验证损失曲线下方标注数值
                for e, y in zip(epochs_local, val_arr):
                    ax.annotate(
                        f"{y:.3f}",
                        xy=(e, y),
                        xytext=(0, -6),
                        textcoords="offset points",
                        ha="center",
                        fontsize=6,
                        color="tab:orange",
                    )
                val_curves.append(val_arr.tolist())

        ax.set_title(f"{zh_name} ({en_name})", fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)

        lines, labels = ax.get_legend_handles_labels()
        if ax2:
            lines2, labels2 = ax2.get_legend_handles_labels()
            lines += lines2
            labels += labels2
        # 不在每个子图内画图例，只在整张图上画一份共用图例
        if lines and legend_handles is None:
            legend_handles, legend_labels = lines, labels

    for j in range(num_metrics, len(axes)):
        fig.delaxes(axes[j])

    # 共用一组图例，放在整张图下方，避免遮挡曲线
    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=len(legend_handles),
            frameon=False,
            fontsize=9,
        )

    plt.tight_layout(rect=[0, 0.06, 1, 0.95])
    fig.suptitle("阶段一：11 个指标的损失与 R$^2$（TensorBoard）", fontsize=14, fontweight="bold", y=0.995)

    # ========= 3. 整体平均曲线（按局部 epoch 索引平均） =========
    if val_curves or train_curves or r2_curves:
        def avg_curves(curves):
            if not curves:
                return None, 0
            lens = [len(c) for c in curves]
            L = min(lens)
            arr = np.array([c[:L] for c in curves], dtype=float)
            return list(arr.mean(axis=0)), L

        mean_train, L_train = avg_curves(train_curves)
        mean_val, L_val = avg_curves(val_curves)
        mean_r2, L_r2 = avg_curves(r2_curves)

        fig_avg, ax_avg = plt.subplots(figsize=(8, 5))

        # 平均训练损失
        if mean_train is not None and L_train > 0:
            epochs_train = list(range(1, L_train + 1))
            ax_avg.plot(epochs_train, mean_train, label="平均训练损失", color="tab:blue")
            # 每一轮标注数值
            for e, y in zip(epochs_train, mean_train):
                ax_avg.annotate(
                    f"{y:.3f}",
                    xy=(e, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="tab:blue",
                )

        # 平均验证损失
        if mean_val is not None and L_val > 0:
            epochs_val = list(range(1, L_val + 1))
            ax_avg.plot(epochs_val, mean_val, label="平均验证损失", color="tab:orange")
            for e, y in zip(epochs_val, mean_val):
                ax_avg.annotate(
                    f"{y:.3f}",
                    xy=(e, y),
                    xytext=(0, -10),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="tab:orange",
                )

        # 平均 R^2（右轴）
        if mean_r2 is not None and L_r2 > 0:
            epochs_r2 = list(range(1, L_r2 + 1))
            ax2 = ax_avg.twinx()
            ax2.plot(epochs_r2, mean_r2, label=r"平均 R$^2$", color="tab:green", linestyle="--")
            ax2.set_ylabel(r"平均 R$^2$", color="tab:green")
            ax2.tick_params(axis="y", labelcolor="tab:green")
            ax2.axhline(y=0.0, color="gray", linestyle=":", alpha=0.5)
            # 每一轮标注 R^2
            for e, y in zip(epochs_r2, mean_r2):
                ax2.annotate(
                    f"{y:.3f}",
                    xy=(e, y),
                    xytext=(0, 6),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8,
                    color="tab:green",
                )

            lines1, labels1 = ax_avg.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            # 共用图例放在图形上方
            fig_avg.legend(
                lines1 + lines2,
                labels1 + labels2,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=3,
                frameon=False,
                fontsize=9,
            )
        else:
            ax_avg.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=2,
                frameon=False,
                fontsize=9,
            )

        ax_avg.set_xlabel("Epoch")
        ax_avg.set_ylabel("Loss")
        ax_avg.set_title("阶段一：11 指标整体平均 Loss / R$^2$（TensorBoard）", fontsize=12, fontweight="bold")
        ax_avg.grid(True, alpha=0.3)
        overall_path = "stage1_metrics_overall.png"
        fig_avg.tight_layout()
        fig_avg.savefig(overall_path, dpi=150, bbox_inches="tight")
        print(f"[OK] 整体平均视图已保存: {os.path.abspath(overall_path)}")

    # ========= 4. 保存 11 指标子图汇总 =========
    plt.figure(fig.number)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"[OK] 11 指标详细视图已保存: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()