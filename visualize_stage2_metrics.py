"""
可视化第二阶段（联合优化）的训练指标，以阶段一可视化为参考风格：
- 使用 JSON 日志（logs_joint/training_history.json）
- 展示：指标损失、评分损失、总损失、R^2、学习率
- 图中使用中文标签与上标格式（R^2）
"""

import os
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np

# 全局字体与符号设置：确保中文、上标/下标等正常显示
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


def load_json_history(log_dir: str):
    """读取 logs_joint/training_history.json（第二阶段训练日志）"""
    json_path = os.path.join(log_dir, "training_history.json")
    if not os.path.exists(json_path):
        print(f"❌ 未找到阶段二 JSON 日志: {json_path}")
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ 读取 JSON 日志失败: {json_path} ({e})")
        return None


def annotate_line(ax, epochs, values, color, dy=6, fmt="{:.3f}", fontsize=7):
    """在折线图上为每个点标注数值"""
    if epochs is None or values is None:
        return
    if len(epochs) != len(values):
        return
    for e, y in zip(epochs, values):
        ax.annotate(
            fmt.format(y),
            xy=(e, y),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=fontsize,
            color=color,
        )


def main():
    parser = argparse.ArgumentParser(description="可视化第二阶段（联合优化）训练指标")
    parser.add_argument(
        "--log_dir",
        type=str,
        default="./logs_joint",
        help="第二阶段日志目录（train_joint.py 的 log_dir，默认 ./logs_joint）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="stage2_metrics_overview.png",
        help="输出图片文件名（默认 stage2_metrics_overview.png）",
    )
    args = parser.parse_args()

    history = load_json_history(args.log_dir)
    if history is None:
        return

    # 基本数据
    epochs = history.get("epoch")
    if not epochs:
        # 如果没有显式 epoch，按长度生成 1..N
        ref_len = len(history.get("train_loss", []))
        epochs = list(range(1, ref_len + 1))

    train_metrics_loss = history.get("train_metrics_loss")
    val_metrics_loss = history.get("val_metrics_loss")
    train_score_loss = history.get("train_score_loss")
    val_score_loss = history.get("val_score_loss")
    train_total_loss = history.get("train_loss")
    val_total_loss = history.get("val_loss")
    lr = history.get("lr")
    r2_scores = history.get("r2_score")

    # 创建 2x2 总览图
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    axes = axes.flatten()

    # ================== 子图1：指标损失（Metrics Loss） ==================
    ax1 = axes[0]
    has_any = False
    if train_metrics_loss:
        ax1.plot(
            epochs,
            train_metrics_loss,
            label="训练指标损失",
            color="tab:blue",
            marker="o",
            markersize=4,
        )
        annotate_line(ax1, epochs, train_metrics_loss, color="tab:blue", dy=6)
        has_any = True
    if val_metrics_loss:
        ax1.plot(
            epochs,
            val_metrics_loss,
            label="验证指标损失",
            color="tab:orange",
            marker="s",
            markersize=4,
        )
        annotate_line(ax1, epochs, val_metrics_loss, color="tab:orange", dy=-8)
        has_any = True
    if has_any:
        ax1.set_title("阶段二：指标损失（Metrics Loss）", fontsize=12, fontweight="bold")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.grid(True, alpha=0.3)
        handles, labels = ax1.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=len(handles),
                frameon=False,
                fontsize=9,
            )
    else:
        ax1.text(0.5, 0.5, "无指标损失数据", ha="center", va="center", fontsize=12)
        ax1.set_axis_off()

    # ================== 子图2：评分损失（Score Loss） ==================
    ax2 = axes[1]
    has_any = False
    if train_score_loss:
        ax2.plot(
            epochs,
            train_score_loss,
            label="训练评分损失",
            color="tab:green",
            marker="o",
            markersize=4,
        )
        annotate_line(ax2, epochs, train_score_loss, color="tab:green", dy=6)
        has_any = True
    if val_score_loss:
        ax2.plot(
            epochs,
            val_score_loss,
            label="验证评分损失",
            color="tab:red",
            marker="s",
            markersize=4,
        )
        annotate_line(ax2, epochs, val_score_loss, color="tab:red", dy=-8)
        has_any = True
    if has_any:
        ax2.set_title("阶段二：评分损失（Score Loss）", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right", fontsize=9, frameon=False)
    else:
        ax2.text(0.5, 0.5, "无评分损失数据", ha="center", va="center", fontsize=12)
        ax2.set_axis_off()

    # ================== 子图3：总损失（Total Loss） ==================
    ax3 = axes[2]
    has_any = False
    if train_total_loss:
        ax3.plot(
            epochs,
            train_total_loss,
            label="训练总损失",
            color="tab:blue",
            marker="o",
            markersize=4,
        )
        annotate_line(ax3, epochs, train_total_loss, color="tab:blue", dy=6)
        has_any = True
    if val_total_loss:
        ax3.plot(
            epochs,
            val_total_loss,
            label="验证总损失",
            color="tab:orange",
            marker="s",
            markersize=4,
        )
        annotate_line(ax3, epochs, val_total_loss, color="tab:orange", dy=-8)
        has_any = True
    if has_any:
        ax3.set_title("阶段二：总损失（指标 + 评分）", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="upper right", fontsize=9, frameon=False)
    else:
        ax3.text(0.5, 0.5, "无总损失数据", ha="center", va="center", fontsize=12)
        ax3.set_axis_off()

    # ================== 子图4：R^2 与学习率 ==================
    ax4 = axes[3]
    has_r2 = bool(r2_scores)
    has_lr = bool(lr)

    if has_r2:
        epochs_r2 = (
            epochs if len(epochs) == len(r2_scores) else list(range(1, len(r2_scores) + 1))
        )
        ax4.plot(
            epochs_r2,
            r2_scores,
            label=r"R$^2$",
            color="tab:green",
            marker="o",
            markersize=4,
        )
        annotate_line(ax4, epochs_r2, r2_scores, color="tab:green", dy=6)
        ax4.axhline(y=0.0, color="gray", linestyle=":", alpha=0.5)
        ax4.set_ylabel(r"R$^2$", color="tab:green")
        ax4.tick_params(axis="y", labelcolor="tab:green")

    ax4.set_xlabel("Epoch")
    ax4.set_title("阶段二：R$^2$ 与学习率", fontsize=12, fontweight="bold")
    ax4.grid(True, alpha=0.3)

    if has_lr:
        epochs_lr = epochs if len(epochs) == len(lr) else list(range(1, len(lr) + 1))
        ax_lr = ax4.twinx()
        ax_lr.plot(
            epochs_lr,
            lr,
            label="学习率",
            color="tab:blue",
            linestyle="--",
            marker="s",
            markersize=4,
        )
        # 注学习率，科学计数法
        for e, y in zip(epochs_lr, lr):
            ax_lr.annotate(
                f"{y:.1e}",
                xy=(e, y),
                xytext=(0, -8),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color="tab:blue",
            )
        ax_lr.set_ylabel("Learning Rate", color="tab:blue")
        ax_lr.tick_params(axis="y", labelcolor="tab:blue")
        ax_lr.set_yscale("log")

        # 合并图例
        lines1, labels1 = ax4.get_legend_handles_labels()
        lines2, labels2 = ax_lr.get_legend_handles_labels()
        if lines1 or lines2:
            ax_lr.legend(
                lines1 + lines2,
                labels1 + labels2,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.02),
                ncol=2,
                frameon=False,
                fontsize=9,
            )
    else:
        if has_r2:
            ax4.legend(loc="upper right", fontsize=9, frameon=False)

    fig.suptitle(
        "阶段二：联合优化训练指标可视化",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"✅ 阶段二可视化图表已保存: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()

