"""
可视化第三阶段（Concept Bottleneck / 五分类头）训练指标，风格对齐 visualize_stage2_metrics.py。

数据来源（与 stage3/run_stage3.py 写入 TensorBoard 一致）：
  <log_dir>/tensorboard/events.out.tfevents*           — 单次划分
  <log_dir>/tensorboard/foldK/events.out.tfevents*     — K 折时按折存放

标量标签：Loss/Train、Loss/Val、Metrics/Val_Acc、Metrics/MacroF1、Metrics/QWK、
         Metrics/MAE、Metrics/RMSE、Metrics/R2、LR

用法：
  python visualize_stage3_metrics.py --log_dir ./logs_transfer
  python visualize_stage3_metrics.py --log_dir ./logs_transfer --fold 2
  python visualize_stage3_metrics.py --log_dir ./logs_transfer --annotate  # 稀疏标注关键点
  python visualize_stage3_metrics.py --log_dir ./logs_transfer --inspect
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


def _configure_plot_fonts() -> None:
    """注册系统字体，避免中文标题/标签为方框；关闭 Unicode 减号以免缺字形告警。"""
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["mathtext.default"] = "regular"

    if platform.system() == "Windows":
        windir = os.environ.get("WINDIR", r"C:\Windows")
        for fname in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"):
            fpath = os.path.join(windir, "Fonts", fname)
            if not os.path.isfile(fpath):
                continue
            try:
                font_manager.fontManager.addfont(fpath)
                fam = font_manager.FontProperties(fname=fpath).get_name()
                plt.rcParams["font.family"] = "sans-serif"
                plt.rcParams["font.sans-serif"] = [fam, "SimHei", "Microsoft YaHei", "DejaVu Sans"]
                return
            except Exception:
                continue

    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
        "sans-serif",
    ]
    plt.rcParams["font.family"] = "sans-serif"


_configure_plot_fonts()

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False
    EventAccumulator = None  # type: ignore[misc, assignment]


def _list_event_dirs(tb_root: str) -> list[str]:
    """返回含有 events 文件的目录列表（含 tb_root 自身或 fold* 子目录）。"""
    if not os.path.isdir(tb_root):
        return []

    def has_events(d: str) -> bool:
        try:
            return any(
                fn.startswith("events.") for fn in os.listdir(d) if os.path.isfile(os.path.join(d, fn))
            )
        except OSError:
            return False

    out: list[str] = []
    if has_events(tb_root):
        out.append(tb_root)

    fold_dirs: list[tuple[int, str]] = []
    for name in sorted(os.listdir(tb_root)):
        path = os.path.join(tb_root, name)
        if not os.path.isdir(path):
            continue
        m = re.match(r"^fold(\d+)$", name, re.I)
        if m and has_events(path):
            fold_dirs.append((int(m.group(1)), path))

    fold_dirs.sort(key=lambda x: x[0])
    for _, p in fold_dirs:
        if p not in out:
            out.append(p)

    return out


def resolve_tensorboard_run_dir(log_dir: str, fold: int | None) -> tuple[str | None, str]:
    """
    解析本次要读取的 TB 目录。
    返回 (目录或 None, 说明字符串)。
    """
    tb_root = os.path.join(log_dir, "tensorboard")
    if not os.path.isdir(tb_root):
        return None, f"未找到 TensorBoard 目录: {tb_root}"

    if not HAS_TENSORBOARD:
        return None, "未安装 tensorboard，无法读取标量。请执行: pip install tensorboard"

    if fold is not None:
        fp = os.path.join(tb_root, f"fold{fold}")
        if os.path.isdir(fp):
            return fp, f"使用 K 折目录: fold{fold}"
        return None, f"未找到 {fp}（请确认已训练过该折）"

    dirs = _list_event_dirs(tb_root)
    if not dirs:
        return None, f"{tb_root} 下未发现 events.out.tfevents* 文件"

    # 优先：根目录有直接 events（单次划分）
    if tb_root in dirs and len(dirs) > 1:
        return tb_root, "单次划分（tensorboard 根目录含事件文件）"
    if len(dirs) == 1:
        return dirs[0], f"唯一事件目录: {os.path.relpath(dirs[0], log_dir)}"

    # 多个 fold 子目录，默认第一折
    first_fold = dirs[0] if dirs[0] != tb_root else dirs[1]
    rel = os.path.relpath(first_fold, log_dir)
    return first_fold, f"检测到多折，默认使用 {rel}（可用 --fold N 指定）"


def _normalize_step_series(
    steps: list[int], vals: list[float]
) -> tuple[list[int], list[float]]:
    """
    按 step 升序排列；同一 step 多条记录时保留最后一条（续训 / 多事件文件常见）。
    未排序的 TB 数据会导致 plot 按写入顺序连线，出现「乱线」。
    """
    if len(steps) != len(vals):
        n = min(len(steps), len(vals))
        steps, vals = steps[:n], vals[:n]
    merged: dict[int, float] = {}
    for s, v in zip(steps, vals):
        merged[int(s)] = float(v)
    st_sorted = sorted(merged.keys())
    return st_sorted, [merged[s] for s in st_sorted]


def load_tb_scalars(run_dir: str) -> dict[str, tuple[list[int], list[float]]]:
    """tag -> (steps, values)。step 与 run_stage3 中 epoch 一致（通常从 0 起）。"""
    ea = EventAccumulator(run_dir)
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    out: dict[str, tuple[list[int], list[float]]] = {}
    for tag in tags:
        evs = ea.Scalars(tag)
        raw_s = [int(e.step) for e in evs]
        raw_v = [float(e.value) for e in evs]
        out[tag] = _normalize_step_series(raw_s, raw_v)
    return out


def steps_to_epoch_axis(steps: list[int]) -> list[float]:
    """TB 中 step 为 epoch 索引时，横轴显示为从 1 开始的轮次。"""
    return [float(s) + 1.0 for s in steps]


def _markevery(n: int) -> int:
    """长序列只每隔若干点显示标记，避免折线被圆点盖住。"""
    if n <= 1:
        return 1
    if n <= 35:
        return 1
    return max(1, n // 28)


def annotate_line_sparse(
    ax,
    xs: list[float],
    values: list[float],
    color: str,
    *,
    max_labels: int = 14,
    dy: float = 5.0,
    fmt: str = "{:.3f}",
    fontsize: int = 6,
) -> None:
    """仅在曲线上标少量点，避免百轮训练时文字叠成色块。"""
    if len(xs) != len(values) or not xs:
        return
    n = len(xs)
    if n <= max_labels:
        idx = list(range(n))
    else:
        idx = [int(i) for i in np.linspace(0, n - 1, max_labels, dtype=float)]
    for i in idx:
        ax.annotate(
            fmt.format(values[i]),
            xy=(xs[i], values[i]),
            xytext=(0, dy),
            textcoords="offset points",
            ha="center",
            fontsize=fontsize,
            color=color,
            clip_on=True,
        )


def inspect_log_dir(log_dir: str) -> str:
    tb_root = os.path.join(log_dir, "tensorboard")
    lines = [f"log_dir: {os.path.abspath(log_dir)}", f"tensorboard: {os.path.abspath(tb_root)}"]
    if not os.path.isdir(tb_root):
        lines.append("  (tensorboard 目录不存在)")
        return "\n".join(lines)

    dirs = _list_event_dirs(tb_root)
    if not dirs:
        lines.append("  未发现 events 文件")
        return "\n".join(lines)

    for d in dirs:
        rel = os.path.relpath(d, log_dir)
        lines.append(f"  - {rel}")
        if not HAS_TENSORBOARD:
            continue
        try:
            sc = load_tb_scalars(d)
            lines.append(f"    标量条数: {len(sc)}  tags: {', '.join(sorted(sc.keys())[:12])}{'...' if len(sc) > 12 else ''}")
        except Exception as e:
            lines.append(f"    读取失败: {e}")

    return "\n".join(lines)


def plot_stage3(
    data: dict[str, tuple[list[int], list[float]]],
    title_suffix: str,
    output_path: str,
    annotate: bool,
) -> bool:
    """绘制 2x2 总览图（默认不逐点标注；线宽/稀疏标记/阶梯 LR，便于长训练可读）。"""
    def get_xy(tag: str) -> tuple[list[float], list[float]] | None:
        if tag not in data:
            return None
        steps, vals = data[tag]
        if not steps:
            return None
        xs = steps_to_epoch_axis(steps)
        return xs, vals

    def lw_kw(n: int, marker: str) -> dict:
        return {
            "linewidth": 2.0,
            "markersize": 3.2 if n > 80 else 3.8,
            "markevery": _markevery(n),
            "marker": marker,
            "alpha": 0.95,
        }

    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    fig.suptitle(f"阶段三：Concept Bottleneck 训练指标{title_suffix}", fontsize=15, fontweight="bold")

    # ---- 1: Loss ----
    ax = axes[0, 0]
    got = False
    for tag, label, color, mk in (
        ("Loss/Train", "训练损失", "tab:blue", "o"),
        ("Loss/Val", "验证损失", "tab:orange", "s"),
    ):
        xy = get_xy(tag)
        if xy:
            xs, ys = xy
            n = len(xs)
            ax.plot(xs, ys, label=label, color=color, **lw_kw(n, mk))
            if annotate:
                annotate_line_sparse(
                    ax, xs, ys, color=color, dy=7 if "Train" in tag else -9, max_labels=12
                )
            got = True
    if got:
        ax.set_title("训练 / 验证损失（交叉熵）", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.92, edgecolor="0.85")
    else:
        ax.text(0.5, 0.5, "无 Loss 标量", ha="center", va="center")
        ax.set_axis_off()

    # ---- 2: QWK & Macro-F1 ----
    ax = axes[0, 1]
    got = False
    for tag, label, color, mk in (
        ("Metrics/QWK", "QWK", "tab:green", "o"),
        ("Metrics/MacroF1", "Macro-F1", "tab:red", "D"),
    ):
        xy = get_xy(tag)
        if xy:
            xs, ys = xy
            n = len(xs)
            ax.plot(xs, ys, label=label, color=color, **lw_kw(n, mk))
            if annotate:
                annotate_line_sparse(ax, xs, ys, color=color, dy=5, max_labels=12)
            got = True
    if got:
        ax.set_title("验证 QWK 与 Macro-F1", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("分数")
        ax.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)
        ax.legend(loc="lower right", fontsize=9, framealpha=0.92, edgecolor="0.85")
    else:
        ax.text(0.5, 0.5, "无 QWK / Macro-F1", ha="center", va="center")
        ax.set_axis_off()

    # ---- 3: Val Acc + MAE / RMSE ----
    ax = axes[1, 0]
    got = False
    xy_acc = get_xy("Metrics/Val_Acc")
    if xy_acc:
        xs, ys = xy_acc
        n = len(xs)
        ax.plot(xs, ys, label="验证准确率", color="tab:blue", **lw_kw(n, "o"))
        if annotate:
            annotate_line_sparse(ax, xs, ys, color="tab:blue", max_labels=12)
        got = True
    ax_err = ax.twinx() if xy_acc else ax
    for tag, label, color, mk in (
        ("Metrics/MAE", "MAE", "tab:orange", "^"),
        ("Metrics/RMSE", "RMSE", "tab:brown", "v"),
    ):
        xy = get_xy(tag)
        if xy:
            xs, ys = xy
            n = len(xs)
            ax_err.plot(
                xs,
                ys,
                label=label,
                color=color,
                linestyle="--",
                **lw_kw(n, mk),
            )
            got = True
    if got:
        ax.set_title("验证准确率与序回归误差（MAE / RMSE）", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Epoch")
        if xy_acc:
            ax.set_ylabel("准确率", color="tab:blue")
            ax.tick_params(axis="y", labelcolor="tab:blue")
            ax_err.set_ylabel("MAE / RMSE", color="0.25")
            ax_err.tick_params(axis="y", labelcolor="0.25")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_err.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=8, framealpha=0.92, edgecolor="0.85")
        else:
            ax.set_ylabel("MAE / RMSE")
            ax.legend(loc="best", fontsize=8, framealpha=0.92)
        ax.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)
    else:
        ax.text(0.5, 0.5, "无 Acc / MAE / RMSE", ha="center", va="center")
        ax.set_axis_off()

    # ---- 4: R2 + LR（学习率：阶梯线、无大标记，避免盖住纵轴）----
    ax = axes[1, 1]
    xy_r2 = get_xy("Metrics/R2")
    if xy_r2 is None:
        xy_r2 = get_xy("R2/Val")
    has_r2 = xy_r2 is not None
    if has_r2 and xy_r2:
        xs, ys = xy_r2
        n = len(xs)
        ax.plot(xs, ys, label="验证 R2", color="tab:green", **lw_kw(n, "o"))
        if annotate:
            annotate_line_sparse(ax, xs, ys, color="tab:green", max_labels=12)
        ax.axhline(y=0.0, color="gray", linestyle=":", alpha=0.55, linewidth=1)
        ax.set_ylabel("R2", color="tab:green")
        ax.tick_params(axis="y", labelcolor="tab:green")

    ax.set_xlabel("Epoch")
    ax.set_title("验证 R2 与学习率", fontsize=12, fontweight="bold", pad=8)
    ax.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)

    xy_lr = get_xy("LR")
    if xy_lr:
        xs, ys = xy_lr
        ax_lr = ax.twinx()
        # 分段常数学习率：阶梯线比折线+log 大方块更清晰
        ax_lr.plot(
            xs,
            ys,
            color="tab:purple",
            linewidth=2.2,
            drawstyle="steps-post",
            alpha=0.95,
            label="学习率",
        )
        ax_lr.set_ylabel("Learning Rate", color="tab:purple")
        ax_lr.tick_params(axis="y", labelcolor="tab:purple")
        ax_lr.set_yscale("log")
        lines1, lab1 = ax.get_legend_handles_labels()
        lines2, lab2 = ax_lr.get_legend_handles_labels()
        ax.legend(
            lines1 + lines2,
            lab1 + lab2,
            loc="upper right",
            fontsize=9,
            framealpha=0.92,
            edgecolor="0.85",
        )
    elif has_r2:
        ax.legend(loc="upper right", fontsize=9, framealpha=0.92)
    else:
        ax.text(0.5, 0.5, "无 R2 / LR", ha="center", va="center", transform=ax.transAxes)

    fig.savefig(output_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="可视化第三阶段训练指标（TensorBoard）")
    parser.add_argument(
        "--log_dir",
        type=str,
        default="./logs_transfer",
        help="阶段三 log_dir（含 tensorboard/，与 stage3_config.yaml 中 log.log_dir 一致）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="stage3_metrics_overview.png",
        help="输出 PNG 路径",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="K 折时指定折号 1..K（默认自动：单次用根目录；多折用第一折）",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="仅打印 tensorboard 目录与标量标签后退出",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="在曲线上稀疏标注数值（约每曲线 12 个点；默认关闭以保清晰）",
    )
    args = parser.parse_args()

    if args.inspect:
        print(inspect_log_dir(args.log_dir))
        return

    run_dir, msg = resolve_tensorboard_run_dir(args.log_dir, args.fold)
    print(msg)
    if run_dir is None:
        print("[错误] 无法解析 TensorBoard 数据。", file=sys.stderr)
        sys.exit(1)

    try:
        data = load_tb_scalars(run_dir)
    except Exception as e:
        print(f"[错误] 读取 TensorBoard 失败: {e}", file=sys.stderr)
        sys.exit(1)

    if not data:
        print("[错误] 未读到任何标量。", file=sys.stderr)
        sys.exit(1)

    rel = os.path.relpath(run_dir, args.log_dir)
    suffix = f"（{rel}）" if rel != "." else ""

    # 简要统计
    if "Loss/Val" in data:
        _, vals = data["Loss/Val"]
        if vals:
            i = int(np.argmin(vals))
            print(f"  验证损失最低: {vals[i]:.6f} @ epoch ≈ {i + 1}")
    if "Metrics/QWK" in data:
        _, vals = data["Metrics/QWK"]
        if vals:
            i = int(np.argmax(vals))
            print(f"  QWK 最高: {vals[i]:.6f} @ epoch ≈ {i + 1}")

    plot_stage3(data, suffix, args.output, annotate=args.annotate)
    print(f"[完成] 阶段三可视化已保存: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
