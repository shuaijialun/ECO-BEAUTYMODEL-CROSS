import argparse
import os
from typing import List

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "从若干单指标 checkpoint 中抽取对应的 metric head，"
            "合并到一个新的 pretrain_all_metrics_best.pth，"
            "在不改动 backbone 和其它指标 head 的前提下更新指定指标。"
        )
    )
    parser.add_argument(
        "--base",
        type=str,
        default=os.path.join("checkpoints", "pretrain_all_metrics_best.pth"),
        help="作为基础的多指标 checkpoint（原始 pretrain_all_metrics_best.pth）",
    )
    parser.add_argument(
        "--metrics",
        type=str,
        required=True,
        help=(
            "需要更新的指标英文名，逗号分隔，"
            "例如: green_view_ratio,rms_contrast"
        ),
    )
    parser.add_argument(
        "--checkpoints_dir",
        type=str,
        default="checkpoints",
        help="各单指标 checkpoint 所在目录（默认 checkpoints）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join("checkpoints", "pretrain_all_metrics_merged.pth"),
        help="合并后的输出文件路径（默认 checkpoints/pretrain_all_metrics_merged.pth）",
    )
    return parser.parse_args()


def _load_checkpoint(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"找不到 checkpoint: {path}")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "model_state_dict" not in ckpt:
        raise KeyError(f"{path} 中没有 'model_state_dict'，无法用于合并。")
    return ckpt


def merge_metrics(
    base_path: str,
    metrics: List[str],
    checkpoints_dir: str,
    output_path: str,
):
    print(f"加载基础多指标模型: {base_path}")
    base_ckpt = _load_checkpoint(base_path)
    base_state = base_ckpt["model_state_dict"]

    metric_columns = base_ckpt.get("metric_columns")
    if not metric_columns:
        raise KeyError(
            f"{base_path} 中没有 'metric_columns' 信息，"
            "无法确定各指标在 metric_heads 中的索引。"
        )

    name_to_idx = {name: i for i, name in enumerate(metric_columns)}

    updated = []

    for metric_name in metrics:
        metric_name = metric_name.strip()
        if not metric_name:
            continue

        if metric_name not in name_to_idx:
            raise ValueError(
                f"指标名 '{metric_name}' 不在基础模型的 metric_columns 中，"
                f"可选值为: {metric_columns}"
            )

        idx = name_to_idx[metric_name]
        single_ckpt_path = os.path.join(
            checkpoints_dir, f"pretrain_{metric_name}_best.pth"
        )
        print(
            f"\n===> 更新指标 '{metric_name}' (index={idx}) "
            f"使用: {single_ckpt_path}"
        )

        single_ckpt = _load_checkpoint(single_ckpt_path)
        single_state = single_ckpt["model_state_dict"]

        prefix = f"metric_heads.{idx}."
        found = False
        for k, v in single_state.items():
            if k.startswith(prefix):
                base_state[k] = v
                found = True
        if not found:
            raise RuntimeError(
                f"在 {single_ckpt_path} 中未找到前缀为 '{prefix}' 的参数，"
                "请确认模型结构是否一致。"
            )

        updated.append(metric_name)
        print(f"  已将 '{metric_name}' 对应的 metric_heads 权重合并到基础模型。")

    if not updated:
        raise RuntimeError("没有成功更新任何指标，请检查 --metrics 参数。")

    # 构建新的 checkpoint（保留原有其它字段）
    new_ckpt = dict(base_ckpt)
    new_ckpt["model_state_dict"] = base_state
    # 记录一下这次更新了哪些指标，便于后续排查
    new_ckpt["merged_metrics"] = updated

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    torch.save(new_ckpt, output_path)

    print("\n✅ 合并完成")
    print(f"  基础模型       : {os.path.abspath(base_path)}")
    print(f"  更新的指标列表 : {updated}")
    print(f"  输出文件       : {os.path.abspath(output_path)}")


def main():
    args = parse_args()
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    if not metrics:
        raise ValueError("至少需要提供一个指标名给 --metrics。")

    merge_metrics(
        base_path=args.base,
        metrics=metrics,
        checkpoints_dir=args.checkpoints_dir,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()

