"""
阶段三：五折集成 SHAP（全局统计）—— 11 个概念/指标对「期望分数(1~5)」的贡献度。

你要的解释目标：
- 输出为一个标量：期望分数 E[score] = Σ_c p(c) * score_c，其中 score_c=label_offset + c。
- 做全局统计：summary bar + beeswarm（dot）

解释对象（特征）：
- 11 维概念向量 concepts（由 backbone + 11 个 metric_heads 输出拼接得到）
- 解释的是 concepts -> 分类头(含 concept_bn + beauty_classifier) -> softmax -> E[score]

说明：
- 这是“概念层解释”，不是“像素层热力图”。
- SHAP 计算成本与 `--background`、`--num_explain`、`--nsamples` 成正比；先用小值跑通。

用法示例：
  python stage3/Shap_stage3_ensemble.py --config stage3/stage3_config.yaml
  python stage3/Shap_stage3_ensemble.py --config stage3/stage3_config.yaml --background 200 --num_explain 300 --nsamples 200
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# 允许从 stage3/ 目录直接运行
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap

from stage3.config_stage3 import load_stage3_cfg
from stage3.data_stage3 import build_transform, filter_valid_image_label_rows, read_csv_multi_encoding
from stage3.model_stage3 import Stage3ConceptBottleneckModel


def _resolve_fold_ckpts(ckpt_dir: str, folds: int) -> List[str]:
    return [os.path.join(ckpt_dir, f"stage3_cbm_fold{k}_best.pth") for k in range(1, folds + 1)]


def _load_models(cfg, ckpt_paths: Sequence[str], device: torch.device) -> List[Stage3ConceptBottleneckModel]:
    models: List[Stage3ConceptBottleneckModel] = []
    for pth in ckpt_paths:
        if not os.path.isfile(pth):
            raise FileNotFoundError(f"未找到权重: {pth}")
        m = Stage3ConceptBottleneckModel(
            backbone_name=cfg.backbone,
            pretrained=False,
            num_metrics=int(cfg.num_metrics),
            num_beauty_classes=int(cfg.num_classes),
            beauty_hidden_dim=int(cfg.beauty_hidden_dim),
            beauty_dropout=float(cfg.beauty_dropout),
        ).to(device)
        ckpt = torch.load(pth, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        m.load_state_dict(state, strict=True)
        m.eval()
        models.append(m)
    return models


def _configure_plot_fonts() -> None:
    # 与可视化脚本一致：Windows 下优先微软雅黑/黑体，避免中文乱码
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Microsoft YaHei UI", "sans-serif"]


def _expected_score_from_probs(probs: torch.Tensor, label_offset: int) -> torch.Tensor:
    """
    probs: [B,C]
    返回: [B] 的期望分数（1~5）
    """
    c = probs.shape[1]
    scores = (torch.arange(c, device=probs.device, dtype=probs.dtype) + float(label_offset)).view(1, -1)  # [1,C]
    return (probs * scores).sum(dim=1)  # [B]


@torch.no_grad()
def extract_concepts_from_images(
    model_ref: Stage3ConceptBottleneckModel,
    tfm,
    image_paths: Sequence[str],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """
    使用参考模型的 backbone+metric_heads 提取 raw concepts（未过 BN）。
    返回 shape=[N, 11]
    """
    out: List[np.ndarray] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(image_paths), bs):
        chunk = image_paths[start : start + bs]
        imgs: List[torch.Tensor] = []
        for p in chunk:
            img = Image.open(p).convert("RGB")
            imgs.append(tfm(img))
        x = torch.stack(imgs, dim=0).to(device)
        feat = model_ref.backbone(x)
        parts = [h(feat) for h in model_ref.metric_heads]
        concepts = torch.cat(parts, dim=1)  # [B,11]
        out.append(concepts.detach().cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, int(model_ref.num_metrics)), dtype=np.float32)


def _class_names(cfg) -> List[str]:
    if cfg.class_names is not None and len(cfg.class_names) == int(cfg.num_classes):
        return [str(x) for x in cfg.class_names]
    return [f"class_{i}" for i in range(int(cfg.num_classes))]


def main() -> None:
    ap = argparse.ArgumentParser(description="阶段三五折集成 SHAP（概念层，全局统计）")
    ap.add_argument(
        "--config",
        type=str,
        default=os.path.join("stage3", "stage3_config.yaml"),
        help="阶段三配置 YAML",
    )
    ap.add_argument(
        "--ckpt_dir",
        type=str,
        default="./checkpoints_transfer",
        help="权重目录（默认 ./checkpoints_transfer）",
    )
    ap.add_argument("--folds", type=int, default=5, help="折数（默认 5）")
    ap.add_argument("--device", type=str, default="", help="cuda/cpu（默认自动）")
    ap.add_argument(
        "--out_dir",
        type=str,
        default="./logs_transfer/shap_stage3_concepts",
        help="输出目录（默认 ./logs_transfer/shap_stage3_concepts）",
    )
    ap.add_argument("--background", type=int, default=200, help="SHAP 背景样本数（默认 200）")
    ap.add_argument("--num_explain", type=int, default=300, help="用于计算 SHAP 的样本数（默认 300）")
    ap.add_argument("--nsamples", type=int, default=200, help="Kernel SHAP 每样本评估次数（默认 200）")
    ap.add_argument("--batch_size", type=int, default=64, help="提取 concepts 的 batch size（默认 64）")
    args = ap.parse_args()

    cfg = load_stage3_cfg(args.config)
    metric_names = list(cfg.metric_cols)
    device_str = args.device.strip() or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    ckpts = _resolve_fold_ckpts(args.ckpt_dir, int(args.folds))
    models = _load_models(cfg, ckpts, device=device)
    tfm = build_transform(is_train=False, use_color_jitter=False)

    os.makedirs(args.out_dir, exist_ok=True)
    _configure_plot_fonts()

    # 1) 读取数据集并抽样图片，用于提取 concepts
    # 优先使用 cfg.csv_path（全集）；若不存在则合并 train/val
    if cfg.csv_path and os.path.isfile(cfg.csv_path):
        df = read_csv_multi_encoding(cfg.csv_path)
    else:
        d1 = read_csv_multi_encoding(cfg.train_csv)
        d2 = read_csv_multi_encoding(cfg.val_csv)
        df = pd.concat([d1, d2], axis=0).reset_index(drop=True)

    df = filter_valid_image_label_rows(
        df,
        images_dir=cfg.images_dir,
        path_col=cfg.image_path_col,
        label_col=cfg.label_col,
        num_classes=int(cfg.num_classes),
        label_offset=int(cfg.label_offset),
        dropna_label=bool(cfg.split_dropna_label),
        drop_missing_images=bool(cfg.drop_missing_images),
    )
    paths = df["_stage3_abs_path"].tolist()
    if not paths:
        raise SystemExit("[错误] 数据集无有效图片路径。")

    n_bg = max(10, int(args.background))
    n_explain = max(10, int(args.num_explain))
    n_total = min(len(paths), max(n_bg, n_explain))
    paths = paths[:n_total]

    print(f"[Stage3 SHAP] device={device_str} | folds={len(models)} | n_total={len(paths)} (bg={n_bg}, explain={n_explain})")

    # 2) 提取 raw concepts（11维）：使用 fold1 模型的 backbone+metric_heads（这些在阶段三是冻结的）
    model_ref = models[0]
    concepts = extract_concepts_from_images(model_ref, tfm, paths, device, batch_size=int(args.batch_size))  # [N,11]

    if concepts.shape[0] < max(n_bg, n_explain):
        raise SystemExit(f"[错误] concepts 样本不足: {concepts.shape[0]}")

    background = shap.sample(concepts, n_bg, random_state=42)
    X_explain = concepts[:n_explain]

    label_offset = int(cfg.label_offset)

    # 3) 定义集成预测函数：输入 concepts numpy -> 输出期望分数 numpy shape=[B]
    def ensemble_predict_expected_score(x_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(x_np, dtype=np.float32)).to(device)
        if x.ndim == 1:
            x = x.view(1, -1)
        # 每折：z = concept_bn(concepts) -> beauty_classifier -> probs -> E[score]
        es_list = []
        for m in models:
            z = m.concept_bn(x)
            logits = m.beauty_classifier(z)
            probs = F.softmax(logits, dim=1)
            es = _expected_score_from_probs(probs, label_offset)  # [B]
            es_list.append(es)
        es_mean = torch.stack(es_list, dim=0).mean(dim=0)  # [B]
        return es_mean.detach().cpu().numpy()

    # 4) Kernel SHAP（11维特征 -> 标量），并画 summary 图
    print(f"[Stage3 SHAP] 构建 KernelExplainer（nsamples={int(args.nsamples)}）...")
    explainer = shap.KernelExplainer(ensemble_predict_expected_score, background)

    print("[Stage3 SHAP] 计算 SHAP values...")
    shap_values = explainer.shap_values(X_explain, nsamples=int(args.nsamples))
    # shap_values: [N,11]（标量输出）

    # ---- summary bar ----
    bar_path = os.path.join(args.out_dir, "shap_concepts_summary_bar.png")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_explain,
        feature_names=metric_names,
        plot_type="bar",
        show=False,
    )
    plt.title("阶段三（五折集成）：11指标对期望分数(1~5)的全局贡献（bar）", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=220, bbox_inches="tight")
    plt.close()

    # ---- beeswarm (dot) ----
    dot_path = os.path.join(args.out_dir, "shap_concepts_beeswarm.png")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_explain,
        feature_names=metric_names,
        plot_type="dot",
        show=False,
    )
    plt.title("阶段三（五折集成）：11指标对期望分数(1~5)的全局贡献（beeswarm）", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(dot_path, dpi=220, bbox_inches="tight")
    plt.close()

    print(f"[完成] 已输出：\n  - {os.path.abspath(bar_path)}\n  - {os.path.abspath(dot_path)}")


if __name__ == "__main__":
    main()