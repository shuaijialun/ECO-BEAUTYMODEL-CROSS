"""
Stage3 ordinal CBM SHAP analysis at the concept-bottleneck layer.

Explanation target:
  expected_score = label_offset + sum(sigmoid(rank_logits))

Explanation features:
  The 11 concept/bottleneck metrics produced by the frozen Stage2
  backbone + metric heads.

Outputs:
  - shap_ordinal_summary_bar.png
  - shap_ordinal_beeswarm.png
  - shap_ordinal_importance.csv

Example:
  python "stage3_Ordinal Classification/Shap_ordinal_concepts.py"
  python "stage3_Ordinal Classification/Shap_ordinal_concepts.py" --background 100 --num_explain 200 --nsamples 200
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image


THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config_ordinal import load_ordinal_stage3_cfg  # noqa: E402
from dataset_ordinal import build_transform, load_ordinal_dataframe  # noqa: E402
from model_ordinal import Stage3OrdinalCBM  # noqa: E402
from unit_ordinal import load_checkpoint  # noqa: E402


DEFAULT_METRIC_NAMES = [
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ordinal Stage3 concept-level SHAP analysis")
    parser.add_argument("--config", type=str, default=str(THIS_DIR / "stage3_ordinal_config.yaml"))
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--out_dir", type=str, default="")
    parser.add_argument(
        "--split",
        type=str,
        default="all",
        choices=("train", "val", "test", "all"),
        help="Which labeled split to sample for SHAP.",
    )
    parser.add_argument("--background", type=int, default=100)
    parser.add_argument("--num_explain", type=int, default=200)
    parser.add_argument("--nsamples", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str((ROOT_DIR / p).resolve())


def configure_plot_fonts() -> None:
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial",
        "DejaVu Sans",
        "sans-serif",
    ]


def metric_names_for_count(n: int) -> List[str]:
    if n == len(DEFAULT_METRIC_NAMES):
        return list(DEFAULT_METRIC_NAMES)
    return [f"concept_{i}" for i in range(int(n))]


def load_model(cfg, ckpt_path: str, device: torch.device) -> Stage3OrdinalCBM:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Ordinal checkpoint not found: {ckpt_path}")
    model = Stage3OrdinalCBM(
        backbone_name=cfg.backbone,
        pretrained=False,
        num_metrics=cfg.num_metrics,
        num_classes=cfg.num_classes,
        ordinal_hidden_dim=cfg.ordinal_hidden_dim,
        ordinal_dropout=cfg.ordinal_dropout,
    ).to(device)
    load_checkpoint(ckpt_path, model=model, device=device)
    model.eval()
    return model


def load_paths(cfg, split: str) -> List[str]:
    csv_map = {
        "train": [cfg.train_csv],
        "val": [cfg.val_csv],
        "test": [cfg.test_csv],
        "all": [cfg.train_csv, cfg.val_csv, cfg.test_csv],
    }
    frames: list[pd.DataFrame] = []
    for csv_path in csv_map[split]:
        df = load_ordinal_dataframe(
            resolve_path(csv_path),
            image_path_col=cfg.image_path_col,
            label_col=cfg.label_col,
            label_offset=cfg.label_offset,
            num_classes=cfg.num_classes,
            images_dir=cfg.images_dir,
            drop_missing_images=cfg.drop_missing_images,
            encoding=cfg.input_encoding.strip() or None,
        )
        frames.append(df)
    merged = pd.concat(frames, axis=0).reset_index(drop=True)
    return merged["_abs_image_path"].tolist()


@torch.no_grad()
def extract_concepts(
    model: Stage3OrdinalCBM,
    image_paths: Sequence[str],
    tfm,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    bs = max(1, int(batch_size))
    for start in range(0, len(image_paths), bs):
        chunk = image_paths[start : start + bs]
        tensors: list[torch.Tensor] = []
        for path in chunk:
            image = Image.open(path).convert("RGB")
            tensors.append(tfm(image))
        if not tensors:
            continue
        x = torch.stack(tensors, dim=0).to(device)
        concepts = model.extract_concepts(x)
        outputs.append(concepts.detach().cpu().numpy())
    if not outputs:
        return np.zeros((0, int(model.num_metrics)), dtype=np.float32)
    return np.concatenate(outputs, axis=0).astype(np.float32, copy=False)


def main() -> None:
    args = parse_args()
    try:
        import shap
    except ImportError as exc:
        raise SystemExit("Missing dependency: shap. Please install it with: pip install shap") from exc

    cfg = load_ordinal_stage3_cfg(args.config)
    device_str = args.device.strip() or (cfg.device if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    ckpt_path = args.ckpt.strip() or os.path.join(resolve_path(cfg.save_dir), "stage3_ordinal_best.pth")
    out_dir = args.out_dir.strip() or os.path.join(resolve_path(cfg.log_dir), "shap_ordinal_concepts")
    os.makedirs(out_dir, exist_ok=True)
    configure_plot_fonts()

    model = load_model(cfg, ckpt_path, device=device)
    tfm = build_transform(is_train=False, use_color_jitter=False)
    paths = load_paths(cfg, args.split)
    if not paths:
        raise RuntimeError("No valid image paths found for SHAP.")

    rng = np.random.RandomState(int(args.seed))
    max_needed = min(len(paths), max(int(args.background), int(args.num_explain)))
    sample_idx = rng.choice(len(paths), size=max_needed, replace=False)
    sample_paths = [paths[int(i)] for i in sample_idx]

    print(
        f"[Ordinal SHAP] device={device_str} | split={args.split} | "
        f"paths={len(paths)} | sampled={len(sample_paths)}"
    )
    concepts = extract_concepts(
        model,
        sample_paths,
        tfm,
        device=device,
        batch_size=int(args.batch_size),
    )
    if concepts.shape[0] < 2:
        raise RuntimeError("Not enough concept samples for SHAP.")

    n_background = min(int(args.background), concepts.shape[0])
    n_explain = min(int(args.num_explain), concepts.shape[0])
    background = shap.sample(concepts, n_background, random_state=int(args.seed))
    x_explain = concepts[:n_explain]
    feature_names = metric_names_for_count(concepts.shape[1])

    def predict_expected_score(concepts_np: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(concepts_np, dtype=np.float32)).to(device)
        if x.ndim == 1:
            x = x.view(1, -1)
        with torch.no_grad():
            z = model.concept_bn(x)
            logits = model.ordinal_head(z)
            expected = torch.sigmoid(logits).sum(dim=1) + float(cfg.label_offset)
        return expected.detach().cpu().numpy()

    print(
        f"[Ordinal SHAP] KernelExplainer background={n_background}, "
        f"num_explain={n_explain}, nsamples={int(args.nsamples)}"
    )
    explainer = shap.KernelExplainer(predict_expected_score, background)
    shap_values = explainer.shap_values(x_explain, nsamples=int(args.nsamples))
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=np.float32)

    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = pd.DataFrame(
        {
            "metric": feature_names,
            "mean_abs_shap": mean_abs,
            "mean_concept_value": x_explain.mean(axis=0),
            "std_concept_value": x_explain.std(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance_csv = os.path.join(out_dir, "shap_ordinal_importance.csv")
    importance.to_csv(importance_csv, index=False, encoding="utf-8-sig")

    bar_path = os.path.join(out_dir, "shap_ordinal_summary_bar.png")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        x_explain,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
    )
    plt.title("Ordinal Stage3 CBM: concept importance for expected score")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=220, bbox_inches="tight")
    plt.close()

    beeswarm_path = os.path.join(out_dir, "shap_ordinal_beeswarm.png")
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        x_explain,
        feature_names=feature_names,
        plot_type="dot",
        show=False,
    )
    plt.title("Ordinal Stage3 CBM: concept SHAP beeswarm")
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=220, bbox_inches="tight")
    plt.close()

    print("[Ordinal SHAP] done")
    print(f"  - {os.path.abspath(importance_csv)}")
    print(f"  - {os.path.abspath(bar_path)}")
    print(f"  - {os.path.abspath(beeswarm_path)}")


if __name__ == "__main__":
    main()
