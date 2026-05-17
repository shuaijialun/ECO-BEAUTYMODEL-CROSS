"""
ViT Transformer Interpretability 可视化脚本：Attention Rollout / Grad-Rollout。

适用场景：
- ViT 上 Grad-CAM 易出现点状伪影时，可用注意力可视化做对照解释。
- 本脚本默认做“Attention Rollout”（Abnar & Zuidema）：逐层累乘注意力并取 CLS->Patch 权重。

特点：
- rollout：不依赖反向传播（更稳，且不会受梯度碎裂影响），但对“目标 head”不敏感
- grad_rollout：像 Grad-CAM 一样由“head 目标”驱动（需要 backward），可解释更“任务相关”
- 输出为 14x14 patch 热力图（ViT-Base/16, 224输入）上采样到 224x224

支持加载的模型类型：
- contrast：models_contrast/model_stage3_contrast.py 的 Stage3BackboneContrastModel（分类头）
- stage3：stage3/model_stage3.py 的 Stage3ConceptBottleneckModel（概念瓶颈；仍可用其 backbone 的注意力）
- stage2：stage2/run_joint.py 使用的 stage1.model.LandscapeModel（联合阶段的 backbone + metric_heads）
- stage1：stage1/train_pretrain2.py 使用的 stage1.model.LandscapeModel（阶段一预训练指标头；任一 pretrain_*_best.pth 都可）

用法示例：
  python transformer_interpretability_vit.py --model_type contrast --ckpt checkpoints_contrast/contrast_fold1_best.pth --image path/to.jpg
  python transformer_interpretability_vit.py --model_type stage3 --ckpt checkpoints_transfer/stage3_cbm_best.pth --image path/to.jpg
  python transformer_interpretability_vit.py --model_type stage2 --ckpt checkpoints/joint_best.pth --image path/to.jpg
  python transformer_interpretability_vit.py --model_type stage1 --ckpt checkpoints/pretrain_sky_openness_best.pth --image path/to.jpg
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

# 允许从项目根目录外直接运行
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from stage3.data_stage3 import build_transform


def _default_device(cfg_device: str) -> str:
    return cfg_device if torch.cuda.is_available() else "cpu"


def _configure_matplotlib_fonts() -> None:
    """尽量确保中文标题/标签不变方框（Windows 优先注册系统字体）。"""
    plt.rcParams["axes.unicode_minus"] = False

    # 优先尝试 Windows 系统字体文件（避免环境里找不到 family）
    windir = os.environ.get("WINDIR", r"C:\Windows")
    for fname in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc", "msjhl.ttc"):
        fpath = os.path.join(windir, "Fonts", fname)
        if not os.path.isfile(fpath):
            continue
        try:
            font_manager.fontManager.addfont(fpath)
            fam = font_manager.FontProperties(fname=fpath).get_name()
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [fam, "SimHei", "Microsoft YaHei", "DejaVu Sans", "sans-serif"]
            return
        except Exception:
            continue

    # 其他平台或无法 addfont 时的回退
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Noto Sans CJK SC",
        "DejaVu Sans",
        "sans-serif",
    ]


def _load_model(model_type: str, ckpt_path: str, device: torch.device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"未找到权重文件: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)

    if model_type == "contrast":
        from models_contrast.model_stage3_contrast import Stage3BackboneContrastModel
        from stage3.config_stage3 import load_stage3_cfg

        cfg = load_stage3_cfg(os.path.join("stage3", "stage3_config.yaml"))
        model = Stage3BackboneContrastModel(
            backbone_name=cfg.backbone,
            pretrained=False,
            num_beauty_classes=int(cfg.num_classes),
            beauty_hidden_dim=256,
            beauty_dropout=0.1,
        ).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()
        backbone = model.backbone
        return model, backbone, str(cfg.backbone), "logits"

    if model_type == "stage3":
        from stage3.model_stage3 import Stage3ConceptBottleneckModel
        from stage3.config_stage3 import load_stage3_cfg

        cfg = load_stage3_cfg(os.path.join("stage3", "stage3_config.yaml"))
        model = Stage3ConceptBottleneckModel(
            backbone_name=cfg.backbone,
            pretrained=False,
            num_metrics=int(cfg.num_metrics),
            num_beauty_classes=int(cfg.num_classes),
            beauty_hidden_dim=int(cfg.beauty_hidden_dim),
            beauty_dropout=float(cfg.beauty_dropout),
        ).to(device)
        model.load_state_dict(state, strict=True)
        model.eval()
        backbone = model.backbone
        return model, backbone, str(cfg.backbone), "logits"

    if model_type == "stage2":
        # Stage2 使用 LandscapeModel（backbone + metric_heads），这里仅需要 backbone 的注意力
        from stage1.model import LandscapeModel
        from stage2.config_stage2 import load_stage2_cfg

        cfg2 = load_stage2_cfg(os.path.join("stage2", "stage2_config.yaml"))
        model = LandscapeModel(
            backbone_name=cfg2.backbone,
            pretrained=False,
            num_metrics=11,
        ).to(device)
        model.load_state_dict(state, strict=False)
        model.eval()
        backbone = model.backbone
        return model, backbone, str(cfg2.backbone), "landscape"

    if model_type == "stage1":
        # Stage1 使用 LandscapeModel 训练单指标 head，但 checkpoint 里同样包含 backbone 权重
        from stage1.model import LandscapeModel

        # 这里 num_metrics 取 11（stage1_config.yaml 的 metrics_11），只影响 metric_heads 形状；
        # 我们仅用 backbone 注意力，所以 strict=False 即可适配单指标/合并权重两种 checkpoint。
        model = LandscapeModel(
            backbone_name="vit_base_patch16_224",
            pretrained=False,
            num_metrics=11,
        ).to(device)
        model.load_state_dict(state, strict=False)
        model.eval()
        backbone = model.backbone
        return model, backbone, "vit_base_patch16_224", "landscape"

    raise ValueError(f"--model_type 不支持: {model_type!r}，可选: contrast/stage3/stage2/stage1")


def _patch_timm_attention_to_store_attn(backbone, *, store_grad: bool) -> None:
    """
    给 timm ViT 的每个 block.attn 打补丁：在 forward 时保存 self.last_attn。
    由于 timm 默认 Attention.forward 不返回 attn，我们在此按参数重写一份 forward。
    """
    if not hasattr(backbone, "blocks"):
        raise ValueError("backbone 不包含 blocks，疑似不是 timm ViT。")

    for blk in backbone.blocks:
        attn = blk.attn
        if getattr(attn, "_store_attn_patched", False):
            continue

        # timm Attention 常见属性：qkv, num_heads, head_dim, scale, attn_drop, proj, proj_drop
        def _forward_with_store(x, _attn_module=attn, **_kwargs):
            B, N, C = x.shape
            qkv = _attn_module.qkv(x).reshape(B, N, 3, _attn_module.num_heads, C // _attn_module.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # 3, B, heads, N, head_dim
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn_scores = (q @ k.transpose(-2, -1)) * _attn_module.scale  # [B,heads,N,N]
            attn_probs = attn_scores.softmax(dim=-1)
            if store_grad:
                attn_probs.retain_grad()
                _attn_module.last_attn = attn_probs
            else:
                _attn_module.last_attn = attn_probs.detach()
            attn_probs = _attn_module.attn_drop(attn_probs)
            x_out = (attn_probs @ v).transpose(1, 2).reshape(B, N, C)
            x_out = _attn_module.proj(x_out)
            x_out = _attn_module.proj_drop(x_out)
            return x_out

        attn.forward = _forward_with_store  # type: ignore[assignment]
        attn._store_attn_patched = True  # type: ignore[attr-defined]


def attention_rollout(attn_list: List[torch.Tensor], discard_ratio: float = 0.0) -> torch.Tensor:
    """
    attn_list: list of [B, heads, N, N] attention matrices (softmaxed).
    return: [B, N, N] joint attention.
    """
    if not attn_list:
        raise ValueError("attn_list 为空，无法 rollout。")

    B, heads, N, _ = attn_list[0].shape
    device = attn_list[0].device
    joint = torch.eye(N, device=device).unsqueeze(0).repeat(B, 1, 1)

    for attn in attn_list:
        a = attn.mean(dim=1)  # [B,N,N]
        if discard_ratio > 0:
            # 可选：丢弃低注意力边（不丢 CLS）
            flat = a.view(B, -1)
            _, idx = torch.topk(flat, k=int(flat.size(1) * (1 - discard_ratio)), dim=1)
            mask = torch.zeros_like(flat)
            mask.scatter_(1, idx, 1.0)
            a = (flat * mask).view(B, N, N)
        a = a + torch.eye(N, device=device).unsqueeze(0)
        a = a / a.sum(dim=-1, keepdim=True)
        joint = a @ joint

    return joint


def grad_attention_rollout(attn_list: List[torch.Tensor], discard_ratio: float = 0.0) -> torch.Tensor:
    """
    Grad-Rollout：对每层 attn 用其梯度加权（Chefer et al. 思路的简化版）。
    attn_list: list of [B, heads, N, N]，且每个 tensor 需有 .grad
    return: [B, N, N] joint attention
    """
    if not attn_list:
        raise ValueError("attn_list 为空，无法 rollout。")

    B, heads, N, _ = attn_list[0].shape
    device = attn_list[0].device
    joint = torch.eye(N, device=device).unsqueeze(0).repeat(B, 1, 1)

    for attn in attn_list:
        if attn.grad is None:
            raise RuntimeError("Grad-Rollout 需要 attn_probs.grad，但当前为 None。请使用 --method grad_rollout。")
        grad = attn.grad  # [B,heads,N,N]
        # 只保留正贡献
        cam = (grad * attn).clamp(min=0.0).mean(dim=1)  # [B,N,N]
        if discard_ratio > 0:
            flat = cam.view(B, -1)
            _, idx = torch.topk(flat, k=int(flat.size(1) * (1 - discard_ratio)), dim=1)
            mask = torch.zeros_like(flat)
            mask.scatter_(1, idx, 1.0)
            cam = (flat * mask).view(B, N, N)
        cam = cam + torch.eye(N, device=device).unsqueeze(0)
        cam = cam / cam.sum(dim=-1, keepdim=True)
        joint = cam @ joint

    return joint


def _to_heatmap(mask_2d: np.ndarray, out_size: int = 224) -> np.ndarray:
    """mask_2d: [h,w] -> upsample to [out_size,out_size] and normalize to 0..1"""
    import torch.nn.functional as F

    t = torch.from_numpy(mask_2d.astype(np.float32)).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(out_size, out_size), mode="bilinear", align_corners=False)
    m = up.squeeze().numpy()
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m


def _overlay(img_rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """img_rgb: [H,W,3] 0..1, heat: [H,W] 0..1"""
    cmap = plt.get_cmap("jet")
    heat_rgb = cmap(heat)[..., :3]
    out = (1 - alpha) * img_rgb + alpha * heat_rgb
    out = np.clip(out, 0.0, 1.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="ViT Transformer Interpretability（Attention Rollout）")
    ap.add_argument("--model_type", type=str, default="contrast", choices=["contrast", "stage3", "stage2", "stage1"])
    ap.add_argument("--ckpt", type=str, required=True, help="权重路径（contrast/stage3 对应的 best.pth）")
    ap.add_argument("--image", type=str, required=True, help="输入图片路径")
    ap.add_argument("--device", type=str, default="cuda", help="cuda/cpu（默认 cuda，自动回退）")
    ap.add_argument("--out_dir", type=str, default="./transformer_interpretability", help="输出目录")
    ap.add_argument(
        "--method",
        type=str,
        default="rollout",
        choices=["rollout", "grad_rollout"],
        help="rollout：无梯度；grad_rollout：由 head 目标驱动（更像 gradcam）",
    )
    ap.add_argument("--discard_ratio", type=float, default=0.0, help="丢弃低注意力比例（0=不丢）")
    ap.add_argument("--alpha", type=float, default=0.45, help="叠加透明度")
    ap.add_argument(
        "--target_task",
        type=str,
        default="metric_single",
        choices=["metric_single", "metrics", "joint", "scoring"],
        help="当 model_type=stage1/stage2 时，用 LandscapeModel 的哪个 task 作为解释目标",
    )
    ap.add_argument("--metric_idx", type=int, default=0, help="当 target_task=metric_single 时的指标索引")
    ap.add_argument("--target_class", type=int, default=None, help="当输出为 logits（contrast/stage3）时，指定解释哪个类别（默认=argmax）")
    ap.add_argument(
        "--debug",
        action="store_true",
        help="打印调试信息（目标值、attn/grad 统计），用于排查热力图为何相似",
    )
    args = ap.parse_args()

    device_str = args.device if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    os.makedirs(args.out_dir, exist_ok=True)

    _configure_matplotlib_fonts()

    model, backbone, backbone_name, out_kind = _load_model(args.model_type, args.ckpt, device)
    need_grad = args.method == "grad_rollout"
    _patch_timm_attention_to_store_attn(backbone, store_grad=need_grad)

    # 预处理：与 stage3 一致（Resize224 + Normalize）
    tfm = build_transform(is_train=False, use_color_jitter=False)
    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    # 前向：触发 attention 保存；grad_rollout 还需要 head 目标 backward
    if need_grad:
        model.zero_grad(set_to_none=True)
        # 关键：不能在 inference_mode 下做 backward，否则梯度永远是 None
        with torch.enable_grad():
            x_req = x.detach()
            if out_kind == "logits":
                logits = model(x_req)  # [1,C]
                if args.target_class is None:
                    cls = int(logits.argmax(dim=1).item())
                else:
                    cls = int(args.target_class)
                target = logits[:, cls].sum()
                if args.debug:
                    probs = torch.softmax(logits.detach(), dim=1)[0]
                    topv, topi = torch.topk(probs, k=min(5, probs.numel()))
                    print(f"[debug] method=grad_rollout, target_class={cls}, target_logit={float(target.detach().cpu()):.6f}")
                    print(f"[debug] top_probs: {[(int(i), float(v)) for v, i in zip(topv.cpu(), topi.cpu())]}")
            else:
                # LandscapeModel：目标来自 head（与 gradcam.py 类似）
                out = model(x_req, task=args.target_task, metric_idx=int(args.metric_idx))
                if isinstance(out, list):
                    target = out[int(args.metric_idx)].sum()
                elif isinstance(out, tuple):
                    target = out[1].sum() if len(out) == 2 else out[0].sum()
                else:
                    target = out.sum()
                if args.debug:
                    print(
                        f"[debug] method=grad_rollout, target_task={args.target_task}, metric_idx={int(args.metric_idx)}, "
                        f"target_value={float(target.detach().cpu()):.6f}"
                    )
            target.backward(retain_graph=False)
    else:
        with torch.inference_mode():
            _ = backbone(x)

    attn_list: List[torch.Tensor] = []
    for blk in backbone.blocks:
        a = getattr(blk.attn, "last_attn", None)
        if a is None:
            raise RuntimeError("未捕获到注意力矩阵：请确认 backbone 为 timm ViT，且 patch 成功。")
        attn_list.append(a)

    if args.debug:
        # 统计每层的注意力均值/方差，以及（若有）梯度强度
        abs_grad_means = []
        attn_means = []
        for a in attn_list:
            attn_means.append(float(a.detach().mean().cpu()))
            if need_grad:
                g = a.grad
                abs_grad_means.append(float(g.detach().abs().mean().cpu()) if g is not None else float("nan"))
        print(f"[debug] attn_mean(first,last)={attn_means[0]:.6g},{attn_means[-1]:.6g}")
        if need_grad:
            print(f"[debug] abs(attn_grad)_mean(first,last)={abs_grad_means[0]:.6g},{abs_grad_means[-1]:.6g}")

    if need_grad:
        joint = grad_attention_rollout(attn_list, discard_ratio=float(args.discard_ratio))  # [1,N,N]
    else:
        joint = attention_rollout(attn_list, discard_ratio=float(args.discard_ratio))  # [1,N,N]
    N = joint.shape[-1]
    cls_to_patches = joint[0, 0, 1:]  # [N-1]
    n_patches = int(cls_to_patches.numel())
    side = int(np.sqrt(n_patches))
    if side * side != n_patches:
        raise RuntimeError(f"patch 数不是平方数: {n_patches}，无法 reshape 成网格。")
    mask_2d = cls_to_patches.reshape(side, side).detach().cpu().numpy()
    heat = _to_heatmap(mask_2d, out_size=224)

    # 读原图用于叠加展示
    img_vis = img.resize((224, 224))
    img_rgb = np.asarray(img_vis).astype(np.float32) / 255.0
    overlay = _overlay(img_rgb, heat, alpha=float(args.alpha))

    # 命名规则对齐 gradcam.py，并加入“你传入的模型名称”（即 ckpt 文件名）：
    #   <image_base>_<model_type>_<ckpt_base>_rollout.png
    base_name = os.path.splitext(os.path.basename(args.image))[0]
    model_suffix = f"_{args.model_type}" if args.model_type else ""
    ckpt_base = os.path.splitext(os.path.basename(args.ckpt))[0]
    safe_ckpt = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in str(ckpt_base))
    ckpt_suffix = f"_{safe_ckpt}" if safe_ckpt else ""
    out_png = os.path.join(args.out_dir, f"{base_name}{model_suffix}{ckpt_suffix}_rollout.png")

    plt.figure(figsize=(15, 5))
    plt.subplot(1, 3, 1)
    plt.imshow((img_rgb * 255).astype(np.uint8))
    plt.title("原始图像")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(heat, cmap="jet")
    mid_title = "Grad-Rollout 热力图" if need_grad else "Attention Rollout 热力图"
    plt.title(mid_title)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow((overlay * 255).astype(np.uint8))
    plt.title("叠加可视化")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"已保存: {os.path.abspath(out_png)}")


if __name__ == "__main__":
    main()

