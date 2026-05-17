"""
阶段三：Concept Bottleneck Model（概念瓶颈）。

图像 → 阶段二冻结的 backbone + 11×metric_heads → 11 维概念向量 →
BatchNorm1d(概念维) → beauty_classifier（五分类）；仅 BN+分类头可训练，梯度不回传至概念提取器。
"""

from __future__ import annotations

import os
from typing import Dict

import timm
import torch
import torch.nn as nn

from stage1.model import create_regression_head


class Stage3ConceptBottleneckModel(nn.Module):
    """与 LandscapeModel 同构的概念提取 + 生态美分类头（分类头独立为 5 类）。"""

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224",
        pretrained: bool = False,
        num_metrics: int = 11,
        num_beauty_classes: int = 5,
        beauty_hidden_dim: int = 128,
        beauty_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_metrics <= 0:
            raise ValueError(f"num_metrics 必须为正，当前: {num_metrics}")
        self.num_metrics = int(num_metrics)
        self.num_beauty_classes = int(num_beauty_classes)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
        )
        self.feature_dim = int(self.backbone.num_features)
        self.metric_heads = nn.ModuleList(
            [
                create_regression_head(
                    in_features=self.feature_dim,
                    hidden_dim=64,
                    dropout=0.1,
                )
                for _ in range(self.num_metrics)
            ]
        )
        hid = int(beauty_hidden_dim)
        self.concept_bn = nn.BatchNorm1d(self.num_metrics)
        self.beauty_classifier = nn.Sequential(
            nn.Linear(self.num_metrics, hid),
            nn.GELU(),
            nn.Dropout(float(beauty_dropout)),
            nn.Linear(hid, self.num_beauty_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B,3,H,W]；返回 [B, num_beauty_classes] logits。"""
        with torch.no_grad():
            feat = self.backbone(x)
            parts = [h(feat) for h in self.metric_heads]
            concepts = torch.cat(parts, dim=1)
        z = self.concept_bn(concepts)
        return self.beauty_classifier(z)

    def freeze_concept_extractor(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        for h in self.metric_heads:
            for p in h.parameters():
                p.requires_grad = False
        for p in self.concept_bn.parameters():
            p.requires_grad = True
        for p in self.beauty_classifier.parameters():
            p.requires_grad = True

    def load_stage2_weights(self, ckpt_path: str, device: torch.device) -> Dict[str, int]:
        """加载阶段二 checkpoint 中的 backbone + metric_heads。"""
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"阶段二权重不存在: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        own_state = self.state_dict()
        to_load: Dict[str, torch.Tensor] = {}
        loaded, skipped = 0, 0
        for k in own_state.keys():
            if not (k.startswith("backbone.") or k.startswith("metric_heads.")):
                continue
            if k in state and state[k].shape == own_state[k].shape:
                to_load[k] = state[k]
                loaded += 1
            else:
                skipped += 1
        self.load_state_dict(to_load, strict=False)
        return {"loaded_keys": loaded, "skipped_keys": skipped}
