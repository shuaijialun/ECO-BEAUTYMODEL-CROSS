from __future__ import annotations

import os
import sys
from typing import Dict

import timm
import torch
import torch.nn as nn


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.model import create_regression_head  # noqa: E402


class Stage3OrdinalCBM(nn.Module):
    def __init__(
        self,
        *,
        backbone_name: str = "vit_base_patch16_224",
        pretrained: bool = False,
        num_metrics: int = 11,
        num_classes: int = 5,
        ordinal_hidden_dim: int = 128,
        ordinal_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if int(num_classes) < 2:
            raise ValueError("num_classes must be at least 2")
        if int(num_metrics) <= 0:
            raise ValueError("num_metrics must be positive")

        self.num_metrics = int(num_metrics)
        self.num_classes = int(num_classes)
        self.num_thresholds = self.num_classes - 1

        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        self.feature_dim = int(self.backbone.num_features)
        self.metric_heads = nn.ModuleList(
            [
                create_regression_head(in_features=self.feature_dim, hidden_dim=64, dropout=0.1)
                for _ in range(self.num_metrics)
            ]
        )
        self.concept_bn = nn.BatchNorm1d(self.num_metrics)
        self.ordinal_head = nn.Sequential(
            nn.Linear(self.num_metrics, int(ordinal_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(ordinal_dropout)),
            nn.Linear(int(ordinal_hidden_dim), self.num_thresholds),
        )

    def extract_concepts(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            features = self.backbone(x)
            parts = [head(features) for head in self.metric_heads]
            return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        concepts = self.extract_concepts(x)
        z = self.concept_bn(concepts)
        return self.ordinal_head(z)

    def freeze_concept_extractor(self) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = False
        for head in self.metric_heads:
            for param in head.parameters():
                param.requires_grad = False
        for param in self.concept_bn.parameters():
            param.requires_grad = True
        for param in self.ordinal_head.parameters():
            param.requires_grad = True

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.concept_bn.parameters()) + list(self.ordinal_head.parameters())

    def load_stage2_weights(self, ckpt_path: str, device: torch.device) -> Dict[str, int]:
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Stage2 checkpoint not found: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt.get("model_state_dict", ckpt)
        own_state = self.state_dict()
        to_load: Dict[str, torch.Tensor] = {}
        loaded, skipped = 0, 0
        for key in own_state:
            if not (key.startswith("backbone.") or key.startswith("metric_heads.")):
                continue
            if key in state and state[key].shape == own_state[key].shape:
                to_load[key] = state[key]
                loaded += 1
            else:
                skipped += 1
        self.load_state_dict(to_load, strict=False)
        return {"loaded_keys": loaded, "skipped_keys": skipped}
