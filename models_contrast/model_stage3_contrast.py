"""
对照模型（Contrast Model）：只用初始 backbone，不使用概念瓶颈与任何已训练权重。

目标：
- 仅做生态美五分类（1=很差 ... 5=很好）
- backbone 作为特征提取器，接一个分类头输出 logits

架构：
image -> backbone -> feature -> beauty_classifier -> logits([B,5])
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn

class Stage3BackboneContrastModel(nn.Module):
    """
    阶段三对照模型：backbone 直接做五分类，不走概念瓶颈。

    - 分类预测：直接从 backbone feature 输出五分类 logits
    """

    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_224",
        pretrained: bool = False,
        num_beauty_classes: int = 5,
        beauty_hidden_dim: int = 256,
        beauty_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_beauty_classes <= 1:
            raise ValueError(f"num_beauty_classes 必须>=2，当前: {num_beauty_classes}")

        self.num_beauty_classes = int(num_beauty_classes)
        self.backbone_name = str(backbone_name)
        self.pretrained = bool(pretrained)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=bool(pretrained),
            num_classes=0,
        )
        self.feature_dim = int(self.backbone.num_features)

        # 分类头：直接吃 feature（不吃 concepts）
        hid = int(beauty_hidden_dim)
        self.beauty_classifier = nn.Sequential(
            nn.Linear(self.feature_dim, hid),
            nn.GELU(),
            nn.Dropout(float(beauty_dropout)),
            nn.Linear(hid, self.num_beauty_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """返回 [B,C] logits。"""
        feat = self.backbone(x)  # [B,F]
        return self.beauty_classifier(feat)  # [B,C]

    @torch.no_grad()
    def infer_beauty_logits(self, x: torch.Tensor) -> torch.Tensor:
        """仅推理分类 logits（方便直接替换原 stage3 的推理部分）。"""
        return self.beauty_classifier(self.backbone(x))

    def freeze_backbone(self) -> None:
        """冻结 backbone（只训练分类头）。"""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        """解冻 backbone（端到端训练）。"""
        for p in self.backbone.parameters():
            p.requires_grad = True

    def freeze_classifier(self) -> None:
        for p in self.beauty_classifier.parameters():
            p.requires_grad = False

    def unfreeze_classifier(self) -> None:
        for p in self.beauty_classifier.parameters():
            p.requires_grad = True

    def apply_train_policy(self, *, train_backbone: bool, train_classifier: bool) -> None:
        """用配置控制训练哪些层（类似 stage3 的 freeze_concept_extractor）。"""
        if train_backbone:
            self.unfreeze_backbone()
        else:
            self.freeze_backbone()
        if train_classifier:
            self.unfreeze_classifier()
        else:
            self.freeze_classifier()

