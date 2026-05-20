from __future__ import annotations

import timm
import torch
import torch.nn as nn


class Stage3BackboneContrastModel(nn.Module):
    """
    Contrast model: image -> ViT backbone -> ordinal head.

    It intentionally does not use the Stage2 concept bottleneck. The head follows
    the Stage3 ordinal design and outputs K - 1 rank logits for K ordered scores.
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
            raise ValueError(f"num_beauty_classes must be >= 2, got {num_beauty_classes}")

        self.num_beauty_classes = int(num_beauty_classes)
        self.num_thresholds = self.num_beauty_classes - 1
        self.backbone_name = str(backbone_name)
        self.pretrained = bool(pretrained)

        self.backbone = timm.create_model(
            backbone_name,
            pretrained=bool(pretrained),
            num_classes=0,
        )
        self.feature_dim = int(self.backbone.num_features)

        hid = int(beauty_hidden_dim)
        self.ordinal_head = nn.Sequential(
            nn.Linear(self.feature_dim, hid),
            nn.GELU(),
            nn.Dropout(float(beauty_dropout)),
            nn.Linear(hid, self.num_thresholds),
        )
    @property
    def beauty_classifier(self) -> nn.Module:
        """Backward-compatible alias used by older contrast code."""
        return self.ordinal_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ordinal rank logits with shape [B, K - 1]."""
        feat = self.backbone(x)
        return self.ordinal_head(feat)

    @torch.no_grad()
    def infer_beauty_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return ordinal rank logits for inference compatibility."""
        return self.ordinal_head(self.backbone(x))

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def freeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = True

    def freeze_classifier(self) -> None:
        for p in self.ordinal_head.parameters():
            p.requires_grad = False

    def unfreeze_classifier(self) -> None:
        for p in self.ordinal_head.parameters():
            p.requires_grad = True

    def apply_train_policy(self, *, train_backbone: bool, train_classifier: bool) -> None:
        if train_backbone:
            self.unfreeze_backbone()
        else:
            self.freeze_backbone()
        if train_classifier:
            self.unfreeze_classifier()
        else:
            self.freeze_classifier()
