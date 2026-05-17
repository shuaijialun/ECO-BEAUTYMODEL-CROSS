from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import yaml


@dataclass(frozen=True)
class ContrastCfg:
    # model
    backbone: str
    pretrained: bool
    num_classes: int
    beauty_hidden_dim: int
    beauty_dropout: float

    # train policy (layer control)
    train_backbone: bool
    train_classifier: bool


def load_contrast_cfg(path: str) -> ContrastCfg:
    with open(path, "r", encoding="utf-8") as f:
        raw: Dict[str, Any] = yaml.safe_load(f) or {}

    m = raw.get("model", {}) if isinstance(raw.get("model", {}), dict) else {}
    pol = raw.get("policy", {}) if isinstance(raw.get("policy", {}), dict) else {}

    return ContrastCfg(
        backbone=str(m.get("backbone", "vit_base_patch16_224")),
        pretrained=bool(m.get("pretrained", False)),
        num_classes=int(m.get("num_classes", 5)),
        beauty_hidden_dim=int(m.get("beauty_hidden_dim", 256)),
        beauty_dropout=float(m.get("beauty_dropout", 0.1)),
        train_backbone=bool(pol.get("train_backbone", True)),
        train_classifier=bool(pol.get("train_classifier", True)),
    )

