"""阶段二：与 AdamW 多 param_group 对应的 Warmup + 余弦退火（每组独立 base_lr / eta_min）。"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Union

import torch


class WarmupCosinePerParamGroupScheduler:
    """
    每个 param_group 使用各自的 base_lr：
    - warmup：lr_i = base_lr_i * (epoch+1) / warmup_epochs
    - 之后：lr_i = eta_min_i + (base_lr_i - eta_min_i) * (1 + cos(pi * t / T_max)) / 2
      其中 t = epoch - warmup_epochs，T_max = total_epochs - warmup_epochs，eta_min_i = base_lr_i * eta_min_ratio
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_lrs: List[float],
        total_epochs: int,
        warmup_epochs: int = 0,
        eta_min_ratio: float = 0.01,
    ) -> None:
        if len(base_lrs) != len(optimizer.param_groups):
            raise ValueError(
                f"base_lrs 长度 {len(base_lrs)} 与 param_groups {len(optimizer.param_groups)} 不一致"
            )
        self.optimizer = optimizer
        self.base_lrs = [float(x) for x in base_lrs]
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = max(0, int(warmup_epochs))
        self.eta_min_ratio = float(eta_min_ratio)
        self._t_max = max(1, self.total_epochs - self.warmup_epochs)

    def step(self, epoch: int) -> None:
        epoch = int(epoch)
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            w = float(epoch + 1) / float(self.warmup_epochs)
            for pg, base in zip(self.optimizer.param_groups, self.base_lrs):
                pg["lr"] = base * w
            return
        t = max(0, epoch - self.warmup_epochs)
        for pg, base in zip(self.optimizer.param_groups, self.base_lrs):
            eta_min = base * self.eta_min_ratio
            cos_arg = math.pi * min(t, self._t_max) / float(self._t_max)
            lr = eta_min + (base - eta_min) * 0.5 * (1.0 + math.cos(cos_arg))
            pg["lr"] = lr

    def get_last_lr(self) -> Union[float, List[float]]:
        if not self.optimizer.param_groups:
            return self.base_lrs[0] if self.base_lrs else 0.0
        if len(self.optimizer.param_groups) == 1:
            return float(self.optimizer.param_groups[0]["lr"])
        return [float(pg["lr"]) for pg in self.optimizer.param_groups]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "base_lrs": self.base_lrs,
            "total_epochs": self.total_epochs,
            "warmup_epochs": self.warmup_epochs,
            "eta_min_ratio": self.eta_min_ratio,
            "_t_max": self._t_max,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if not isinstance(state, dict):
            return
        self.base_lrs = [float(x) for x in state.get("base_lrs", self.base_lrs)]
        self.total_epochs = int(state.get("total_epochs", self.total_epochs))
        self.warmup_epochs = int(state.get("warmup_epochs", self.warmup_epochs))
        self.eta_min_ratio = float(state.get("eta_min_ratio", self.eta_min_ratio))
        self._t_max = int(state.get("_t_max", self._t_max))
