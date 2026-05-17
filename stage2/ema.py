from __future__ import annotations

from copy import deepcopy
from typing import Optional

import torch
from torch import nn


class ModelEMA:
    """简单的模型权重 EMA（指数滑动平均）。

    - ema_model: 跟踪平滑后的权重，用于评估 / 保存 best 模型。
    - 每次调用 update(model) 时执行: ema = decay * ema + (1 - decay) * model
    """

    def __init__(self, model: nn.Module, decay: float = 0.999, device: Optional[torch.device] = None) -> None:
        self.decay = float(decay)
        # 深拷贝一个结构相同的模型作为 EMA 容器
        self.ema_model = deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        if device is not None:
            self.ema_model.to(device)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """用当前模型权重对 ema_model 做一次指数滑动更新。"""
        ema_params = dict(self.ema_model.named_parameters())
        src_params = dict(model.named_parameters())
        for name, p_src in src_params.items():
            if name not in ema_params:
                continue
            p_ema = ema_params[name]
            if not p_src.is_floating_point():
                p_ema.data.copy_(p_src.data)
            else:
                p_ema.data.mul_(self.decay).add_(p_src.data, alpha=1.0 - self.decay)

