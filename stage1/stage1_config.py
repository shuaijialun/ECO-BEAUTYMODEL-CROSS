"""
阶段一（独立表征预训练）配置层脚本。

职责：从统一的 YAML/JSON 配置文件中加载：
- 指标列表
- 指标中英文映射
- 动态训练配置（每个指标不同的 loss / lr 缩放 / 数据增强策略）
"""

import os

from stage1.utils import load_config


# 配置文件现在与本模块放在同一目录下：stage1/stage1_config.yaml
_BASE_DIR = os.path.dirname(__file__)
_CONFIG_PATH = os.path.join(_BASE_DIR, "stage1_config.yaml")

_CFG = load_config(_CONFIG_PATH)

METRICS_11 = _CFG.get("metrics_11", [])
COL2ZH = _CFG.get("col2zh", {})
METRIC_CONFIGS = _CFG.get("metric_configs", {})

