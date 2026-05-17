"""
Landscape-ViT 模型定义文件
功能：定义基于Vision Transformer的景观特征感知与评分预测模型
"""

import timm
import torch
import torch.nn as nn


def create_regression_head(in_features: int, hidden_dim: int = 64, dropout: float = 0.1) -> nn.Sequential:
    """
    回归头（给 Stage1/Stage2 的指标预测使用）。

    设计意图：
    - 使用 GELU（Transformer 常用激活）替代 ReLU，梯度更平滑
    - 输出层不加 Sigmoid，交给 SmoothL1Loss 引导，避免极值处梯度消失
    """
    return nn.Sequential(
        nn.Linear(int(in_features), int(hidden_dim)),
        nn.GELU(),
        nn.Dropout(float(dropout)),
        nn.Linear(int(hidden_dim), 1),
    )


# ============================================================================
# 第一部分：LandscapeModel 主模型类
# 功能：定义包含共享Backbone和多任务头的完整模型架构
# ============================================================================
class LandscapeModel(nn.Module):
    """
    景观特征感知与连续评分预测模型
    
    架构说明：
    - Backbone: ViT-Base (768维特征向量)
    - 独立表征头: num_metrics 个 Encoder-Decoder 头，各预测 1 项物理/视觉指标
    - 生态美评分头: 仅使用 11 个指标分数，经一个极简 MLP 预测生态美
    """
    
    def __init__(self, backbone_name='vit_base_patch16_224', pretrained=True, num_metrics: int = 5):
        """
        初始化模型
        
        Args:
            backbone_name (str): timm中的模型名称，默认使用ViT-Base
            pretrained (bool): 是否使用ImageNet预训练权重
        """
        super(LandscapeModel, self).__init__()
        if num_metrics <= 0:
            raise ValueError(f'num_metrics 必须为正整数，当前为: {num_metrics}')
        self.num_metrics = int(num_metrics)
        
        # ====================================================================
        # 第二部分：共享特征提取Backbone
        # 功能：使用Vision Transformer提取图像特征，输出768维特征向量
        # ====================================================================
        self.backbone = timm.create_model(
            backbone_name, 
            pretrained=pretrained, 
            num_classes=0  # 不包含分类头，只提取特征
        )
        
        # 获取backbone的输出特征维度（ViT-Base通常是768）
        self.feature_dim = self.backbone.num_features
        
        # ====================================================================
        # 第三部分：独立表征头（预训练阶段使用）
        # 功能：num_metrics 个独立回归头（MLP），分别预测 1 项物理/视觉指标
        # 结构：feature_dim -> hidden_dim -> 1（GELU 激活；输出不做 Sigmoid）
        # ====================================================================
        self.metric_heads = nn.ModuleList(
            [create_regression_head(in_features=self.feature_dim, hidden_dim=64) for _ in range(self.num_metrics)]
        )
        
        # ====================================================================
        # 第四部分：纯净版生态美评分头
        # 功能：仅依靠 num_metrics 个物理/视觉指标分数，进行可解释的美学预测
        # 结构：num_metrics -> 32 -> 1（GELU 激活；输出不做 Sigmoid）
        # ====================================================================
        self.score_head = nn.Sequential(
            nn.Linear(self.num_metrics, 32),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1),
        )
    
    # ========================================================================
    # 第五部分：前向传播函数
    # 功能：根据任务类型返回不同的输出
    # ========================================================================
    def forward(self, x, task='scoring', metric_idx=None):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入图像张量，形状为 [batch_size, 3, 224, 224]
            task (str): 任务类型
                - 'metrics': 返回所有指标的预测值（预训练或联合阶段）
                - 'metric_single': 返回单个指标的预测值（独立训练阶段）
                - 'scoring': 仅用 11 个指标分数预测生态美（微调阶段）
                - 'joint': 与 'metrics' 等价，返回所有指标预测（联合训练）
            metric_idx (int): 当 task='metric_single' 时，指定要预测的指标索引
        
        Returns:
            - task='metrics' / 'joint': List[torch.Tensor]，各指标的预测值列表
            - task='metric_single': torch.Tensor，单个指标的预测值
            - task='scoring': torch.Tensor，综合评分预测值
        """
        # 5.1 通过backbone提取特征
        features = self.backbone(x)  # [batch_size, 768]
        
        # 5.2 根据任务类型返回不同输出
        if task == 'metric_single':
            # 独立训练阶段：返回单个指标的预测
            return self.metric_heads[metric_idx](features)
        elif task == 'metrics' or task == 'joint':
            # 预训练 / 联合阶段：返回所有指标的预测列表
            return [head(features) for head in self.metric_heads]
        else:
            # 微调阶段（task='scoring'）：先得到所有指标分数，再通过 score_head 预测生态美
            metric_scores = [head(features) for head in self.metric_heads]  # 每个 [B,1]
            metrics_concat = torch.cat(metric_scores, dim=1)  # [B, num_metrics]
            return self.score_head(metrics_concat)
    
    # ========================================================================
    # 第六部分：模型参数冻结/解冻工具函数
    # 功能：方便在训练过程中控制哪些参数需要更新
    # ========================================================================
    def freeze_backbone(self):
        """
        冻结backbone参数
        功能：在微调初期，冻结backbone只训练score_head
        """
        for param in self.backbone.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """
        解冻backbone参数
        功能：在微调后期，解冻backbone进行全参数微调
        """
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def freeze_metric_heads(self):
        """
        冻结独立表征头参数
        功能：在微调阶段，通常不需要更新metric_heads
        """
        for head in self.metric_heads:
            for param in head.parameters():
                param.requires_grad = False

