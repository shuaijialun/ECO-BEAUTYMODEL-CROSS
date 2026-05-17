"""
Grad-CAM 可视化脚本
功能：为ViT模型生成热力图，显示模型关注的图像区域
支持任务：scoring（美学评分）、metrics（5个指标）、joint（联合预测）
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision import transforms

# 确保可以从项目根目录导入 model / dataset 等模块
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from stage1.model import LandscapeModel

# 全局字体与符号设置：确保中文、上标/下标等正常显示
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

class ViTGradCAM:
    """
    Vision Transformer的Grad-CAM实现
    通过计算最后一个transformer block的attention weights和梯度来生成热力图
    """
    
    def __init__(self, model, target_layer=None):
        """
        Args:
            model: LandscapeModel实例
            target_layer: 目标层（对于ViT，使用最后一个transformer block）
        """
        self.model = model
        self.model.eval()
        self.gradients = []
        self.activations = []
        
        # 注册hook来捕获activations和gradients
        # ViT的最后一个transformer block通常在backbone.blocks[-1]
        if hasattr(model.backbone, 'blocks'):
            self.target_layer = model.backbone.blocks[-1] if target_layer is None else target_layer
        else:
            # 如果backbone结构不同，尝试其他方式
            self.target_layer = target_layer
        
        self._register_hooks()
    
    def _register_hooks(self):
        """注册forward和backward hooks"""
        def forward_hook(module, input, output):
            # 对于ViT，output通常是tuple或tensor
            # 我们需要保存attention weights
            self.activations.append(output)
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients.append(grad_output[0])
        
        if self.target_layer is not None:
            self.target_layer.register_forward_hook(forward_hook)
            self.target_layer.register_backward_hook(backward_hook)
    
    def generate_cam(self, input_tensor, target_task='scoring', metric_idx=None, target_class=None):
        """
        生成Grad-CAM热力图
        
        Args:
            input_tensor: 输入图像tensor [1, 3, 224, 224]
            target_task: 任务类型 ('scoring', 'metrics', 'metric_single', 'joint')
            metric_idx: 当target_task='metric_single'时，指定指标索引
            target_class: 目标类别（对于回归任务，使用None）
        
        Returns:
            cam: 热力图 [224, 224]
        """
        self.gradients = []
        self.activations = []
        
        # 前向传播
        output = self.model(input_tensor, task=target_task, metric_idx=metric_idx)
        
        # 对于回归任务，使用输出的梯度
        if isinstance(output, tuple):
            # joint任务：使用score的梯度
            target = output[1] if len(output) == 2 else output[0]
        elif isinstance(output, list):
            # metrics任务：使用指定指标的梯度
            target = output[metric_idx] if metric_idx is not None else output[0]
        else:
            target = output
        
        # 反向传播
        self.model.zero_grad()
        target.backward(retain_graph=True)
        
        # 获取梯度和激活值
        gradients = self.gradients[-1] if self.gradients else None
        activations = self.activations[-1] if self.activations else None
        
        if gradients is None or activations is None:
            # 如果hook没有捕获到，使用backbone的cls_token或patch embeddings
            return self._generate_cam_from_features(input_tensor, target_task, metric_idx)
        
        # 计算权重：对梯度进行全局平均池化
        if len(gradients.shape) == 3:
            # [batch, seq_len, dim]
            weights = torch.mean(gradients, dim=1, keepdim=True)  # [batch, 1, dim]
        else:
            weights = torch.mean(gradients, dim=(2, 3), keepdim=True) if len(gradients.shape) == 4 else gradients
        
        # 加权求和
        cam = torch.sum(weights * activations, dim=-1)  # 典型形状: [B, seq_len]
        cam = F.relu(cam)  # ReLU激活
        
        # 处理 ViT 的 token 维度，将 patch token 映射回空间图
        cam = cam.squeeze(0)  # 去掉 batch 维，形状大致为 [seq_len]
        
        if cam.dim() == 1:
            # 对于 ViT: seq_len = 1(cls) + N_patches
            L = cam.shape[0]
            # 先尝试认为第一个是 cls token
            # 常见情况: 1 + 14*14 = 197
            cls_offset = 1 if int(np.sqrt(L - 1)) ** 2 == (L - 1) else 0
            cam_patches = cam[cls_offset:]
            num_patches = cam_patches.shape[0]
            side = int(np.sqrt(num_patches))
            if side * side != num_patches:
                # 退化情况：无法整形成方阵，直接返回均匀图
                cam_np = torch.ones(224, 224, dtype=torch.float32).numpy() * 0.5
                return cam_np
            
            cam_patches = cam_patches.reshape(1, 1, side, side)  # [1,1,H,W]
            cam_up = F.interpolate(
                cam_patches, size=(224, 224), mode='bilinear', align_corners=False
            )
            cam_np = cam_up.squeeze().detach().cpu().numpy()
        else:
            # 已经是空间图（罕见），直接转 numpy
            cam_np = cam.squeeze().detach().cpu().numpy()
        
        # 归一化
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
        return cam_np
    
    def _generate_cam_from_features(self, input_tensor, target_task, metric_idx=None):
        """
        从backbone特征生成CAM（备用方法）
        使用patch embeddings和cls_token的梯度
        """
        # 获取backbone的patch embeddings
        x = input_tensor
        
        # 手动前向传播到patch embeddings
        # 对于timm的ViT，需要访问内部结构
        try:
            # 尝试获取patch embeddings
            patch_embed = self.model.backbone.patch_embed
            pos_embed = getattr(self.model.backbone, 'pos_embed', None)
            
            # 提取patches
            B, C, H, W = x.shape
            x = patch_embed(x)  # [B, num_patches, embed_dim]
            
            # 添加位置编码
            if pos_embed is not None:
                x = x + pos_embed[:, 1:]  # 跳过cls_token的位置编码
            
            # 添加cls_token
            cls_token = self.model.backbone.cls_token.expand(B, -1, -1)
            x = torch.cat([cls_token, x], dim=1)
            
            # 通过transformer blocks
            x.requires_grad_()
            for block in self.model.backbone.blocks:
                x = block(x)
            
            # 获取特征
            features = x  # [B, num_patches+1, embed_dim]
            
            # 继续前向传播到任务头
            # 使用backbone的norm和head（如果有）
            if hasattr(self.model.backbone, 'norm'):
                features = self.model.backbone.norm(features)
            
            # 提取cls_token特征（ViT通常使用cls_token作为最终特征）
            cls_features = features[:, 0]  # [B, embed_dim]
            
            # 继续前向传播
            if target_task == 'scoring':
                # 构建联合表征
                joint_features_list = []
                for extractor in self.model.joint_feature_extractors:
                    joint_feat = extractor(cls_features)
                    joint_features_list.append(joint_feat)
                concatenated = torch.cat(joint_features_list, dim=1)
                joint_features = self.model.joint_representation(concatenated)
                output = self.model.score_head(joint_features)
            elif target_task == 'metric_single':
                output = self.model.metric_heads[metric_idx](cls_features)
            else:
                output = self.model.metric_heads[0](cls_features)
            
            # 反向传播
            self.model.zero_grad()
            output.backward()
            
            # 获取patch embeddings的梯度
            patch_grads = features.grad[:, 1:]  # 跳过cls_token [B, num_patches, embed_dim]
            patch_features = features[:, 1:]  # [B, num_patches, embed_dim]
            
            # 计算权重
            weights = torch.mean(patch_grads, dim=-1, keepdim=True)  # [B, num_patches, 1]
            
            # 加权求和
            cam = torch.sum(weights * patch_features, dim=-1)  # [B, num_patches]
            cam = F.relu(cam)
            
            # 重塑为空间维度
            # ViT-Base/16: 224/16 = 14, 所以是14x14的patches
            num_patches = int(np.sqrt(cam.shape[1]))
            cam = cam.reshape(1, num_patches, num_patches)
            cam = F.interpolate(cam.unsqueeze(0), size=(224, 224), mode='bilinear', align_corners=False)
            cam = cam.squeeze().detach().cpu().numpy()
            
            # 归一化
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
            
            return cam
            
        except Exception as e:
            print(f"警告: 无法生成CAM，使用简单方法: {e}")
            # 返回一个简单的均匀热力图
            return np.ones((224, 224)) * 0.5


def visualize_gradcam(image_path, model_path, output_dir='gradcam_results', 
                      target_task='scoring', metric_idx=None, 
                      backbone='vit_base_patch16_224', device='cuda'):
    """
    可视化单张图像的Grad-CAM热力图
    
    Args:
        image_path: 图像路径
        model_path: 模型权重路径
        output_dir: 输出目录
        target_task: 任务类型
        metric_idx: 指标索引（当target_task='metric_single'时）
        backbone: backbone名称
        device: 设备
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # 加载checkpoint，并根据其中的结构推断 num_metrics，避免维度不匹配
    print(f"加载模型: {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint

    # 当前架构固定使用 11 个指标头（纯 11 维瓶颈），
    # 为避免旧版 joint_representation 推断逻辑引起维度不匹配，这里直接指定为 11。
    num_metrics = 11

    # 根据 num_metrics 实例化模型，以保证结构与 checkpoint 一致
    model = LandscapeModel(backbone_name=backbone, pretrained=False, num_metrics=num_metrics)
    
    # 只加载能够匹配上的参数（strict=False 允许跳过尺寸不匹配的层）
    model.load_state_dict(state_dict, strict=False)
    
    model = model.to(device)
    model.eval()
    
    # 创建Grad-CAM
    gradcam = ViTGradCAM(model)
    
    # 加载和预处理图像
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载原始图像（用于显示）
    original_img = Image.open(image_path).convert('RGB')
    img_tensor = transform(original_img).unsqueeze(0).to(device)
    
    # 生成CAM
    print(f"生成Grad-CAM热力图 (任务: {target_task})...")
    cam = gradcam.generate_cam(img_tensor, target_task=target_task, metric_idx=metric_idx)
    
    # 可视化
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 原图
    axes[0].imshow(original_img)
    axes[0].set_title('原始图像', fontsize=12)
    axes[0].axis('off')
    
    # 热力图
    im = axes[1].imshow(cam, cmap='jet', alpha=0.8)
    axes[1].set_title('Grad-CAM 热力图', fontsize=12)
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1])
    
    # 叠加图
    # 将原图resize到224x224
    img_array = np.array(original_img.resize((224, 224)))
    img_array = img_array.astype(np.float32) / 255.0
    
    # 将CAM resize到原图尺寸（如果需要）
    if cam.shape != img_array.shape[:2]:
        from scipy.ndimage import zoom
        zoom_factors = (img_array.shape[0] / cam.shape[0], img_array.shape[1] / cam.shape[1])
        cam_resized = zoom(cam, zoom_factors, order=1)
    else:
        cam_resized = cam
    
    # 应用colormap
    heatmap = cm.jet(cam_resized)[:, :, :3]
    
    # 叠加
    superimposed = img_array * 0.6 + heatmap * 0.4
    superimposed = np.clip(superimposed, 0, 1)
    
    axes[2].imshow(superimposed)
    axes[2].set_title('叠加可视化', fontsize=12)
    axes[2].axis('off')
    
    # 获取预测值
    with torch.no_grad():
        if target_task == 'scoring':
            pred = model(img_tensor, task='scoring')
            pred_value = pred.item()
            title_suffix = f'\n预测评分: {pred_value:.4f}'
        elif target_task == 'metric_single':
            pred = model(img_tensor, task='metric_single', metric_idx=metric_idx)
            pred_value = pred.item()
            metric_names = [
                '绿视率',
                '天空开敞度',
                '水体开阔度',
                '人工要素率',
                '植物层次',
                '归一化视觉熵',
                '归一化色彩熵',
                '均方根对比度',
                '亮度',
                '饱和度',
                '颜色密度',
            ]
            if metric_idx is not None and 0 <= metric_idx < len(metric_names):
                metric_name = metric_names[metric_idx]
            else:
                metric_name = f'指标 {metric_idx}'
            title_suffix = f'\n{metric_name}: {pred_value:.4f}'
        else:
            title_suffix = ''
    
    plt.suptitle(f'Grad-CAM 可视化{title_suffix}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # 保存
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    task_suffix = f'_{target_task}' if target_task != 'scoring' else ''
    metric_suffix = f'_metric{metric_idx}' if metric_idx is not None else ''
    output_path = os.path.join(output_dir, f'{base_name}{task_suffix}{metric_suffix}_gradcam.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✅ 热力图已保存: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Grad-CAM可视化工具')
    parser.add_argument('--image', type=str, required=True, help='图像路径')
    parser.add_argument('--model', type=str, required=True, help='模型权重路径')
    parser.add_argument('--output_dir', type=str, default='gradcam_results', help='输出目录')
    parser.add_argument('--task', type=str, default='scoring', 
                       choices=['scoring', 'metrics', 'metric_single', 'joint'],
                       help='任务类型')
    parser.add_argument('--metric_idx', type=int, default=None,
                       help='指标索引 (0-4: 绿视率、天空开敞度、水体开阔度、生境多样性、自然要素率)')
    parser.add_argument('--backbone', type=str, default='vit_base_patch16_224', help='Backbone名称')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    
    args = parser.parse_args()
    
    visualize_gradcam(
        image_path=args.image,
        model_path=args.model,
        output_dir=args.output_dir,
        target_task=args.task,
        metric_idx=args.metric_idx,
        backbone=args.backbone,
        device=args.device
    )


if __name__ == '__main__':
    main()
