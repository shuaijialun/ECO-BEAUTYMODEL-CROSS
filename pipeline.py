"""
训练Pipeline记录脚本
功能：记录训练过程的系统环境、模型组件、训练参数和结果
"""

import os
import json
import sys
from datetime import datetime

try:
    import torch
except ImportError:
    # torch 是可选依赖：没有 torch 也允许生成 pipeline 信息（torch/cuda/gpu 记为 N/A）
    torch = None


def save_pipeline(stage, args, model, best_loss=None, best_r2=None, save_dir='./pipeline_logs', filename=None):
    """保存Pipeline记录"""
    os.makedirs(save_dir, exist_ok=True)
    
    # 收集信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 系统信息：即使未安装 torch 也能记录 Python 解释器信息，方便确认是不是全局 Python 3.12.9
    system_info = {
        'python_executable': sys.executable,
        'python_version': sys.version.split()[0],
        'pytorch': 'N/A',
        'cuda': 'N/A',
        'gpu': 'N/A'
    }
    if torch is not None:
        system_info.update({
            'pytorch': torch.__version__,
            'cuda': torch.version.cuda if torch.cuda.is_available() else 'N/A',
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
        })

    info = {
        'system': system_info,
        'model': {
            'backbone': getattr(args, 'backbone', 'vit_base_patch16_224'),
            'pretrained': getattr(args, 'pretrained', True),
            'feature_dim': model.feature_dim,
            'total_params_m': f"{total_params / 1e6:.2f}M",
            'trainable_params_m': f"{trainable_params / 1e6:.2f}M"
        },
        'training': {
            'stage': stage,
            'epochs': getattr(args, 'epochs', 'N/A'),
            'lr': getattr(args, 'lr', 'N/A'),
            'batch_size': getattr(args, 'batch_size', 'N/A'),
            'weight_decay': getattr(args, 'weight_decay', 'N/A')
        },
        'components': {
            'loss': 'MSELoss',
            'optimizer': 'Adam',
            'scheduler': 'CosineAnnealingLR'
        }
    }
    
    if best_loss is not None:
        info['results'] = {
            'best_loss': best_loss,
            'best_r2': best_r2,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    
    # 保存文件
    if filename is None:
        filename = f'pipeline_{stage}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    filepath = os.path.join(save_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    
    print(f'Pipeline已保存: {filepath}')
    return filepath


if __name__ == "__main__":
    # 直接运行本文件时，只做说明（因为保存 pipeline 需要训练脚本里的 args 和 model）。
    print("pipeline.py 已加载：这是一个工具模块，不会自动生成 JSON。")
    print(f"当前 Python: {sys.executable}")
    print(f"Python 版本: {sys.version.split()[0]}")
    if torch is None:
        print("torch: 未安装/不可用（这不影响作为工具被训练脚本调用，只是系统信息里会显示 N/A）")
    else:
        print(f"torch: {torch.__version__}")
    print("\n用法：在训练脚本里调用 save_pipeline(stage, args, model, best_loss, best_r2)。")
