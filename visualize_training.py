"""
训练指标可视化工具
功能：实时绘制训练损失和验证损失曲线
"""

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import os
import json
from pathlib import Path


class TrainingVisualizer:
    """训练指标可视化类"""
    
    def __init__(self, save_dir='./logs'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'lr': [],
            'epoch': []
        }
        self.fig, self.axes = plt.subplots(2, 1, figsize=(10, 8))
        self.fig.suptitle('Training Progress', fontsize=14, fontweight='bold')
        
    def update(self, epoch, train_loss, val_loss, lr):
        """更新训练指标"""
        self.history['epoch'].append(epoch)
        self.history['train_loss'].append(train_loss)
        self.history['val_loss'].append(val_loss)
        self.history['lr'].append(lr)
        
        # 保存历史记录到JSON
        history_path = os.path.join(self.save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
        
        # 更新图表
        self._plot()
    
    def _plot(self):
        """绘制训练曲线"""
        epochs = self.history['epoch']
        
        # 清除之前的图
        for ax in self.axes:
            ax.clear()
        
        # 绘制损失曲线
        self.axes[0].plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        self.axes[0].plot(epochs, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        self.axes[0].set_xlabel('Epoch', fontsize=12)
        self.axes[0].set_ylabel('Loss', fontsize=12)
        self.axes[0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
        self.axes[0].legend(loc='upper right', fontsize=10)
        self.axes[0].grid(True, alpha=0.3)
        
        # 绘制学习率曲线
        self.axes[1].plot(epochs, self.history['lr'], 'g-', label='Learning Rate', linewidth=2)
        self.axes[1].set_xlabel('Epoch', fontsize=12)
        self.axes[1].set_ylabel('Learning Rate', fontsize=12)
        self.axes[1].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
        self.axes[1].set_yscale('log')
        self.axes[1].legend(loc='upper right', fontsize=10)
        self.axes[1].grid(True, alpha=0.3)
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图片
        save_path = os.path.join(self.save_dir, 'training_curves.png')
        self.fig.savefig(save_path, dpi=150, bbox_inches='tight')
        
    def close(self):
        """关闭图表"""
        plt.close(self.fig)




