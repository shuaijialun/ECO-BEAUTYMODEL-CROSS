"""
第三阶段任务迁移训练可视化脚本
功能：可视化任务迁移阶段的训练过程（损失 / 学习率 / R²）

适配当前训练脚本的日志格式：
- 必需: logs_transfer/training_history.json，包含 epoch / train_loss / val_loss / lr
- 可选: 如果 JSON 中还没有 r2_score，则会尝试从 TensorBoard 日志中读取 'R2/Val'
"""

import os
import json
import matplotlib.pyplot as plt
import argparse

try:
    # 可选：从 TensorBoard 日志中读取 R² 曲线
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False


def load_history(json_path):
    """加载训练历史"""
    if not os.path.exists(json_path):
        return None
    try:
        with open(json_path, 'r') as f:
            return json.load(f)
    except:
        return None


def load_r2_from_tensorboard(log_dir):
    """如果JSON中没有r2_score，则尝试从TensorBoard事件文件中读取 R² 曲线"""
    if not HAS_TENSORBOARD or not os.path.exists(log_dir):
        return None
    try:
        event_acc = EventAccumulator(log_dir)
        event_acc.Reload()
        scalar_tags = event_acc.Tags().get('scalars', [])
        if 'R2/Val' not in scalar_tags:
            return None
        events = event_acc.Scalars('R2/Val')
        steps = [e.step for e in events]
        values = [e.value for e in events]
        return {'steps': steps, 'values': values}
    except Exception as e:
        print(f'⚠️  读取TensorBoard R²失败: {log_dir}, 原因: {e}')
        return None


def plot_training_curves(history, save_path='./visualization_transfer.png'):
    """绘制训练曲线"""
    if not history:
        print('❌ 未找到训练历史数据')
        return
    
    epochs = history.get('epoch', list(range(1, len(history.get('train_loss', [])) + 1)))
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('第三阶段：任务迁移训练可视化', fontsize=14, fontweight='bold')
    
    # 图1: 训练和验证损失
    ax1 = axes[0, 0]
    if 'train_loss' in history and 'val_loss' in history:
        ax1.plot(epochs, history['train_loss'], 'b-', label='训练损失', linewidth=2, marker='o', markersize=4)
        ax1.plot(epochs, history['val_loss'], 'r-', label='验证损失', linewidth=2, marker='s', markersize=4)
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('损失', fontsize=11)
        ax1.set_title('训练和验证损失', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
    
    # 图2: R²分数
    ax2 = axes[0, 1]
    if 'r2_score' in history:
        r2_scores = history['r2_score']
        if isinstance(r2_scores, list) and len(r2_scores) > 0:
            ax2.plot(epochs[:len(r2_scores)], r2_scores, 'g-', label='R²分数', linewidth=2, marker='o', markersize=4)
            ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax2.set_xlabel('Epoch', fontsize=11)
            ax2.set_ylabel('R²分数', fontsize=11)
            ax2.set_title('R²分数变化', fontsize=12, fontweight='bold')
            ax2.legend(fontsize=9)
            ax2.grid(True, alpha=0.3)
    
    # 图3: 学习率
    ax3 = axes[1, 0]
    if 'lr' in history:
        ax3.plot(epochs, history['lr'], 'm-', label='学习率', linewidth=2, marker='o', markersize=4)
        ax3.set_xlabel('Epoch', fontsize=11)
        ax3.set_ylabel('学习率', fontsize=11)
        ax3.set_title('学习率调度', fontsize=12, fontweight='bold')
        ax3.set_yscale('log')
        ax3.legend(fontsize=9)
        ax3.grid(True, alpha=0.3)
    
    # 图4: 损失对比（训练 vs 验证）
    ax4 = axes[1, 1]
    if 'train_loss' in history and 'val_loss' in history:
        ax4.plot(epochs, history['train_loss'], 'b--', label='训练损失', linewidth=1.5, alpha=0.7)
        ax4.plot(epochs, history['val_loss'], 'r--', label='验证损失', linewidth=1.5, alpha=0.7)
        ax4.fill_between(epochs, history['train_loss'], history['val_loss'], 
                        where=[t >= v for t, v in zip(history['train_loss'], history['val_loss'])],
                        color='red', alpha=0.2, label='过拟合区域')
        ax4.fill_between(epochs, history['train_loss'], history['val_loss'],
                        where=[t < v for t, v in zip(history['train_loss'], history['val_loss'])],
                        color='green', alpha=0.2, label='欠拟合区域')
        ax4.set_xlabel('Epoch', fontsize=11)
        ax4.set_ylabel('损失', fontsize=11)
        ax4.set_title('训练/验证损失对比', fontsize=12, fontweight='bold')
        ax4.legend(fontsize=9)
        ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f'✅ 可视化图表已保存: {save_path}')


def main():
    parser = argparse.ArgumentParser(description='可视化第三阶段任务迁移训练')
    parser.add_argument('--log_dir', type=str, default='./logs_transfer',
                       help='日志目录路径')
    parser.add_argument('--output', type=str, default='./visualization_transfer.png',
                       help='输出图片路径')
    
    args = parser.parse_args()
    
    print('=' * 60)
    print('加载训练历史...')
    print('=' * 60)
    
    history_path = os.path.join(args.log_dir, 'training_history.json')
    history = load_history(history_path)
    
    if not history:
        print(f'❌ 未找到训练历史文件: {history_path}')
        return
    
    print(f'✅ 成功加载训练历史: {history_path}')
    print(f'   训练轮数: {len(history.get("epoch", []))}')
    
    # 如果JSON中还没有r2_score，尝试从TensorBoard中补充
    if 'r2_score' not in history or not isinstance(history.get('r2_score'), list):
        tb_r2 = load_r2_from_tensorboard(args.log_dir)
        if tb_r2 and len(tb_r2['values']) > 0:
            # 只使用数值部分，epoch 对齐交给绘图函数内部的截断处理
            history['r2_score'] = tb_r2['values']
            print(f'   ✅ 从TensorBoard补充了 {len(tb_r2["values"])} 个R²点')
        else:
            print('   ℹ️  未能从TensorBoard中获取R²曲线，将不绘制R²子图')
    
    if 'val_loss' in history:
        best_epoch = history['val_loss'].index(min(history['val_loss'])) + 1
        best_loss = min(history['val_loss'])
        print(f'   最佳验证损失: {best_loss:.4f} (Epoch {best_epoch})')
    if 'r2_score' in history and isinstance(history['r2_score'], list) and len(history['r2_score']) > 0:
        best_r2 = max(history['r2_score'])
        print(f'   最佳R²分数: {best_r2:.4f}')
    
    print('=' * 60)
    print('生成可视化图表...')
    print('=' * 60)
    
    plot_training_curves(history, args.output)
    
    print('=' * 60)
    print('可视化完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
