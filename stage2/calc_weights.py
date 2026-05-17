# calc_weights.py
import numpy as np

# ⚠️ 请把这里的值替换为你 Stage 1 每个指标最终的 Val Loss (基于 Smooth L1)
stage1_val_losses = {
    "green_view_ratio": 0.0088,        
    "sky_openness": 0.0033,            
    "water_openness": 0.0057,          
    "artificial_element_ratio": 0.0112,
    "plant_layering": 0.0067,
    "visual_entropy_norm": 0.0051,
    "colour_entropy_norm": 0.0059,
    "rms_contrast": 0.0019,
    "brightness": 0.0017,
    "saturation": 0.0026,
    "color_density": 0.0032,
}

def calculate_smoothl1_balanced_weights(losses_dict, temperature=0.8):
    """
    Smooth L1 专属权重计算器
    :param losses_dict: 阶段一的验证集 Loss 字典
    :param temperature: 调音台平滑系数。
                        1.0 = 标准梯度平衡
                        < 1.0 (如 0.5) = 劫富济贫，缩小权重差距（推荐）
                        > 1.0 (如 2.0) = 极度放大差距（危险）
    """
    names = list(losses_dict.keys())
    losses = np.array(list(losses_dict.values()))
    
    # ==========================================
    # 核心算法升级：针对 Smooth L1 的数学修正
    # ==========================================
    # 1. 降维打击 (开平方)：因为 SmoothL1 在 [0,1] 区间是平方误差，
    #    开根号能将其还原回真实的线性误差 (等价于 MAE/Gradient) 的物理量级。
    linear_errors = np.sqrt(losses)
    
    # 2. 取倒数：误差越大的任务越难，为了平衡总体梯度，给小误差任务适当提权
    inv_errors = 1.0 / linear_errors
    
    # 3. 引入调音台温度 (Temperature)：软化极端值
    #    防止某些学得特别好的指标拿到变态级的超高权重，破坏多任务平衡
    soft_weights = inv_errors ** temperature
    
    # 4. 整体归一化并缩放：使得所有权重的平均值为 1.0 
    #    (极其重要：保证总体 Learning Rate 不会因为权重的加入而意外变大或变小)
    final_weights = (soft_weights / np.sum(soft_weights)) * len(losses)
    
    print(f"🎛️ Stage 2 多任务 SmoothL1 调音台方案 (Temperature = {temperature}):\n")
    print("  loss_weights:")
    for name, w in zip(names, final_weights):
        print(f"    {name}: {w:.4f}")
        
    print(f"\n📊 诊断数据:")
    print(f"最高权重: {names[np.argmax(final_weights)]} ({np.max(final_weights):.4f})")
    print(f"最低权重: {names[np.argmin(final_weights)]} ({np.min(final_weights):.4f})")
    print(f"极差倍数: {np.max(final_weights)/np.min(final_weights):.2f} 倍")

if __name__ == "__main__":
    # 💡 推荐调参：如果你发现极差倍数超过了 3.0 倍，
    # 建议把 temperature 调低（比如改为 0.5 或 0.6），强制让它们更平均一点。
    calculate_smoothl1_balanced_weights(stage1_val_losses, temperature=0.8)