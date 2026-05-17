import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.preprocessing import PowerTransformer

# ================= 1. 配置文件路径 =================
INPUT_FILE = 'all_metrics_utf8.csv'  # 你的全局总表，请确保它在这个脚本的同级目录下

# 输出目录 1：存放第一阶段训练用的独立 CSV 文件
OUTPUT_DIR_CSV = 'data/Labels/metrics_stage1_clean'
os.makedirs(OUTPUT_DIR_CSV, exist_ok=True)

# 输出目录 2：存放 Yeo-Johnson 变换器规则 (Stage 3 物理破壁极其关键，务必保留！)
OUTPUT_DIR_TRANSFORMERS = 'data/Transformers'
os.makedirs(OUTPUT_DIR_TRANSFORMERS, exist_ok=True)

# ================= 2. 定义处理规则 =================
transform_rules = {
    # 这些指标存在严重的偏态（长尾在左或在右），交给 Yeo-Johnson 自动寻找最优解拉伸
    'yeo-johnson': [
        'green_view_ratio', 'sky_openness', 'artificial_element_ratio', 
        'color_density', 'visual_entropy_norm', 'colour_entropy_norm'
    ],
    # 这些指标要么天生正态，要么是离散/零值极度膨胀的特殊指标，不作数学拉伸，只做削峰
    'none': ['rms_contrast', 'brightness', 'saturation', 'water_openness', 'plant_layering']
}

all_metrics = transform_rules['yeo-johnson'] + transform_rules['none']

# 👑 绝对保量削峰的单区间上限（压平十几万的 0 值大山，同时保住所有稀缺特征）
MAX_CAP = 30000 

print(f"🚀 启动 [Stage 1: Yeo-Johnson 顶级平滑 + 保量削峰] 流水线...\n")

# 读取数据
if not os.path.exists(INPUT_FILE):
    raise FileNotFoundError(f"❌ 找不到总表文件: {INPUT_FILE}，请检查路径。")
    
df_all = pd.read_csv(INPUT_FILE)
total_rows = len(df_all)
print(f"📦 成功载入总表，总数据量: {total_rows} 张\n")

# 准备画图的画布
num_files = len(all_metrics)
fig, axes = plt.subplots(2, num_files, figsize=(6 * num_files, 10))

for i, metric in enumerate(all_metrics):
    if metric not in df_all.columns: 
        print(f"⚠️ 找不到列: {metric}，跳过。")
        continue
        
    # 每次都从总表重新拷贝，保证各指标互不干扰
    df = df_all.copy()
    
    # 画处理前的原始分布
    sns.histplot(df[metric], bins=30, ax=axes[0, i], color='gray', alpha=0.5)
    axes[0, i].set_title(f"{metric}\n(Original)", fontsize=12)

    target_col = metric
    
    # ================= 核心 1：Yeo-Johnson 顶级数学平滑 =================
    if metric in transform_rules['yeo-johnson']:
        # 实例化转换器，standardize=False 代表只拉伸形状，不做减均值除标准差的归一化
        pt = PowerTransformer(method='yeo-johnson', standardize=False)
        
        # sklearn 要求输入是 2D 数组格式: df[[metric]]
        transformed_data = pt.fit_transform(df[[metric]])
        
        # 将变换后的数据赋值给新列
        df[f"{metric}_transformed"] = transformed_data
        target_col = f"{metric}_transformed"
        
        # 👑 极其关键：将拟合好的转换器保存为 .pkl 文件，留给后续逆向换算用！
        transformer_path = os.path.join(OUTPUT_DIR_TRANSFORMERS, f"{metric}_yj_transformer.pkl")
        joblib.dump(pt, transformer_path)
        
        print(f"🧬 [{metric:<25}] 应用 Yeo-Johnson | 算出最优 lambda: {pt.lambdas_[0]:.4f} | 解药已保存")
    else:
        df[f"{metric}_transformed"] = df[metric]
        target_col = f"{metric}_transformed"
        print(f"✅ [{metric:<25}] 保持原样 (仅执行保量削峰)")
        
    # ================= 核心 2：绝对保量削峰 (Hard Cap) =================
    if metric == 'plant_layering' or df[target_col].nunique() <= 10:
        # 离散值处理 (如植物层次)
        balanced_dfs = []
        for val, group in df.groupby(target_col):
            if len(group) > MAX_CAP:
                balanced_dfs.append(group.sample(n=MAX_CAP, random_state=42))
            else:
                balanced_dfs.append(group) # 不足上限的，一张都不删！
        df_balanced = pd.concat(balanced_dfs).reset_index(drop=True)
    else:
        # 连续值处理
        bins = np.linspace(df[target_col].min(), df[target_col].max(), 11)
        df['bin'] = pd.cut(df[target_col], bins=bins, labels=False, include_lowest=True)
        balanced_dfs = []
        for bin_idx, group in df.groupby('bin'):
            if len(group) > MAX_CAP:
                balanced_dfs.append(group.sample(n=MAX_CAP, random_state=42))
            else:
                balanced_dfs.append(group) # 不足上限的，一张都不删！
        df_balanced = pd.concat(balanced_dfs).drop(columns=['bin']).reset_index(drop=True)

    # ================= 绘图与保存 =================
    # 画处理后的健康分布
    sns.histplot(df_balanced[target_col], bins=30, kde=True, ax=axes[1, i], color='coral', edgecolor='black', alpha=0.8)
    axes[1, i].set_title(f"Transformed & Capped\n(Retained: {len(df_balanced)})", fontsize=12)
    
    # 覆盖原列：把变换后的完美数值强行塞回原来的列名里
    df_final = df_balanced.copy()
    df_final[metric] = df_final[target_col]
    df_final = df_final.drop(columns=[target_col])
    
    # 保存该指标专属的第一阶段训练集
    output_filename = os.path.join(OUTPUT_DIR_CSV, f"{metric}_stage1.csv")
    df_final.to_csv(output_filename, index=False)
    
print("\n🎉 大一统处理完成！直方图已保存至 stage1_yeo_johnson_distributions.png")
plt.tight_layout()
plt.savefig('stage1_yeo_johnson_distributions.png', bbox_inches='tight', dpi=150)
plt.close()

# ================= 3. 打印学术级“物理破壁”指南 =================
print("\n" + "="*70)
print(" 👑 【学术级】逆向物理还原指南 (在 Stage 3 或最终预测时使用)")
print("="*70)
print("在预测时，只需加入以下几行极其优雅的代码：\n")

print("import joblib")
print("import numpy as np\n")

print("# 假设你的 ViT 模型输出了绿视率的预测值（这是一个被扭曲过的刻度）")
print("model_preds = np.array([[0.53]])  # 注意：必须是二维数组！\n")

print("# 1. 加载当年我们存下来的 Yeo-Johnson 变换器解药")
print("pt = joblib.load('data/Transformers/green_view_ratio_yj_transformer.pkl')\n")

print("# 2. 一键破壁！瞬间逆向还原回真实的物理百分比！")
print("real_physics_value = pt.inverse_transform(model_preds)")
print("print('真实的物理绿视率为:', real_physics_value[0][0])")
print("="*70 + "\n")