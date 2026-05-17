"""
删除所有权重文件
"""
import os
import glob

checkpoints_dir = 'checkpoints'
if os.path.exists(checkpoints_dir):
    pth_files = glob.glob(os.path.join(checkpoints_dir, '*.pth'))
    print(f'找到 {len(pth_files)} 个权重文件')
    
    for file in pth_files:
        try:
            os.remove(file)
            print(f'✅ 已删除: {file}')
        except Exception as e:
            print(f'❌ 删除失败 {file}: {e}')
    
    print(f'\n清理完成！共删除 {len(pth_files)} 个权重文件')
else:
    print('checkpoints目录不存在')



