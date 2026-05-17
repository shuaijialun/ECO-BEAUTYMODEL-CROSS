"""
设备利用情况监控脚本
功能：实时监控GPU、CPU和内存使用情况
"""

import time
import os
import psutil
import torch
import subprocess
import sys


# ============================================================================
# 第一部分：获取GPU信息
# 功能：使用nvidia-smi获取GPU详细信息
# ============================================================================
def get_gpu_info():
    """获取GPU信息"""
    if not torch.cuda.is_available():
        return None
    
    gpu_info = {
        'available': True,
        'device_count': torch.cuda.device_count(),
        'current_device': torch.cuda.current_device(),
        'devices': []
    }
    
    for i in range(gpu_info['device_count']):
        device_info = {
            'id': i,
            'name': torch.cuda.get_device_name(i),
            'memory_total': torch.cuda.get_device_properties(i).total_memory / 1e9,  # GB
        }
        
        # 获取当前显存使用情况
        torch.cuda.set_device(i)
        device_info['memory_allocated'] = torch.cuda.memory_allocated(i) / 1e9  # GB
        device_info['memory_reserved'] = torch.cuda.memory_reserved(i) / 1e9  # GB
        device_info['memory_free'] = device_info['memory_total'] - device_info['memory_reserved']
        device_info['memory_usage_percent'] = (device_info['memory_reserved'] / device_info['memory_total']) * 100
        
        gpu_info['devices'].append(device_info)
    
    return gpu_info


# ============================================================================
# 第二部分：获取nvidia-smi详细信息
# 功能：使用nvidia-smi命令获取GPU使用率和温度等详细信息
# ============================================================================
def get_nvidia_smi_info():
    """使用nvidia-smi获取GPU详细信息"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu', 
             '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=5
        )
        
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            gpu_details = []
            for line in lines:
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 7:
                    gpu_details.append({
                        'index': int(parts[0]),
                        'name': parts[1],
                        'gpu_util': int(parts[2]),
                        'memory_util': int(parts[3]),
                        'memory_used_mb': int(parts[4]),
                        'memory_total_mb': int(parts[5]),
                        'temperature': int(parts[6])
                    })
            return gpu_details
    except Exception as e:
        return None
    
    return None


# ============================================================================
# 第三部分：获取CPU和内存信息
# 功能：使用psutil获取CPU和系统内存使用情况
# ============================================================================
def get_cpu_memory_info():
    """获取CPU和内存信息"""
    cpu_percent = psutil.cpu_percent(interval=1)
    cpu_count = psutil.cpu_count()
    cpu_freq = psutil.cpu_freq()
    
    memory = psutil.virtual_memory()
    
    return {
        'cpu_percent': cpu_percent,
        'cpu_count': cpu_count,
        'cpu_freq_current': cpu_freq.current if cpu_freq else None,
        'memory_total_gb': memory.total / 1e9,
        'memory_used_gb': memory.used / 1e9,
        'memory_available_gb': memory.available / 1e9,
        'memory_percent': memory.percent
    }


# ============================================================================
# 第四部分：显示设备信息
# 功能：格式化并显示所有设备信息
# ============================================================================
def display_device_info(gpu_info, nvidia_smi_info, cpu_memory_info):
    """显示设备信息"""
    print('\n' + '=' * 80)
    print('设备利用情况监控')
    print('=' * 80)
    
    # GPU信息
    if gpu_info and gpu_info['available']:
        print('\n【GPU信息】')
        print(f'GPU数量: {gpu_info["device_count"]}')
        print(f'当前使用GPU: {gpu_info["current_device"]}')
        
        for device in gpu_info['devices']:
            print(f'\nGPU {device["id"]}: {device["name"]}')
            print(f'  总显存: {device["memory_total"]:.2f} GB')
            print(f'  已分配: {device["memory_allocated"]:.2f} GB')
            print(f'  已保留: {device["memory_reserved"]:.2f} GB')
            print(f'  可用显存: {device["memory_free"]:.2f} GB')
            print(f'  显存使用率: {device["memory_usage_percent"]:.1f}%')
            
            # 如果有nvidia-smi信息，显示更多细节
            if nvidia_smi_info:
                for smi_info in nvidia_smi_info:
                    if smi_info['index'] == device['id']:
                        print(f'  GPU使用率: {smi_info["gpu_util"]}%')
                        print(f'  显存使用率: {smi_info["memory_util"]}%')
                        print(f'  温度: {smi_info["temperature"]}°C')
                        break
    else:
        print('\n【GPU信息】')
        print('❌ CUDA不可用，未检测到GPU')
    
    # CPU和内存信息
    print('\n【CPU和内存信息】')
    print(f'CPU核心数: {cpu_memory_info["cpu_count"]}')
    if cpu_memory_info['cpu_freq_current']:
        print(f'CPU频率: {cpu_memory_info["cpu_freq_current"]:.0f} MHz')
    print(f'CPU使用率: {cpu_memory_info["cpu_percent"]:.1f}%')
    print(f'总内存: {cpu_memory_info["memory_total_gb"]:.2f} GB')
    print(f'已使用: {cpu_memory_info["memory_used_gb"]:.2f} GB')
    print(f'可用内存: {cpu_memory_info["memory_available_gb"]:.2f} GB')
    print(f'内存使用率: {cpu_memory_info["memory_percent"]:.1f}%')
    
    print('\n' + '=' * 80)


# ============================================================================
# 第五部分：实时监控模式
# 功能：持续监控设备使用情况，定期更新显示
# ============================================================================
def monitor_continuous(interval=2, duration=None):
    """
    实时监控模式
    
    Args:
        interval: 更新间隔（秒）
        duration: 监控持续时间（秒），None表示持续监控
    """
    start_time = time.time()
    iteration = 0
    
    try:
        while True:
            iteration += 1
            current_time = time.time()
            
            # 检查是否超过持续时间
            if duration and (current_time - start_time) > duration:
                break
            
            # 清屏（Windows）
            if sys.platform == 'win32':
                os.system('cls')
            else:
                os.system('clear')
            
            print(f'监控中... (第 {iteration} 次更新, 按 Ctrl+C 停止)')
            
            # 获取信息
            gpu_info = get_gpu_info()
            nvidia_smi_info = get_nvidia_smi_info()
            cpu_memory_info = get_cpu_memory_info()
            
            # 显示信息
            display_device_info(gpu_info, nvidia_smi_info, cpu_memory_info)
            
            # 等待下次更新
            time.sleep(interval)
            
    except KeyboardInterrupt:
        print('\n\n监控已停止')


# ============================================================================
# 第六部分：主函数
# 功能：解析命令行参数并执行监控
# ============================================================================
def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='设备利用情况监控工具')
    parser.add_argument('--continuous', '-c', action='store_true',
                       help='持续监控模式')
    parser.add_argument('--interval', '-i', type=int, default=2,
                       help='更新间隔（秒），默认2秒')
    parser.add_argument('--duration', '-d', type=int, default=None,
                       help='监控持续时间（秒），默认持续监控')
    
    args = parser.parse_args()
    
    if args.continuous:
        # 实时监控模式
        monitor_continuous(interval=args.interval, duration=args.duration)
    else:
        # 单次显示模式
        gpu_info = get_gpu_info()
        nvidia_smi_info = get_nvidia_smi_info()
        cpu_memory_info = get_cpu_memory_info()
        display_device_info(gpu_info, nvidia_smi_info, cpu_memory_info)


if __name__ == '__main__':
    main()

