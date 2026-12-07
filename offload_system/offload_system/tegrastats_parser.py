#!/usr/bin/env python3
"""
tegrastats 输出解析器
用于从 Jetson Orin Nano 的 tegrastats 命令提取系统状态

更新：
- 支持 Orin Nano 的 GR3D_FREQ 格式: GR3D_FREQ 0%@[305,0]
- 使用 sudo 调用 tegrastats 以获取完整功耗信息
- 功耗格式: VDD_IN 3103mW/3103mW
"""

import subprocess
import re
import glob
from typing import Optional, Dict


class TegrastatsParser:
    """
    解析 tegrastats 输出，提取 GPU 利用率、内存、功耗等指标
    
    Orin Nano tegrastats 输出示例（sudo）：
    04-20-2024 11:53:54 RAM 1600/7451MB (lfb 800x4MB) SWAP 0/3725MB (cached 0MB) 
    CPU [0%@1510,0%@729,1%@729,0%@729,0%@729,0%@729] EMC_FREQ 0%@204 GR3D_FREQ 0%@[305,0] 
    VIC_FREQ 115 APE 200 ... VDD_IN 3103mW/3103mW VDD_CPU_GPU_CV 489mW/489mW VDD_SOC 1059mW/1059mW
    """
    
    def __init__(self, use_sudo: bool = True):
        """
        初始化解析器
        
        Args:
            use_sudo: 是否使用 sudo 调用 tegrastats（需要获取功耗信息）
        """
        self.last_stats: Dict = {}
        self.use_sudo = use_sudo
        self.power_paths = self._find_power_sensors()
    
    def _find_power_sensors(self) -> list:
        """查找系统中的功耗传感器"""
        paths = []
        patterns = [
            '/sys/bus/i2c/drivers/ina3221x/*/iio_device/in_power*_input',
            '/sys/class/hwmon/hwmon*/power*_input',
            '/sys/devices/platform/*/hwmon/hwmon*/power*_input',
        ]
        for pattern in patterns:
            paths.extend(glob.glob(pattern))
        return paths
    
    def _read_power_from_sysfs(self) -> float:
        """从系统文件读取功耗（毫瓦）"""
        total_power = 0.0
        for path in self.power_paths:
            try:
                with open(path, 'r') as f:
                    value = float(f.read().strip())
                    total_power += value / 1000.0
            except:
                pass
        return total_power
    
    def get_stats(self, timeout: float = 1.0) -> Optional[Dict]:
        """调用 tegrastats 获取一次状态快照"""
        try:
            cmd = ['tegrastats', '--interval', '100']
            if self.use_sudo:
                cmd = ['sudo'] + cmd
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            if result.returncode != 0:
                return None
            
            output = result.stdout.strip().split('\n')[0]
            return self.parse_output(output)
            
        except subprocess.TimeoutExpired:
            pass
        except FileNotFoundError:
            return None
        except Exception as e:
            print(f"获取 tegrastats 失败: {e}")
            return None
        
        return self.last_stats if self.last_stats else None
    
    def get_stats_once(self) -> Optional[Dict]:
        """使用 tegrastats 获取单次数据"""
        try:
            # 构建命令
            if self.use_sudo:
                cmd = ['sudo', 'timeout', '0.5', 'tegrastats', '--interval', '100']
            else:
                cmd = ['timeout', '0.5', 'tegrastats', '--interval', '100']
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True
            )
            
            output = result.stdout.strip()
            if output:
                lines = output.split('\n')
                if lines:
                    return self.parse_output(lines[-1])
                    
        except Exception as e:
            print(f"获取 tegrastats 失败: {e}")
        
        return None
    
    def parse_output(self, line: str) -> Dict:
        """
        解析 tegrastats 的一行输出
        
        Args:
            line: tegrastats 输出的一行
            
        Returns:
            解析后的字典
        """
        stats = {
            'gpu_util': 0.0,
            'ram_used_mb': 0.0,
            'ram_total_mb': 0.0,
            'ram_avail_percent': 0.0,
            'power_mw': 0.0,
            'cpu_util': 0.0,
        }
        
        try:
            # ========== 解析 GPU 利用率 ==========
            # 支持多种格式：
            # - GR3D_FREQ 45%@306 (旧格式)
            # - GR3D_FREQ 0%@[305,0] (Orin Nano 格式)
            # - GR3D_FREQ 45% (简单格式)
            gpu_match = re.search(r'GR3D_FREQ\s+(\d+)%', line)
            if gpu_match:
                stats['gpu_util'] = float(gpu_match.group(1))
            
            # ========== 解析内存 ==========
            # RAM 1600/7451MB
            ram_match = re.search(r'RAM\s+(\d+)/(\d+)MB', line)
            if ram_match:
                stats['ram_used_mb'] = float(ram_match.group(1))
                stats['ram_total_mb'] = float(ram_match.group(2))
                if stats['ram_total_mb'] > 0:
                    stats['ram_avail_percent'] = 100.0 * (1 - stats['ram_used_mb'] / stats['ram_total_mb'])
            
            # ========== 解析功耗 ==========
            # Orin Nano 格式: VDD_IN 3103mW/3103mW (当前值/平均值)
            # 我们取当前值（第一个数字）
            power_patterns = [
                r'VDD_IN\s+(\d+)mW',              # VDD_IN 3103mW/3103mW
                r'POM_5V_IN\s+(\d+)mW',           # 另一种格式
                r'VDD_CPU_GPU_CV\s+(\d+)mW',      # CPU+GPU 功耗
            ]
            
            # 优先获取 VDD_IN（总功耗）
            for pattern in power_patterns:
                power_match = re.search(pattern, line, re.IGNORECASE)
                if power_match:
                    stats['power_mw'] = float(power_match.group(1))
                    break
            
            # 如果 tegrastats 没有功耗信息，尝试从系统文件读取
            if stats['power_mw'] == 0.0:
                stats['power_mw'] = self._read_power_from_sysfs()
            
            # ========== 解析 CPU 利用率 ==========
            # CPU [0%@1510,0%@729,1%@729,0%@729,0%@729,0%@729]
            cpu_match = re.search(r'CPU\s+\[([^\]]+)\]', line)
            if cpu_match:
                cpu_str = cpu_match.group(1)
                cpu_utils = re.findall(r'(\d+)%@', cpu_str)
                if cpu_utils:
                    stats['cpu_util'] = sum(float(u) for u in cpu_utils) / len(cpu_utils)
            
            self.last_stats = stats
            
        except Exception as e:
            print(f"解析 tegrastats 输出失败: {e}")
        
        return stats


def test_parser():
    """测试解析器"""
    parser = TegrastatsParser(use_sudo=True)
    
    print("=" * 60)
    print("测试1: 解析 Orin Nano 实际输出格式")
    print("=" * 60)
    
    # Orin Nano 实际 sudo 输出
    test_line = "04-20-2024 11:53:54 RAM 1600/7451MB (lfb 800x4MB) SWAP 0/3725MB (cached 0MB) CPU [0%@1510,0%@729,1%@729,0%@729,0%@729,0%@729] EMC_FREQ 0%@204 GR3D_FREQ 0%@[305,0] VIC_FREQ 115 APE 200 CV0@-256C CPU@40.562C SOC2@39.531C SOC0@39.062C CV1@-256C GPU@41.375C tj@41.375C SOC1@39.25C CV2@-256C VDD_IN 3103mW/3103mW VDD_CPU_GPU_CV 489mW/489mW VDD_SOC 1059mW/1059mW"
    
    stats = parser.parse_output(test_line)
    print(f"输入: {test_line[:80]}...")
    print(f"\n解析结果:")
    print(f"  GPU 利用率: {stats['gpu_util']}%")
    print(f"  内存使用: {stats['ram_used_mb']}/{stats['ram_total_mb']} MB")
    print(f"  可用内存: {stats['ram_avail_percent']:.1f}%")
    print(f"  功耗: {stats['power_mw']} mW")
    print(f"  CPU 利用率: {stats['cpu_util']:.1f}%")
    
    print("\n" + "=" * 60)
    print("测试2: 实时获取数据 (需要 sudo 权限)")
    print("=" * 60)
    
    stats = parser.get_stats_once()
    if stats:
        print(f"实时数据:")
        print(f"  GPU 利用率: {stats['gpu_util']}%")
        print(f"  内存使用: {stats['ram_used_mb']}/{stats['ram_total_mb']} MB")
        print(f"  可用内存: {stats['ram_avail_percent']:.1f}%")
        print(f"  功耗: {stats['power_mw']} mW")
        print(f"  CPU 利用率: {stats['cpu_util']:.1f}%")
    else:
        print("无法获取实时数据")
    
    print("\n" + "=" * 60)
    print("测试3: 检查功耗传感器路径")
    print("=" * 60)
    print(f"找到的功耗传感器: {parser.power_paths if parser.power_paths else '无'}")


if __name__ == '__main__':
    test_parser()
