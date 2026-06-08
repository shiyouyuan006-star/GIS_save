# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulation import run_simulation

def main():
    print("#" * 60)
    print("  植物光合作用过程模拟与可视化分析")
    print("  C3 vs C4 光响应曲线比较")
    print("#" * 60)
    print()
    print("=" * 60)
    print("第一步：运行光合作用光响应模拟")
    print("=" * 60)
    results = run_simulation()
    print()
    print("=" * 60)
    print(f"图片: c3_co2_light_response.png, c3_temp_light_response.png")
    print(f"     c4_co2_light_response.png, c4_temp_light_response.png")
    print("=" * 60)

if __name__ == "__main__":
    main()
