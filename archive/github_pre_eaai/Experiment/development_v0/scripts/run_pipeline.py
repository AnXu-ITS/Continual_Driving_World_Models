"""运行完整管线（toy env 开发阶段）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.pipeline import run_pipeline

if __name__ == "__main__":
    cfg = Config.from_yaml(Path(__file__).resolve().parents[1] / "config" / "default.yaml")
    res = run_pipeline(cfg, seed=0)
    print("=== step1 最小验证 ===")
    print(res["step1"])
    print("=== 可辨识性 ===")
    print(res["identifiability"])
    print("=== 主比较（旧情境上 Reservoir vs FIFO）===")
    for order, r in res["main_comparison"].items():
        print(f"  {order}: reservoir E={r['reservoir']['E']:.3f} S={r['reservoir']['S']:.3f} | "
              f"fifo E={r['fifo']['E']:.3f} S={r['fifo']['S']:.3f}")
    print("=== 候选排序诊断 ===")
    print(res["ranking_diagnostic"])
