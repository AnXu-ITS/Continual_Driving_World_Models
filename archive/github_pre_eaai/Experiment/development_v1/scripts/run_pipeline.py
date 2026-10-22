"""运行步骤 1–3（toy env 开发阶段）：最小验证 → 可辨识性 → 开发冻结。"""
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
    r = res["identifiability"]
    print(f"NLL 无标签: {r.nll_unlabeled:.4f} | 带标签上界: {r.nll_labeled_upper:.4f} | gap: {r.gap:.4f}")
    print(f"labeled_learned={r.labeled_learned} unlabeled_learned={r.unlabeled_learned} cue_helps={r.cue_helps}")
    print(f"判定: {r.verdict}")
    print("=== 冻结 ===")
    print(res["note"])
