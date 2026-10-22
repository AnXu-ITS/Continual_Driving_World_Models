"""可辨识性诊断（§7.5 前置 gate）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.env.toy_env import RampMergeEnv
from src.training.identifiability import run_identifiability

if __name__ == "__main__":
    cfg = Config.from_yaml(Path(__file__).resolve().parents[1] / "config" / "default.yaml")
    report = run_identifiability(RampMergeEnv(max_steps=cfg.env.max_episode_steps), cfg, seed=0)
    print(f"NLL 无标签: {report.nll_unlabeled:.3f}")
    print(f"NLL 带标签上界: {report.nll_labeled_upper:.3f}")
    print(f"NLL 无标签(无响应线索): {report.nll_unlabeled_no_cue:.3f}")
    print(f"NLL 无标签(已有响应线索): {report.nll_unlabeled_has_cue:.3f}")
    print(f"gap(不可辨识信息量): {report.gap:.3f}")
    print(f"判定: {report.verdict}")
