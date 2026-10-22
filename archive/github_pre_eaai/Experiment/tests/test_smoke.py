"""冒烟测试：核心模块可导入、toy env 可跑、四臂与审计可执行（不依赖 SUMO）。"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Config
from src.env.toy_env import RampMergeEnv, InitCondition, OBS_DIM, ACT_DIM
from src.model.world_model import WorldModel
from src.model.planner import Planner
from src.training.trainer import collect_phase, train_arm
from src.eval.audit_matrix import compute_audit


def test_env_response_differs():
    assert RampMergeEnv.response_differs("A", InitCondition(), (0.0, 1.5))


def test_world_model_rollout_shape():
    m = WorldModel(OBS_DIM, ACT_DIM, hidden=32)
    env = RampMergeEnv()
    obs = env.reset("A")
    pred = m.rollout(obs, np.zeros((10, 1), dtype=np.float32))
    assert pred.shape == (11, OBS_DIM)


def test_train_and_audit_smoke():
    cfg = Config()
    cfg.model.hidden = 32
    cfg.training.updates_per_phase = 5
    cfg.eval.steps_per_phase = 300
    cfg.eval.n_test_episodes_per_regime = 4
    cfg.buffers.capacity_bytes = 30_000
    env = RampMergeEnv(max_steps=60)
    rng = np.random.default_rng(0)
    stream = [collect_phase(env, r, cfg.eval.steps_per_phase, rng, cfg.env.max_episode_steps)
              for r in "AB"]
    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=32)
    checkpoints, audits = train_arm("reservoir", model, stream, cfg, 0)
    assert len(checkpoints) == 2
    audit = compute_audit(checkpoints, ["A", "B"], model, planner, env, cfg, 0)
    assert audit.E.shape == (2, 2) and audit.S.shape == (2, 2)
    assert audit.E_free.shape == (2, 2)


if __name__ == "__main__":
    test_env_response_differs()
    test_world_model_rollout_shape()
    test_train_and_audit_smoke()
    print("smoke tests passed")
