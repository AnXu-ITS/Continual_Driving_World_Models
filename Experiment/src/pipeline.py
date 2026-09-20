"""实验编排：§11.3 步骤 1–3（最小验证 → 可辨识性 → 开发冻结）。

主比较与排序审计见 `scripts/run_full_experiment.py`（含共同预训练与主检查点诊断）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import Config
from .env.toy_env import RampMergeEnv, InitCondition, OBS_DIM, ACT_DIM
from .model.world_model import WorldModel, conditional_nll
from .model.planner import Planner
from .training.trainer import collect_phase
from .training.identifiability import run_identifiability
from .model.buffer import to_masked_batch


def step1_min_validation(env: RampMergeEnv, cfg: Config) -> dict:
    """§11.3 步骤1：真实动作响应、模型可学、预测实际影响动作。"""
    resp_diff = RampMergeEnv.response_differs("A", InitCondition(), (0.0, 1.5))
    rng = np.random.default_rng(0)
    segs = collect_phase(env, "A", 800, rng, cfg.env.max_episode_steps)
    assert segs, "采集不到 segment，检查 seq_len 与数据量"
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden)
    burn_in = min(cfg.env.history_steps, cfg.training.seq_len - 1)

    def loss_on(subset):
        obs, act, mask = to_masked_batch(subset)
        return conditional_nll(model, torch.as_tensor(obs, dtype=torch.float32),
                               torch.as_tensor(act, dtype=torch.float32), burn_in=burn_in, valid_mask=mask).item()

    loss0 = loss_on(segs[:8])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    for _ in range(50):
        idx = rng.integers(0, len(segs), size=16)
        obs, act, mask = to_masked_batch([segs[i] for i in idx])
        loss = conditional_nll(model, torch.as_tensor(obs, dtype=torch.float32),
                               torch.as_tensor(act, dtype=torch.float32), burn_in=burn_in, valid_mask=mask)
        opt.zero_grad(); loss.backward(); opt.step()
    loss1 = loss_on(segs[:8])

    planner = Planner(cfg.planner, tailgate_m=env.tailgate_m)
    obs0 = env.reset("A")
    idx1, _ = planner.plan(model, obs0)
    idx2, _ = planner.plan(model, obs0 * (np.random.default_rng(1).normal(1, 0.1, obs0.shape)))
    return {"response_differs": resp_diff, "nll_before": loss0, "nll_after": loss1,
            "learns": loss1 < loss0, "action_changes_with_pred": idx1 != idx2}


def run_pipeline(cfg: Config | None = None, seed: int = 0) -> dict:
    cfg = cfg or Config()
    env = RampMergeEnv(max_steps=cfg.env.max_episode_steps)

    s1 = step1_min_validation(env, cfg)
    ident = run_identifiability(env, cfg, seed)
    # 开发冻结：把默认配置落盘（正式运行必须用该冻结版本，不再按测试结果改）
    exp_dir = Path(__file__).resolve().parents[1]
    # Diagnostic execution must never rewrite the formal protocol.
    from datetime import datetime, timezone
    out = exp_dir / "runs" / ("legacy_pipeline_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f"))
    out.mkdir(parents=True, exist_ok=False)
    cfg.freeze(out / "development_config.json")

    return {"step1": s1, "identifiability": ident,
            "note": "主比较请运行 scripts/run_full_experiment.py --env toy|sumo [--formal]"}
