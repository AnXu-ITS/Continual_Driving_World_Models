"""同样本预测充分性诊断（正式前检查 A，§3.3）。

在**同一组开发、episode 隔离的测试样本与相同预测目标**上，比较四个预测器的概率评分
与均值轨迹误差，回答"历史相对当前状态是否提供额外预测信息"，并区分 NLL 改善来自
均值轨迹还是方差。

预测器（使用相同架构 WorldModel 与相同容量，仅输入不同）：
1. current_state：markov（每步 h=0），只依赖当前观测+动作 → 检查当前状态是否已足够。
2. history：与部署一致的历史编码（burn_in=history_steps）→ 检查历史提供多少额外信息。
3. labeled：history + regime one-hot（仅诊断信息缺失，不进主实验）。
4. fixed_ref：delta=0（预测 next=current，单位方差）→ 检查模型是否至少学到有效预测。

输出：results/predictive_adequacy.csv（每模型一行）+ 结论打印。
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config                                     # noqa: E402
from src.env.toy_env import RampMergeEnv, OBS_DIM, ACT_DIM         # noqa: E402
from src.model.world_model import WorldModel, conditional_nll, LEARNED_DIMS  # noqa: E402
from src.training.data import collect_transitions, group_by_episode, episodes_to_segments  # noqa: E402

VT, VL = LEARNED_DIMS  # (4, 6)


def _markov_nll(model, obs, act):
    """每步 h=0 的单步 NLL（只在学习维上），即"当前状态"预测器。"""
    B, T = act.shape[0], act.shape[1]
    total = torch.zeros(())
    n = 0
    for t in range(T):
        h = torch.zeros(B, model.hidden, device=obs.device)
        _, mean_raw, logstd = model.transition(h, obs[:, t], act[:, t])
        mean_n = model._norm(mean_raw)
        target_n = model._norm(obs[:, t + 1])
        inv_var = torch.exp(-2 * logstd[:, LEARNED_DIMS])
        mse = (target_n[:, LEARNED_DIMS] - mean_n[:, LEARNED_DIMS]) ** 2 * inv_var
        nll = 0.5 * (mse + 2 * logstd[:, LEARNED_DIMS] + np.log(2 * np.pi))
        total = total + nll.mean()
        n += 1
    return total / max(1, n)


def _history_nll(model, obs, act, burn_in):
    return conditional_nll(model, obs, act, burn_in=burn_in, dims=LEARNED_DIMS)


@torch.no_grad()
def _mean_error(model, samples, use_history: bool, burn_in: int):
    """部署均值轨迹在物理单位(m/s)下的 per-dim RMSE/MAE + 预测 std 摘要 + min_std 命中率。
    samples: list[(obs_np, act_np)]"""
    scale = model.obs_scale.cpu().numpy()[[VT, VL]]
    rmse = np.zeros(2); mae = np.zeros(2); n = 0
    sigma_sum = np.zeros(2); hit = 0; hit_n = 0
    for obs_np, act_np in samples:
        obs = torch.as_tensor(obs_np[None], dtype=torch.float32)
        act = torch.as_tensor(act_np[None], dtype=torch.float32)
        h = torch.zeros(1, model.hidden)
        for t in range(act.shape[1]):
            if use_history:
                h, mean_raw, logstd = model.transition(h, obs[:, t], act[:, t])
            else:
                h, mean_raw, logstd = model.transition(torch.zeros_like(h), obs[:, t], act[:, t])
            if t < burn_in:
                continue
            mean_n = model._norm(mean_raw)
            target_n = model._norm(obs[:, t + 1])
            err = (target_n[:, [VT, VL]] - mean_n[:, [VT, VL]]).cpu().numpy()[0] * scale
            rmse += err ** 2
            mae += np.abs(err)
            n += 1
            sig = torch.exp(logstd[:, [VT, VL]]).cpu().numpy()[0] * scale
            sigma_sum += sig
            hit += int(np.all(logstd[:, [VT, VL]].cpu().numpy()[0] <= np.log(model.min_std) + 1e-6))
            hit_n += 1
    if n == 0:
        return [np.nan] * 2, [np.nan] * 2, [np.nan] * 2, np.nan
    return (np.sqrt(rmse / n), mae / n, sigma_sum / n, hit / max(1, hit_n))


def _delta0_nll(model, segs):
    """fixed_ref：delta=0（next=current，单位方差），只在学习维上。"""
    total = 0.0; n = 0
    for s in segs:
        obs_n = model._norm(torch.as_tensor(s.obs, dtype=torch.float32))
        for t in range(s.act.shape[0]):
            cur = obs_n[t, LEARNED_DIMS]
            nxt = obs_n[t + 1, LEARNED_DIMS]
            total += float(torch.sum(0.5 * ((nxt - cur) ** 2 + np.log(2 * np.pi))).item())
            n += 2
    return total / max(1, n)


def main():
    cfg = Config.from_yaml(ROOT / "config" / "default.yaml")
    seed = 0
    steps = 2000
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    env = RampMergeEnv(max_steps=cfg.env.max_episode_steps)

    eps = [(ep, 0) for ep in group_by_episode(collect_transitions(env, "A", steps, rng, env.max_steps))] \
        + [(ep, 1) for ep in group_by_episode(collect_transitions(env, "B", steps, rng, env.max_steps))]
    rng.shuffle(eps)
    n_tr = int(len(eps) * cfg.identifiability.train_ratio)
    tr, te = eps[:n_tr], eps[n_tr:]
    tr_segs = [(s, lab) for ep, lab in tr for s in episodes_to_segments([ep], rng, cfg.training.seq_len)]
    te_segs = [(s, lab) for ep, lab in te for s in episodes_to_segments([ep], rng, cfg.training.seq_len)]
    # Legacy equal-length diagnostic: explicitly excludes padded tails; primary audit keeps them.
    print("legacy_full_window_only: excluded train/test tails",
          sum(not s.valid.all() for s, _ in tr_segs), sum(not s.valid.all() for s, _ in te_segs))
    tr_segs = [(s, lab) for s, lab in tr_segs if s.valid.all()]
    te_segs = [(s, lab) for s, lab in te_segs if s.valid.all()]
    te_only = [s for s, _ in te_segs]
    burn_in = min(cfg.env.history_steps, cfg.training.seq_len - 1)
    epochs = max(1, cfg.training.updates_per_phase // 20)

    def train(model, samples, markov: bool):
        opt = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
        for _ in range(epochs):
            idx = rng.integers(0, len(samples), size=cfg.training.batch_size)
            obs = torch.as_tensor(np.stack([samples[i][0] for i in idx]), dtype=torch.float32)
            act = torch.as_tensor(np.stack([samples[i][1] for i in idx]), dtype=torch.float32)
            loss = _markov_nll(model, obs, act) if markov else _history_nll(model, obs, act, burn_in)
            opt.zero_grad(); loss.backward(); opt.step()

    def concat_label(s, lab):
        oh = np.zeros((s.obs.shape[0], 2), dtype=np.float32); oh[:, lab] = 1.0
        return (np.concatenate([s.obs, oh], axis=1), s.act)

    # 1) history（部署一致）
    m_hist = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    train(m_hist, [(s.obs, s.act) for s, _ in tr_segs], markov=False)
    # 2) current_state（markov）
    m_mark = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    train(m_mark, [(s.obs, s.act) for s, _ in tr_segs], markov=True)
    # 3) labeled 上界
    tr_l = [concat_label(s, lab) for s, lab in tr_segs]
    te_l = [concat_label(s, lab) for s, lab in te_segs]
    m_lab = WorldModel(OBS_DIM + 2, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    train(m_lab, tr_l, markov=False)

    def batch(segs):
        return (torch.as_tensor(np.stack([x[0] for x in segs]), dtype=torch.float32),
                torch.as_tensor(np.stack([x[1] for x in segs]), dtype=torch.float32))

    obs_te, act_te = batch([(s.obs, s.act) for s in te_only])
    obs_lte, act_lte = batch(te_l)

    with torch.no_grad():
        nll_hist = float(_history_nll(m_hist, obs_te, act_te, burn_in).item())
        nll_mark = float(_markov_nll(m_mark, obs_te, act_te).item())
        nll_lab = float(_history_nll(m_lab, obs_lte, act_lte, burn_in).item())
    nll_d0 = _delta0_nll(m_hist, te_only)

    te_tuples = [(s.obs, s.act) for s in te_only]
    rmse_h, mae_h, sig_h, hit_h = _mean_error(m_hist, te_tuples, use_history=True, burn_in=burn_in)
    rmse_m, mae_m, sig_m, hit_m = _mean_error(m_mark, te_tuples, use_history=False, burn_in=0)
    rmse_l, mae_l, sig_l, hit_l = _mean_error(m_lab, te_l, use_history=True, burn_in=burn_in)

    # 解释（§3.3）
    hist_imp = nll_d0 - nll_hist
    mark_imp = nll_d0 - nll_mark
    lab_imp = nll_d0 - nll_lab
    gap = nll_hist - nll_lab
    hist_vs_mark = nll_mark - nll_hist
    if not (nll_lab < nll_d0 - 1e-3):
        concl = "BROKEN：连带标签上界都未学会有效预测，先修数据/模型/表达力。"
    elif lab_imp > 0 and gap > 0.5 * lab_imp:
        concl = "部分可观测：带标签上界显著更好，历史不足以完全区分 A/B。"
    elif mark_imp > 1e-3 and hist_vs_mark > 1e-3:
        concl = "历史有效：历史相对当前状态在同样本上降低 NLL。"
    elif mark_imp > 1e-3 and hist_vs_mark <= 1e-3:
        concl = "当前状态已足够：历史不提供额外预测信息（one-step 条件层面；不把历史增益设为必过条件）。"
    else:
        concl = "证据不足：无法据当前数据区分上述情形。"

    rows = [
        ["model", "nll_learned", "rmse_vt_ms", "rmse_vl_ms", "mae_vt_ms", "mae_vl_ms",
         "sigma_mean_vt_ms", "sigma_mean_vl_ms", "min_std_hit_rate", "n_test_segments"],
        ["fixed_delta0", f"{nll_d0:.4f}", "", "", "", "", "", "", "", str(len(te_only))],
        ["current_state", f"{nll_mark:.4f}", f"{rmse_m[0]:.4f}", f"{rmse_m[1]:.4f}",
         f"{mae_m[0]:.4f}", f"{mae_m[1]:.4f}", f"{sig_m[0]:.4f}", f"{sig_m[1]:.4f}",
         f"{hit_m:.3f}", str(len(te_only))],
        ["history", f"{nll_hist:.4f}", f"{rmse_h[0]:.4f}", f"{rmse_h[1]:.4f}",
         f"{mae_h[0]:.4f}", f"{mae_h[1]:.4f}", f"{sig_h[0]:.4f}", f"{sig_h[1]:.4f}",
         f"{hit_h:.3f}", str(len(te_only))],
        ["labeled_upper", f"{nll_lab:.4f}", f"{rmse_l[0]:.4f}", f"{rmse_l[1]:.4f}",
         f"{mae_l[0]:.4f}", f"{mae_l[1]:.4f}", f"{sig_l[0]:.4f}", f"{sig_l[1]:.4f}",
         f"{hit_l:.3f}", str(len(te_only))],
    ]
    out = ROOT / "results" / "predictive_adequacy.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    print(f"saved {out}")
    print(f"nll  fixed_delta0={nll_d0:.4f}  current_state={nll_mark:.4f}  "
          f"history={nll_hist:.4f}  labeled_upper={nll_lab:.4f}")
    print(f"improvement: markov={mark_imp:+.4f}  history={hist_imp:+.4f}  labeled={lab_imp:+.4f}")
    print(f"history_vs_current = {hist_vs_mark:+.4f}   gap(history-labeled) = {gap:+.4f}")
    print(f"min_std_hit_rate: markov={hit_m:.3f} history={hit_h:.3f} labeled={hit_l:.3f}")
    print("结论:", concl)


if __name__ == "__main__":
    main()
