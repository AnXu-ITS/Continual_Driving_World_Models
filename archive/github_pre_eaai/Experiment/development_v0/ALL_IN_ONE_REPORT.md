# 循环交互变化下，预测保持 vs 决策保持 —— 全阶段实验 All-in-One 报告

> **依据**：`../TIV_Evidence_Synthesis_and_Driving_Experiment_Plan.md` §7–§9 单一实验设计
> **定位**：narrative survey「Continual Learning for World Models in Autonomous Driving」的受控实证案例（G2 检验）；**不是**独立方法论文、不是新安全算法、不是新 OaK 架构。
> **状态**：设计 + 可运行代码 + toy/SUMO 演示规模主比较（已出图）；正式主比较尚未执行。
> **本文档 = 设计 + 代码 + 决策日志 + 各阶段报告 的单一汇总。**

---

## 目录

- [Part 0 研究定位与预登记目标](#part-0-研究定位与预登记目标)
- [Part 1 实验设计](#part-1-实验设计)
- [Part 2 代码](#part-2-代码)
- [Part 3 决策日志（含发现的 bug 与修复）](#part-3-决策日志)
- [Part 4 各阶段实验报告](#part-4-各阶段实验报告)
- [Part 5 下一步](#part-5-下一步)

---

## Part 0 研究定位与预登记目标

### 0.1 一句话目标

同一动作条件驾驶世界模型在连续更新后，如果旧情境（regime）预测损失更低，它是否也会更正确地选择并线动作？两种判断在哪些条件下相符或不同？

### 0.2 预登记的三个比较

| # | 比较 | 内容 |
|---|---|---|
| 主行为比较 | B 学习结束、A 尚未重新学习时 | Reservoir-Replay 与 Recent-FIFO 在旧 A 上「完成并线且无预定义违例」概率的配对差 |
| 对应预测比较 | 同一 checkpoint、同一旧情境 | 多步负对数似然（NLL）的配对差 |
| 机制诊断 | 候选动作排序是否被保留 | §8.3 `R_k(h)` |

### 0.3 结论纪律

- 可同向、反向、一项改善另一项不变；数据不支持方向时写「不确定」。
- 不把「不显著」称作「脱节已证明」。
- toy 与 SUMO 演示规模 S 均为演示用途，不代表真实部署结果。

---

## Part 1 实验设计

### 1.1 场景：反应式匝道并线（SUMO + TraCI）

- 首选 **SUMO + TraCI 对象状态实验**（工程选择，不声称比其它模拟器更真实）。
- 固定一类匝道并线几何；独立车辆初始状态 + 交通随机性。
- 验证范围 = 该场景族，非跨城市驾驶。
- **只改变一项机制**：主路车对自车并线意图的响应规律。
  - **A（yield）**：更倾向在可行范围内减速让出间隙。
  - **B（no-yield）**：更倾向保持行驶、不主动让出同样间隙。
  - 两者保留相同车辆物理、基础跟驰/安全规则、交通规模、任务目标；**不能让 B 故意撞击自车制造退化**。
- 响应必须取决于自车当前位置、相对运动、并线行为（不能靠固定日志轨迹替换）。
- 顺序：主 `A→B→A`；反向 `B→A→B`；平稳对照 `A→A→A`。

**两个实现**（`src/env/`）：
- `toy_env.py`：确定性对象状态匝道并线（无 SUMO，用于开发/单元测试/可辨识性诊断）。
- `sumo_scenario.py`：SUMO + TraCI（生产，含 §9 安全层审计）。

**情境响应模型**（`regimes.py`，A/B 唯一差异）：

```python
REGIMES = {
    "A": RegimeParams(yield_gain=1.2, headway_gain=0.5),   # yield
    "B": RegimeParams(yield_gain=0.0, headway_gain=0.5),   # no_yield
}
# 主路车加速度 = 基础跟驰（两情境一致） + 让行项（仅 A 非零、且自车有意图+间隙不足时触发）
```

### 1.2 世界模型：小型、动作条件、可持久更新

接口：`p̂_θk(s_{t+1:t+H} | h_t, u_{t:t+H-1})`

- 观测：自车与局部相关车辆的位置、速度、车道、相对距离、公开道路几何。
- 无相机训练、无真实传感器噪声建模（对象状态由模拟器提供）。
- 骨干：**GRU + MLP** 轻量概率动力学模型（递归单步预测 + 多步展开）。
- 起始开发参数：2s 历史、~3s 预测、0.2s 步长、128–256 维循环状态。
- 持久化：权重/优化器/经验记忆跨阶段保留；循环隐藏状态每 episode 按同一规则重置。
- **学习器不接收** regime ID / 切换时刻 / 全局时间 / 文件名 / 随机种子。

**观测布局（ego 相对坐标，有界）**：

| 索引 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| 含义 | `x_e`(里程) | `v_e` | `l_e` | `gap_trail=x_e−x_trail` | `v_trail` | `gap_lead=x_lead−x_e` | `v_lead` | `intent` |

> 设计要点：`gap_trail`/`gap_lead` 有界（±几十米），避免绝对位置无界导致归一化失配。

### 1.3 四臂对照（§7.6）

| 方法 | 更新方式 | 研究问题 |
|---|---|---|
| Frozen | 初始情境训练后冻结全部预测权重 | 原知识多大直接迁移；无后续学习的参照 |
| Sequential | 只按固定配额训练当前已到数据，不维护历史回放 | 朴素更新如何影响当前与旧情境 |
| Recent-FIFO | 固定容量近期窗口回放 | 偏重当前机制是否加快适应、丢失可复现历史 |
| Reservoir-Replay | 同容量历史蓄水池回放 | 保留长期覆盖是否改善历史预测/决策 |

**公平性约束**：四臂相同模型、初始化、训练更新数、minibatch、当前/回放抽样比例、存储字节预算、规划预算。每顺序初始模型在首个情境共同预训练；顺序内所有方法从同一训练种子 checkpoint 分叉。

### 1.4 数据流与规划接口（§7.7–§7.8）

- 固定数据来源：四臂用相同、按时间到达的真实仿真交互流训练。
- 采集策略独立于被比较的 WM（覆盖等待/缓行/并入）；只依赖当前+过去可见信息，不读未来。
- **固定规划器**：公共候选轨迹评分器/MPC。候选集、时域、代价、风险项、约束、回退逻辑全部相同；每次调用当前模型预测候选结果，执行首个控制段后重规划。不训练 actor；不偷调真实模拟器。

### 1.5 评价（§8）

**审计矩阵**：`E_{k,j}=E[ℓ(M_k; D_j^test)]`（多步 NLL）、`S_{k,j}=Pr(完成并线且无预定义违例 | M_k, P, E_j)`。
关键纪律：**必须在返回 A 并重新训练之前测试 A**。

**主/次指标**：
- 主行为：B 学完、A 未重学时 Reservoir vs FIFO 在旧 A 上 S 的配对差。
- 主预测：同一 checkpoint、同一旧情境上多步 NLL 配对差。
- 历史下降基线：`F^E=E_k−E_τ`、`F^S=S_τ−S_k`。
- 还报告：当前适应曲线、碰撞/违例分项、超时、效率、舒适性。

**候选排序诊断**：`û_k=argmin_u ĉ_k(h,u)`，`R_k(h)=c_env(h,û_k)−min_u c_env(h,u)`。
只在留出决策状态做少量独立分支审计；所有分支 = 测试侧审计，不回流训练。

**样本规范**：正式规模 5 独立种子 × 2 顺序 × 每情境 100–200 独立测试初始条件；分层（训练种子 / 场景根 / 环境随机性）。

### 1.6 SUMO 两项必须审计（§9）

- **§9.1 安全层兜底**：固定所有方法安全设置；记录规划请求、实际执行动作、命令被约束/拒绝次数、碰撞处理、teleport/removal。
- **§9.2 保存状态 ≠ 完整反事实起点**：首选固定输入 + 软件版本，从 episode 起点重放相同动作前缀至分叉时刻；先测「相同前缀 + 相同后续命令」可复现，再做「相同前缀 + 不同命令」审计。

### 1.7 执行顺序（§11.3）

| 步骤 | 完成物 | gate |
|---|---|---|
| 1 | 环境 + 模型最小验证 | 真实动作响应、可学习、预测实际影响动作 |
| 2 | 可辨识性诊断 | 历史足以支持预测 |
| 3 | 开发冻结 | 参数/主比较/测试拆分不再变 |
| 4 | 正式主比较 | 评估不回流、更新实际累积 |
| 5 | 候选排序审计 + 分层 + 成本 | 相同前缀复现通过 |
| 6 | 合并写作（正文 1–1.5 页） | 不扩大到视觉 WM / 道路安全 |

---

## Part 2 代码

> 完整源码在 `Experiment/`；以下为核心文件全文 + 大型文件（sumo_scenario.py 等）接口与关键方法。

### 2.1 `config/default.yaml`（全文）

```yaml
env:
  name: "toy_ramp_merge"
  history_steps: 10                # 2s @ 0.2s
  prediction_steps: 15             # 3s @ 0.2s
  dt: 0.2
  max_episode_steps: 150
  regime_a: "yield"
  regime_b: "no_yield"

model:
  hidden: 192
  obs_noise: 0.0
  min_std: 0.05
  share_ego_kinematics: true

training:
  seed: 0
  lr: 1e-3
  batch_size: 64
  updates_per_phase: 2000
  current_replay_ratio: 1.0
  seq_len: 25
  replay_capacity_bytes: 1_000_000

buffers:
  fifo_capacity: 4000
  reservoir_capacity: 4000

planner:
  horizon: 15
  n_candidates: 7
  accel_set: [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
  cost_w_safety: 1.0
  cost_w_comfort: 0.1
  cost_w_goal: 0.5
  violation_tailgate_m: 3.0
  violation_merge_timeout: 60

eval:
  n_seeds: 5
  orders: ["ABA", "BAB", "AAA"]
  n_test_episodes_per_regime: 150
  steps_per_phase: 20000
  stratify: ["initial_gap", "relative_speed", "time_margin"]
  audit_repeats_per_candidate: 10
  reproducibility_prefix: "same"

identifiability:
  train_ratio: 0.8
  labeled_upper_bound_only: true
  stratify_no_cue: true
```

### 2.2 `src/env/regimes.py`（全文）

```python
from dataclasses import dataclass

@dataclass
class RegimeParams:
    yield_gain: float      # 自车进入意图区后，主路车对间隙不足的减速响应强度
    headway_gain: float = 0.5
    max_decel: float = 3.0
    max_accel: float = 2.0
    desired_speed: float = 15.0

REGIMES = {
    "A": RegimeParams(yield_gain=1.2, headway_gain=0.5),
    "B": RegimeParams(yield_gain=0.0, headway_gain=0.5),
}

def main_lane_accel(regime, gap_to_ego, ego_merge_intent, headway_to_front, speed):
    p = REGIMES[regime]
    follow = p.headway_gain * (headway_to_front - _desired_headway(speed))
    yield_term = 0.0
    if ego_merge_intent > 0.5 and gap_to_ego < _yield_zone_m(speed):
        yield_term = -p.yield_gain * ego_merge_intent * (1.0 - gap_to_ego / _yield_zone_m(speed))
    accel = follow + yield_term
    return float(min(max(accel, -p.max_decel), p.max_accel))

def _desired_headway(speed): return 1.6 * speed + 4.0
def _yield_zone_m(speed):   return 2.0 * speed + 6.0
```

### 2.3 `src/env/toy_env.py`（核心全文，ego 相对观测版）

```python
OBS_NAMES = ["x_e", "v_e", "l_e", "gap_trail", "v_trail", "gap_lead", "v_lead", "merge_intent"]
OBS_DIM = 8; ACT_DIM = 1
I_XE, I_VE, I_LE, I_XT, I_VT, I_XL, I_VL, I_INTENT = range(OBS_DIM)

DT = 0.2; TAILGATE_M = 3.0; APPROACH_M = 10.0; VMAX = 25.0
MERGE_DWELL = 3; CROWD_DWELL = 4

@dataclass
class InitCondition:
    initial_gap: float = 18.0
    relative_speed: float = -2.0
    main_speed: float = 14.0
    seed: int = 0

class RampMergeEnv:
    def __init__(self, tailgate_m=TAILGATE_M, max_steps=150):
        self.tailgate_m = tailgate_m; self.max_steps = max_steps
        self.regime = "A"; self.t = 0
        self.state = np.zeros(OBS_DIM)
        self._safe_steps = 0; self._crowd_steps = 0

    @staticmethod
    def _obs(x_e, v_e, l_e, x_t, v_t, x_l, v_l, intent):
        # ego 相对坐标：gap_trail=x_e−x_trail, gap_lead=x_lead−x_e
        return np.array([x_e, v_e, l_e, x_e - x_t, v_t, x_l - x_e, v_l, intent])

    def reset(self, regime, init=None):
        self.regime = regime; init = init or InitCondition()
        self.t = 0; self._safe_steps = 0; self._crowd_steps = 0
        x_trail = init.initial_gap; x_lead = init.initial_gap + 20.0
        v_trail = v_lead = init.main_speed
        v_e = max(0.0, v_trail + init.relative_speed); x_e = 0.0
        self.state = self._obs(x_e, v_e, 0.0, x_trail, v_trail, x_lead, v_lead, 0.0)
        self._update_intent(); return self.state.copy()

    def step(self, action):
        s = self.state; a_e = float(action)
        # 从相对观测反演绝对位置
        x_e = s[I_XE]; v_e = s[I_VE]; l_e = s[I_LE]
        x_trail = x_e - s[I_XT]; v_trail = s[I_VT]
        x_lead = x_e + s[I_XL]; v_lead = s[I_VL]
        intent = s[I_INTENT]
        # 自车
        v_e = np.clip(v_e + a_e*DT, 0.0, VMAX); x_e = x_e + v_e*DT
        # 主路车（跟驰 + 让行）
        gap_to_ego = x_e - x_trail
        a_trail = regimes.main_lane_accel(self.regime, gap_to_ego, intent,
                                          x_lead - x_trail, v_trail)
        v_trail = np.clip(v_trail + a_trail*DT, 0.0, VMAX); x_trail += v_trail*DT
        # leading 巡航（两情境一致）
        v_lead = np.clip(v_lead + 0.3*(regimes.REGIMES[self.regime].desired_speed - v_lead)*DT, 0.0, VMAX)
        x_lead += v_lead*DT
        self.state = self._obs(x_e, v_e, l_e, x_trail, v_trail, x_lead, v_lead, 0.0)
        self._update_intent(); self.t += 1
        gap = x_e - x_trail; gap_lead = x_lead - x_e
        info = {"regime": self.regime, "collision": False, "tailgate": False,
                "merged": False, "timeout": False, "gap": gap}
        speed_ok = 0.6*v_trail <= v_e <= 1.5*v_trail
        safe = (gap >= self.tailgate_m) and (gap_lead >= self.tailgate_m) and speed_ok and (intent > 0.5)
        self._safe_steps = self._safe_steps + 1 if safe else 0
        crowd = (0.0 <= gap < self.tailgate_m) and (intent > 0.5)
        self._crowd_steps = self._crowd_steps + 1 if crowd else 0
        if self._safe_steps >= MERGE_DWELL and self.state[I_LE] < 1.0:
            self.state[I_LE] = 1.0; info["merged"] = True
        elif self._crowd_steps >= CROWD_DWELL:
            info["tailgate"] = True
        elif x_e >= x_lead - 0.5:
            info["collision"] = True
        if self.t >= self.max_steps: info["timeout"] = True
        done = info["merged"] or info["collision"] or info["tailgate"] or info["timeout"]
        return self.state.copy(), done, info

    def _update_intent(self):
        s = self.state
        self.state[I_INTENT] = 1.0 if (s[I_LE] < 1.0 and (-s[I_XT]) < APPROACH_M) else 0.0

    def set_state(self, state, regime, t=0):
        self.state = np.asarray(state, float).copy(); self.regime = regime; self.t = t
        self._update_intent()

    @staticmethod
    def response_differs(regime, init, actions, n_steps=40):
        trajs = []
        for a in actions:
            env = RampMergeEnv(); env.reset(regime, init); xs = []
            for _ in range(n_steps):
                _, done, _ = env.step(a)
                xs.append(env.state[I_VT])   # trail 速度轨迹（让行响应）
                if done: break
            trajs.append(np.array(xs))
        min_len = min(len(t) for t in trajs)
        return bool(np.max(np.abs(trajs[0][:min_len] - trajs[1][:min_len])) > 1e-3)

def collection_policy(obs, rng):
    gap = obs[I_XT]          # gap_trail = x_e − x_trail
    intent = obs[I_INTENT]
    if intent > 0.5:
        if gap < -2.5 * TAILGATE_M:     # 自车落后 trailing 太远 → 加速接近
            return float(rng.choice([1.0, 1.5]))
        return float(rng.choice([0.0, 0.3]))
    return float(rng.choice([0.5, 1.0, 1.5]))
```

### 2.4 `src/model/world_model.py`（全文，含运动学先验）

```python
class WorldModel(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=192, min_std=0.05,
                 obs_mean=None, obs_scale=None, ego_kinematic=True, dt=0.2, vmax=25.0):
        super().__init__()
        self.obs_dim = obs_dim; self.act_dim = act_dim
        self.hidden = hidden; self.min_std = min_std
        self.ego_kinematic = ego_kinematic; self.dt = dt; self.vmax = vmax
        if obs_mean is None:
            obs_mean = np.zeros(obs_dim, np.float32); obs_scale = np.ones(obs_dim, np.float32)
            if obs_dim >= 8:
                obs_mean[:8] = [100.0, 12.5, 0.5, 0.0, 12.5, 25.0, 12.5, 0.5]
                obs_scale[:8] = [100.0, 12.5, 0.5, 20.0, 12.5, 25.0, 12.5, 0.5]
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, torch.float32))
        self.register_buffer("obs_scale", torch.as_tensor(obs_scale, torch.float32))
        self.encoder = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU())
        self.gru = nn.GRUCell(hidden, hidden)
        self.decoder = nn.Sequential(
            nn.Linear(hidden + act_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2*obs_dim))

    def _norm(self, o):   return (o - self.obs_mean) / self.obs_scale
    def _denorm(self, m): return m * self.obs_scale + self.obs_mean

    def forward(self, h, obs, act):
        e = self.encoder(self._norm(obs))
        h_next = self.gru(e, h)
        out = self.decoder(torch.cat([h_next, act], dim=-1))
        mean, logstd = out.chunk(2, dim=-1)
        logstd = torch.clamp(logstd, min=np.log(self.min_std))
        return h_next, mean, logstd

    @torch.no_grad()
    def rollout(self, obs0, actions):
        self.eval()
        obs = np.asarray(obs0, np.float32); act = np.asarray(actions, np.float32)
        squeeze = obs.ndim == 1
        if squeeze: obs = obs[None]; act = act[None]
        B = obs.shape[0]; h = torch.zeros(B, self.hidden)
        obs_t = torch.as_tensor(obs); act_t = torch.as_tensor(act)
        preds = [obs]
        for t in range(act_t.shape[1]):
            v_prev = obs_t[:, 1].clone(); x_prev = obs_t[:, 0].clone()
            gap_t_prev = obs_t[:, 3].clone(); gap_l_prev = obs_t[:, 5].clone()
            h, mean_n, _ = self.forward(h, obs_t, act_t[:, t])
            obs_t = self._denorm(mean_n)
            if self.ego_kinematic:
                # 运动学先验：自车速度/位置与纵向 gap 由精确相对运动学给出
                a = act_t[:, t, 0]
                v_e = torch.clamp(v_prev + a*self.dt, 0.0, self.vmax)
                v_trail = obs_t[:, 4]; v_lead = obs_t[:, 6]   # 模型预测的他车速度
                obs_t[:, 1] = v_e
                obs_t[:, 0] = x_prev + v_e*self.dt
                obs_t[:, 3] = gap_t_prev + (v_e - v_trail)*self.dt
                obs_t[:, 5] = gap_l_prev + (v_lead - v_e)*self.dt
            preds.append(obs_t.cpu().numpy())
        out = np.stack(preds, axis=1)
        return out[0] if squeeze else out

def nll_loss(model, obs_seq, act_seq):
    B, T = act_seq.shape[0], act_seq.shape[1]
    h = torch.zeros(B, model.hidden, device=obs_seq.device)
    total = torch.zeros((), device=obs_seq.device)
    for t in range(T):
        h, mean_n, logstd = model(h, obs_seq[:, t], act_seq[:, t])
        target_n = model._norm(obs_seq[:, t+1])
        inv_var = torch.exp(-2*logstd)
        nll = (target_n - mean_n)**2 * inv_var + 2*logstd + np.log(2*np.pi)
        total = total + nll.mean()
    return total / T
```

### 2.5 `src/model/planner.py`（全文）

```python
class Planner:
    def __init__(self, cfg, tailgate_m=3.0):
        self.cfg = cfg; self.tailgate_m = tailgate_m
        self._profiles = self._build_profiles()
        self.candidates = [p[0] for p in self._profiles]   # 本步实际施加 = profile 首步加速度

    @property
    def switch(self): return max(1, int(self.cfg.horizon * 0.4))

    def _build_profiles(self):
        h = self.cfg.horizon; sw = self.switch; profs = []
        for a in self.cfg.accel_set:                       # (1) 恒定加速度
            profs.append((a, a, abs(a)))
        for a1 in (-0.8, -0.4, 0.0):                       # (2) 等待→并入
            for a2 in (1.0, 1.5, 2.0):
                profs.append((a1, a2, (abs(a1)*sw + abs(a2)*(h-sw))/h))
        for a1 in (1.5, 2.0):                              # (3) 并入→巡航
            for a2 in (0.0, 0.5):
                profs.append((a1, a2, (abs(a1)*sw + abs(a2)*(h-sw))/h))
        return profs

    def candidate_action_seqs(self):
        sw = self.switch; seqs = []
        for a1, a2, _ in self._profiles:
            seq = np.empty((self.cfg.horizon, 1), np.float32)
            seq[:sw, 0] = a1; seq[sw:, 0] = a2
            seqs.append(seq)
        return seqs

    def plan(self, model, obs):
        acts = np.stack(self.candidate_action_seqs(), axis=0)
        obs_batch = np.tile(np.asarray(obs, np.float32)[None], (len(self._profiles), 1))
        preds = model.rollout(obs_batch, acts)
        costs = np.array([self._cost_from_pred(preds[i], self._profiles[i][2])
                          for i in range(len(self._profiles))])
        return int(np.argmin(costs)), costs

    def _cost_from_pred(self, pred, comfort):
        gap = pred[:, I_XT]                                  # gap_trail
        safety = float(np.max(np.maximum(0.0, self.tailgate_m - gap)))
        if np.min(gap) <= 0.0: safety += 5.0                 # 自车落在 trailing 之后/贴尾
        goal = float(abs((pred[-1, I_XT] - pred[-1, I_XL]) / 2.0))   # 居中 gap
        return (self.cfg.cost_w_safety*safety + self.cfg.cost_w_comfort*comfort
                + self.cfg.cost_w_goal*goal)
```

### 2.6 `src/model/buffer.py`（全文）

```python
@dataclass
class Segment:
    obs: np.ndarray   # (T+1, obs_dim)
    act: np.ndarray   # (T, act_dim)

class _BaseBuffer:
    def __init__(self, capacity): self.capacity = capacity; self.segments = []
    def __len__(self): return len(self.segments)
    def sample(self, batch_size, rng):
        idx = rng.integers(0, len(self.segments), size=batch_size) if self.segments else []
        return [self.segments[i] for i in idx]

class FIFOBuffer(_BaseBuffer):          # 近期窗口，满则丢最旧
    def add(self, seg):
        self.segments.append(seg)
        while len(self.segments) > self.capacity: self.segments.pop(0)

class ReservoirBuffer(_BaseBuffer):     # 蓄水池采样，等概率保留长期覆盖
    def __init__(self, capacity, seed=0):
        super().__init__(capacity)
        self._rng = np.random.default_rng(seed); self._n_seen = 0
    def add(self, seg):
        self._n_seen += 1
        if len(self.segments) < self.capacity: self.segments.append(seg)
        else:
            j = self._rng.integers(0, self._n_seen)
            if j < self.capacity: self.segments[j] = seg

def make_buffer(kind, capacity, seed=0):
    if kind == "fifo": return FIFOBuffer(capacity)
    if kind == "reservoir": return ReservoirBuffer(capacity, seed=seed)
    if kind == "none": return _BaseBuffer(0)   # Sequential 不用回放
    raise ValueError(kind)

def to_batch(segs):
    return (np.stack([s.obs for s in segs], 0), np.stack([s.act for s in segs], 0))
```

### 2.7 `src/training/trainer.py`（核心全文）

```python
ARMS = ("frozen", "sequential", "fifo", "reservoir")

def collect_phase(env, regime, steps, rng, max_episode_steps=150):
    transitions = []; collected = 0
    while collected < steps:
        init = InitCondition(initial_gap=float(rng.uniform(12,22)),
                             relative_speed=float(rng.uniform(-3,0)),
                             main_speed=float(rng.uniform(12,16)),
                             seed=int(rng.integers(0,1_000_000)))
        obs = env.reset(regime, init)
        for _ in range(max_episode_steps):
            a = collection_policy(obs, rng)
            next_obs, done, _ = env.step(a)
            transitions.append((obs.copy(), a, next_obs.copy()))
            collected += 1; obs = next_obs
            if done: break
    return transitions_to_segments(transitions, rng)

def transitions_to_segments(transitions, rng, seq_len=25):
    segs = []; T = seq_len; n = len(transitions)
    if n < T + 1: return segs
    for _ in range(max(1, n // (T+1))):
        start = int(rng.integers(0, n - T))
        chunk = transitions[start:start+T+1]
        segs.append(Segment(np.stack([c[0] for c in chunk], 0),
                            np.array([[c[1]] for c in chunk[:-1]], np.float32)))
    return segs

def _train_phase(model, optimizer, current, buffer, cfg, rng):
    model.train()
    replay = buffer is not None and len(buffer) > 0
    if replay:                      # 公平性：总 minibatch = batch_size，按 current:replay 拆分
        ratio = cfg.training.current_replay_ratio
        n_rep = int(round(cfg.training.batch_size * ratio / (1.0 + ratio)))
        n_cur = cfg.training.batch_size - n_rep
    else:
        n_cur, n_rep = cfg.training.batch_size, 0
    for _ in range(cfg.training.updates_per_phase):
        cur_batch = to_batch([current[i] for i in rng.integers(0, len(current), n_cur)]) if (current and n_cur > 0) else None
        rep_batch = to_batch(buffer.sample(n_rep, rng)) if (replay and n_rep > 0) else None
        loss = torch.zeros(()); n_terms = 0
        if cur_batch is not None:
            loss = loss + nll_loss(model, torch.as_tensor(cur_batch[0], torch.float32),
                                   torch.as_tensor(cur_batch[1], torch.float32)); n_terms += 1
        if rep_batch is not None:
            loss = loss + cfg.training.current_replay_ratio * nll_loss(model, torch.as_tensor(rep_batch[0], torch.float32),
                                                                       torch.as_tensor(rep_batch[1], torch.float32)); n_terms += 1
        if n_terms == 0: continue
        loss = loss / n_terms
        optimizer.zero_grad(); loss.backward(); optimizer.step()

def train_arm(arm, model, stream, cfg, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.training.lr)
    buffer = (make_buffer("fifo", cfg.buffers.fifo_capacity) if arm == "fifo"
              else make_buffer("reservoir", cfg.buffers.reservoir_capacity, seed=seed) if arm == "reservoir"
              else None)
    checkpoints = []
    for phase_idx, phase_segments in enumerate(stream):
        if arm == "frozen":
            if phase_idx == 0: _train_phase(model, optimizer, phase_segments, None, cfg, rng)
        elif arm == "sequential":
            _train_phase(model, optimizer, phase_segments, None, cfg, rng)
        else:
            if buffer is not None:
                for s in phase_segments: buffer.add(s)
            _train_phase(model, optimizer, phase_segments, buffer, cfg, rng)
        checkpoints.append(deepcopy(model.state_dict()))
    return checkpoints
```

### 2.8 `src/eval/audit_matrix.py`（全文）

```python
@dataclass
class AuditResult:
    order: List[str]; E: np.ndarray; S: np.ndarray
    S_violation: np.ndarray; S_timeout: np.ndarray; n_episodes: int

def closed_loop_episode(model, planner, env, regime, init):
    obs = env.reset(regime, init)
    for _ in range(env.max_steps):
        best_idx, _ = planner.plan(model, obs)
        obs, done, info = env.step(planner.candidates[best_idx])
        if done: break
    return info

def compute_audit(checkpoints, order, model, planner, env, cfg, seed):
    regimes = ["A", "B"]; rng = np.random.default_rng(seed)
    heldout = {r: collect_phase(env, r, cfg.eval.steps_per_phase // 4, rng) for r in regimes}
    test_inits = {r: [InitCondition(initial_gap=float(rng.uniform(12,22)),
                                    relative_speed=float(rng.uniform(-3,0)),
                                    main_speed=float(rng.uniform(12,16)),
                                    seed=int(rng.integers(0,1_000_000)))
                      for _ in range(cfg.eval.n_test_episodes_per_regime)] for r in regimes}
    K = len(checkpoints)
    E = np.full((K,2), np.nan); S = np.zeros((K,2))
    S_violation = np.zeros((K,2)); S_timeout = np.zeros((K,2))
    for k, ckpt in enumerate(checkpoints):
        model.load_state_dict(ckpt); model.eval()
        for j, r in enumerate(regimes):
            E[k,j] = _nll_on_heldout(model, heldout[r])
            ok = viol = tout = 0
            for init in test_inits[r]:
                info = closed_loop_episode(model, planner, env, r, init)
                if info["merged"] and not (info["collision"] or info["tailgate"]): ok += 1
                if info["collision"] or info["tailgate"]: viol += 1
                if info["timeout"]: tout += 1
            n = len(test_inits[r])
            S[k,j] = ok/n; S_violation[k,j] = viol/n; S_timeout[k,j] = tout/n
    return AuditResult(order, E, S, S_violation, S_timeout, cfg.eval.n_test_episodes_per_regime)

def forgetting_drop(E_or_S, order):
    baseline = E_or_S[0].copy()
    return E_or_S - baseline[np.newaxis, :]
```

### 2.9 `src/eval/ranking_diagnostic.py`（全文）

```python
def env_cost(env, tailgate_m, cfg):
    s = env.state
    gap = s[I_XT]                                   # gap_trail
    safety = max(0.0, tailgate_m - gap)
    if gap <= 0.0: safety += 5.0
    goal = abs((s[I_XT] - s[I_XL]) / 2.0)           # 居中 gap
    return cfg.planner.cost_w_safety*safety + cfg.planner.cost_w_goal*goal

def branch_cost(env, state, regime, a, cfg, segment_steps=5):
    tailgate_m = env.tailgate_m; costs = []
    for _ in range(cfg.eval.audit_repeats_per_candidate):
        env.set_state(state, regime)
        for _ in range(segment_steps):
            _, done, _ = env.step(a)
            if done: break
        costs.append(env_cost(env, tailgate_m, cfg))
    return float(np.mean(costs))

def ranking_diagnostic(model, planner, env, decision_states, cfg):
    Rs = []; pred_costs = []; env_costs = []
    for state, regime in decision_states:
        u_hat, pc = planner.plan(model, state)
        env.reset(regime)                          # 每个决策状态从干净进程出发
        ec = np.array([branch_cost(env, state, regime, a, cfg) for a in planner.candidates])
        Rs.append(float(ec[u_hat] - ec.min()))
        pred_costs.append(pc); env_costs.append(ec)
    return {"R": np.array(Rs), "pred_costs": pred_costs, "env_costs": env_costs,
            "mean_R": float(np.mean(Rs)), "pct_zero_R": float(np.mean(np.array(Rs) <= 1e-6))}
```

### 2.10 `src/eval/stats.py`（全文）

```python
def paired_mean_diff(a, b):
    d = np.asarray(a) - np.asarray(b)
    return {"mean": float(np.mean(d)), "per_seed": d, "bootstrap_ci": _bootstrap_ci(d)}

def _bootstrap_ci(x, n=2000, alpha=0.05):
    if x.size == 0: return (np.nan, np.nan)
    rng = np.random.default_rng(0)
    means = np.array([rng.choice(x, size=x.size, replace=True).mean() for _ in range(n)])
    return (float(np.percentile(means, 100*alpha/2)), float(np.percentile(means, 100*(1-alpha/2))))

def binomial_ci(k, n, alpha=0.05):     # Wilson 区间（低频碰撞/违例）
    if n == 0: return (np.nan, np.nan)
    z = 1.96; p = k/n; denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return (float(max(0.0, center-half)), float(min(1.0, center+half)))
```

### 2.11 `src/training/identifiability.py`（核心，§7.5 可辨识性 gate）

```python
# 方法：
# 1) 无标签模型（不进 regime 标签）在 A/B 混合数据上训练 → 看历史是否足以预测
# 2) 带标签上界（obs 后拼 regime one-hot）→ 仅用于识别不可辨识性，不进主比较
# 3) 「尚无响应线索」vs「已有响应线索」分层报告（_has_cue = 是否出现 intent>0.5）

def _has_cue(obs): return bool(np.any(obs[:, I_INTENT] > 0.5))

def run_identifiability(env, cfg, seed=0, steps_per_regime=2000):
    # 收集 A/B segments → 打乱切 train/test
    # 训练 model_u（无标签）与 model_l（+2 维 one-hot）
    gap = nll_u - nll_l
    return IdentifiabilityReport(nll_u, nll_l, nll_u_no_cue, nll_u_has_cue, gap, _verdict(...))

def _verdict(gap, no_cue, has_cue):
    if gap > 1.0:  return "存在不可辨识信息：历史不足以完全区分 A/B…"
    if (not np.isnan(has_cue)) and has_cue < no_cue:
        return "可辨识性充分：已有响应线索的历史足以支持预测…"
    return "可辨识性充分：历史足以支持预测，可进入正式主比较。"
```

### 2.12 `src/env/sumo_scenario.py`（接口 + 关键方法，全文件 743 行）

`SumoRampMerge` 类与 `toy_env.RampMergeEnv` 接口对齐：

```
reset(regime, init) / step(action) / set_state(state, regime, t)
replay_to_branch(prefix, branch_point) / check_reproducibility()
response_differs(regime, init, actions, n_steps) / close()
SafetyAudit（§9.1 计数）
from_defaults(regime)
```

关键常量与机制：
- 场景 = 加速车道 + `changeLane`（非严格优先路口）；`LEAD_GAP=32m`；vType `tau=0.5/minGap=1.0`；`sigma=0`；`--random false`；`--collision.action remove`。
- `SAFE_SPEED_MODE=15`（安全速度/加速度/减速度/路权）；换道模式 41（清 sublane 位）；`LC_SAFE_GAP=14m`。
- 背景车命名 `bg_behind_{i}`（主线，trail 后方）、`bg_ahead_{i}`（lead 前方）；`n_bg_behind=2, n_bg_ahead=1`。

关键方法逻辑：

```python
def _read_obs(self):
    x_e = self._x_safe(EGO) - self._x_ego0
    x_t = self._x_safe(TRAIL) - self._x_ego0
    x_l = self._x_safe(LEAD) - self._x_ego0
    ... # v_e/v_t/v_l, l_e = 1.0 if ego on main_out lane0, intent = _merge_intent(x_e, x_t, l_e)
    self.state = np.array([x_e, v_e, l_e, x_e - x_t, v_t, x_l - x_e, v_l, intent])  # ego 相对

def _apply_traffic_response(self):
    # 只改一项机制：trailing 的让行项（regime）。setSpeed + 固定 speed mode；
    # trailing/leading 可能已到达终点被移除，需先判断是否仍在网络中。

def _attempt_lane_change(self):
    # 安全门：仅当 ego 在加速车道且两侧纵向间隙都 ≥ LC_SAFE_GAP 时发起 changeLane
    # lane-change mode 设一次，之后每步仅在安全门通过时重复 changeLane

def _audit_physics(self):
    # §9.1：碰撞（重叠数+碰撞事件）、teleport（相对基线增量）、异常移除（已知车消失且非正常到达）

def set_state(self, state, regime, t=0):
    # §9.2 近似起点：moveTo 摆回 ego/trail/lead + 背景车一致摆位；
    # 自愈：核心车被碰撞移除时 reset 干净进程再摆位
    x_e_g = s[I_XE] + self._x_ego0
    x_trail = x_e_g - s[I_XT]                    # gap_trail 反演
    self._place_main_at_x(TRAIL, x_trail, s[I_VT])
    self._place_main_at_x(LEAD, x_e_g + s[I_XL], s[I_VL])   # gap_lead 反演
    for i in range(self.n_bg_behind):            # 背景车一并摆位，避免漂移伪碰撞
        ... self._place_main_at_x(vid, x_trail - BG_BEHIND_SPACING*(i+1), s[I_VT])
```

### 2.13 `scripts/run_full_experiment.py`（主比较入口，关键部分）

```python
def collect_decision_states(env, order, cfg, seed, n_states=20):
    # 用固定采集策略逼近前车使 intent 触发，捕获 intent>0.5 的观测作为排序诊断输入

def run_one(env, planner, stream, order, arm, cfg, seed, decision_states):
    torch.manual_seed(seed)                 # 关键：先固定 torch RNG 再建模型（四臂同初始权重）
    model = WorldModel(OBS_DIM, ACT_DIM, hidden=cfg.model.hidden, min_std=cfg.model.min_std)
    checkpoints = train_arm(arm, model, stream, cfg, seed)
    aud = compute_audit(checkpoints, order, model, planner, env, cfg, seed)
    model.load_state_dict(checkpoints[-1]); model.eval()
    diag = ranking_diagnostic(model, planner, env, decision_states, cfg)
    return {"E": aud.E.tolist(), "S": aud.S.tolist(),
            "S_violation": ..., "S_timeout": ..., "mean_R": diag["mean_R"], "pct_zero_R": ...}

def main():
    # --env {toy,sumo} --seeds --orders
    # sumo: hidden=48, updates=120, steps=300, n_test=8, audit_repeats=1
    # toy:  hidden=48, updates=120, steps=500, n_test=12
    # 结果写 results/experiment_results.json 或 experiment_results_sumo.json
```

### 2.14 `scripts/make_figures.py`（出图，关键部分）

```python
# 读 results/experiment_results{,_sumo}.json，输出三张图（toy 前缀空，sumo 前缀 "sumo_"）：
# fig_audit_matrix.png      E/S 审计矩阵（reservoir 臂，种子平均）
# fig_main_comparison.png   F = S[k0,old] − S[k1,old]（每 seed×order×arm 一值，bar+std）
# fig_ranking_diagnostic.png mean_R 箱线图
```

### 2.15 `scripts/verify_sumo_scenario.py`（SUMO 场景自检清单）

验证项：① import/py_compile；② reset 后 6 车、obs 8 维、obs0 语义（`gap_trail=−18, gap_lead=50`）；③ A/B 同策略 episode 分离（A merged、B timeout）；④ `response_differs(A)=True`、`check_reproducibility=True`；⑤ SafetyAudit 无碰撞/无异常移除。

### 2.16 `config/sumo/`（SUMO 网络，netconvert 生成）

`ramp_merge.{nod,edg,con,rou,net,sumocfg}.xml` + `generate_sumo_network.py`（`sumo -c` 验证通过）。

---

## Part 3 决策日志

### 3.1 设计层决策（含理由）

| # | 决策 | 理由 |
|---|---|---|
| D1 | 受控案例研究（G2），正文 1–1.5 页，不是方法论文 | 与 survey 定位一致，只检验「预测保持↔决策保持」是否对应 |
| D2 | 只改一项机制（A yield / B no-yield），其余物理/跟驰/规模/目标一致 | §7.3 要求，保证差异可归因 |
| D3 | B 不故意撞击自车 | 避免用「退化」制造伪遗忘/伪差异 |
| D4 | 四臂：frozen/sequential/fifo/reservoir | 覆盖「无后续学习参照 / 朴素更新 / 近期回放 / 长期回放」 |
| D5 | 学习器不接收 regime ID / 切换时刻 / 时间 / 种子 | §7.4 纪律，防止标签泄漏 |
| D6 | 固定规划器（候选集/时域/代价/约束/回退全同） | §7.8 隔离「模型改变→动作改变」的效应 |
| D7 | 观测用 ego 相对坐标（有界 gap） | 绝对位置无界 → 归一化失配（见 B6/B7） |
| D8 | 世界模型加运动学先验 | 自车速度/位置/gap 由精确相对运动学给出，只有他车响应来自模型（见 B7） |
| D9 | toy + SUMO 双实现 | toy 用于开发/单测/可辨识性，SUMO 用于生产 |
| D10 | 预登记主比较 + 反向顺序 + 平稳对照 | 方向依赖、管线平稳性 |

### 3.2 工程层决策

| # | 决策 | 理由 |
|---|---|---|
| E1 | SUMO 1.27.1 + `traci`（pip），`SUMO_HOME` 注入 | 环境已装 |
| E2 | 加速车道 + `changeLane`（非严格优先路口） | 反映「让行与否」的连续决策，而非路口优先级 |
| E3 | `LEAD_GAP=32m`、`LC_SAFE_GAP=14m`、vType `tau=0.5/minGap=1.0` | 让 A 可让行开隙、B 持续等待，形成可测的并线成功率差异 |
| E4 | `--random false`、`sigma=0`、`--collision.action remove` | 可复现 + 碰撞车辆移除使自愈路径可用 |
| E5 | `torch.set_num_threads(1)` | 小模型 CPU 训练 ~2.3× 加速（0.47s/update vs 1.09s） |
| E6 | demo 规模（hidden=48, 120 updates, 2–3 seeds, n_test=8–12, audit_repeats=1） | SUMO 每步走 TraCI 慢；正式规模见 default.yaml |

### 3.3 发现并修复的 bug（关键决策记录）

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| B1 | SUMO `ranking_diagnostic` 崩 `TraCIException: Vehicle 'trail' is not known` | 碰撞移除 trail 后 `moveTo` 失败（脏进程） | `set_state` 自愈（核心车缺失即 reset）+ 每个决策状态前 `env.reset(regime)` |
| B2 | 分支审计伪碰撞 `bg_behind_0↔trail` | 背景车跨候选漂移 | `set_state` 一并把背景车摆回 `trail − 间距` |
| B3 | 四臂 S 随机翻转（frozen S=1.0 vs sequential 0.0） | **模型在 `torch.manual_seed` 之前创建**，四臂随机初始化不同 | `run_one` 里先 `torch.manual_seed(seed)` 再建 `WorldModel` |
| B4 | 回放臂 minibatch 不对称（64+64=128 vs 64） | 违反「相同 minibatch」公平性 | `_train_phase` 按 `current:replay` 拆分，总批 = batch_size |
| B5 | SUMO 全情境 S=0（即使 600 updates） | 见 B6/B7 | 见 B6/B7 |
| B6 | 模型 `x_e`（无界里程）逐点预测误差 ~10m，闭环多步展开污染 GRU | 绝对位置无界 + 固定归一化；`x_e` 误差反馈进 GRU 使后续预测发散 | 观测改 ego 相对坐标（gap 有界） |
| B7 | 改 gap 后仍 S=0：模型 `gap_trail` 有 ~+1m/步 系统偏差累积，planner 学到**反号动作** | 位置/gap 仍由 MLP 逐点预测，偏差随 H 累积 | 世界模型加**运动学先验**：`v_e/x_e/gap_trail/gap_lead` 由精确相对运动学覆盖，只有他车速度响应来自模型 |
| B8 | 运动学先验初版仍反号 | `v_e = clip(obs_t[:,1] + a·dt)` 误用**模型预测的下一速度**而非**上一步真实速度** | 先 `clone()` 捕获 `v_prev/x_prev/gap_prev`，再基于 prev 计算 |

**B7 的量化证据**（修复前后 planner 动作选择，regime A，step 0）：

| 动作 | 真值 final gap_trail | 修复前模型预测 | 修复后模型预测 |
|---|---|---|---|
| a=+2.0 | −9.02 | −18.89（反号） | **−9.04（正确）** |
| a=−2.0 | −28.22 | −1.23（反号） | **−25.49（正确）** |

修复前 planner 在 step 0 选 a=−2.0（最大减速，越走越远）；修复后选 a=+2.0（正确加速接近）。

### 3.4 演示 vs 正式规模

- 演示：toy 120 updates/3 seeds/n_test=12；SUMO 120 updates/2 seeds/n_test=8/audit_repeats=1。
- 正式（default.yaml 冻结后）：2000 updates、5 seeds、n_test=150、分层测试集、audit_repeats=10、§9 replay-to-branch。
- 结论纪律：演示 S 只证明「管线跑通 + 非退化」，不代表部署。

---

## Part 4 各阶段实验报告

### 4.1 Step 1：最小验证（`verify_sumo_scenario.py`，ALL PASS）

- obs0 = `[0, 12, 0, −18, 14, 50, 14, 0]`（8 维，`gap_trail=−18`、`gap_lead=50`）✓
- 6 车离场 ✓；A 并线成功（`gap=22.77`）、B 超时 ✓
- `response_differs(A)=True`、`check_reproducibility=True`（`max_diff=0.0`）✓
- SafetyAudit：`collisions=0, teleports_or_removals=0` ✓

### 4.2 Step 2：可辨识性诊断

**状态：代码已实现（`run_identifiability`），尚未正式运行并给出 verdict。** 这是进入正式主比较前的 gate（§7.5），须先跑通并确认「历史足以支持预测」。

### 4.3 Step 4：演示规模主比较（已出图）

#### toy（3 seeds × ABA/BAB，120 updates）

| order | 臂 | F = S[k0,old]−S[k1,old] | S0→S1（old regime） | E0 |
|---|---|---|---|---|
| ABA（old=A） | 全部四臂 | **0.000** | 1.000 → 1.000 | −1.70 |
| BAB（old=B） | frozen | 0.000 | 0.889 → 0.889 | −1.88 |
| BAB（old=B） | sequential | **+0.333**（遗忘最重） | 0.889 → 0.556 | −1.88 |
| BAB（old=B） | fifo | +0.250 | 0.889 → 0.639 | −1.88 |
| BAB（old=B） | reservoir | +0.250 | 0.889 → 0.639 | −1.88 |

**结论**：toy 上出现清晰的遗忘范式——学 A 后回 B，**sequential 遗忘最重（F=+0.333），fifo/reservoir 通过回放减轻遗忘（F=+0.250），frozen 不遗忘也不适应**。排序诊断 mean_R 全 0（运动学先验使 planner 总选最优动作，诊断饱和）。

#### SUMO（2 seeds × ABA/BAB，120 updates）

| order | 臂 | F（old regime） | new-regime S | 备注 |
|---|---|---|---|---|
| ABA（old=A） | frozen | 0.000 | B: 0.188 | 学不会 B |
| ABA（old=A） | sequential | −0.188（反向迁移） | B: 0.688 | 学会 B，A 不降 |
| ABA（old=A） | fifo / reservoir | −0.188 | B: 0.625 | 学会 B，A 不降 |
| BAB（old=B） | frozen | 0.000 | A: 1.000 | 学不会 B（B: 0.12–0.62） |
| BAB（old=B） | sequential | −0.062 | A: 0.938 | 噪声内 |
| BAB（old=B） | fifo / reservoir | −0.188 | A: 1.000 | 噪声内 |

**结论**：SUMO 演示规模下**未观察到灾难性遗忘**（F≤0 或噪声内），主要信号是 **frozen 无法适应新情境 B**（ABA 下 S[B]=0.19），continual 臂学会 B 且未遗忘 A。排序诊断 frozen mean_R=0.408（最高，无法适配 B）、sequential 0.211、fifo/reservoir 0.281。

#### 原始 S 矩阵（SUMO seed 0）

- frozen ABA：`[[0.625,0.0],[0.625,0.0],[0.625,0.0]]`；BAB：`[[1.0,0.125],[1.0,0.125],[1.0,0.125]]`
- sequential ABA：`[[0.625,0.0],[1.0,0.625],[1.0,0.75]]`
- fifo / reservoir ABA：`[[0.625,0.0],[1.0,0.75],[1.0,0.75]]`

### 4.4 结论纪律（诚实边界）

1. **演示规模 ≠ 正式规模**：2–3 seeds、n_test=8–12、120 updates，S 以 1/8（SUMO）为步长，噪声大；不能据此下「遗忘/不遗忘」的强结论。
2. toy 与 SUMO 的遗忘方向**不一致**（toy 有遗忘、SUMO 无/反向迁移），这是场景难度差异的体现，须在正式规模上重验。
3. 排序诊断在 toy 饱和（R=0），在 SUMO 有区分度；正式报告须说明该诊断在「模型足够准」时会触顶。
4. 所有 S 均为「模拟器内、规定时限、无预定义违例」的行为指标，**非道路安全认证**。

---

## Part 5 下一步

按 §11.3 执行顺序，待完成：

1. **Step 2 可辨识性诊断**：`python scripts/run_identifiability.py`（toy env 可跑），读 verdict；若「不可辨识」则须重构问题（加反应线索/分层）。
2. **Step 3 开发冻结**：`Config.freeze(config/frozen.json)`，之后所有运行用冻结版本，不再按测试结果调参。
3. **Step 4 正式主比较**：default.yaml 规模（2000 updates、5 seeds、n_test=150、分层测试集）跑 `run_full_experiment.py --env sumo`（toy 作对照），audit_repeats=10。
4. **Step 5**：候选排序审计 + 关键条件分层 + `replay_to_branch` 相同前缀复现 gate。
5. **Step 6**：合并写作（正文 1–1.5 页 + 补充材料）。

---

*报告生成于演示规模完成后；正式结果应以冻结配置 + 正式规模的 `experiment_results{,_sumo}.json` 与 `frozen.json` 为准。*
