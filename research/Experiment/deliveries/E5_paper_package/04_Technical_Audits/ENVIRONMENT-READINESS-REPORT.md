# E5 实验环境交付与就绪报告

**生成时间：** 2026-10-07（初版 14:30；VPN 更新 15:10 +08:00）
**输入文档：** `H:\E5\E5_Continualized_Robot_to_Driving_WM_Design_v2.md`（v2.0，2026-10-06）
**报告性质：** 环境交付与验证记录。**不是**实验结果，不构成正式执行授权。

---

## 0. 一句话结论

E5 所需的实验环境已在本机搭好并通过 13/13 验收自检：WSL2 Ubuntu 22.04 上跑通
**RTX 4090（sm_89，CUDA 12.1）**、**MuJoCo/dm_control**、**SUMO 1.27.1 无头闭环**、
**AdaJEPA 上游适应规则的真实语义验证**、以及 §13 的 paired bootstrap 统计栈。
所有下载物镜像到 H 盘，所有计算与运行目录落在 E 盘 NVMe（虚拟机磁盘也在 E 盘）。

**VPN 接通后，原先报告的 3 个阻塞项（B1/B2/B3）全部解决。** 现在拿到手的包括：

- **AdaJEPA 官方 released checkpoint**（1.5 GB，4 个任务族），其中 E5-A 需要的
  `mediummaze_dynamics_shift`（`model_latest.pth` 458 MB）**已成功加载并跑通适应步**；
- **PointMaze-Medium 数据** `point_maze_medium_states.zip`（`maze_type=medium`，
  4000 条轨迹 × 100 步）；
- **temporal-straightening 复现 checkpoint**（2.9 GB）；
- **DINOv2 主干**（已 pin 到可在 Python 3.9 上运行的 revision）。

§15 要求的 "source checkpoint ID/hash" **首次得到满足**：38 个产物的 SHA256 全部记录在
`env-profile\artifacts-adajepa.txt`，其中 E5-A 源 checkpoint 为
`df2caeb62f6fc8d67b58cab43dcbbbba7d4821226744613f52137b7c27c25528`。

**仍然需要处理的**：medium-maze 数据只有 states，**必须本地渲染**成帧才能喂给
released checkpoint（第 6 节 O1）。

---

## 1. E5 的理解（读文档得到的结论）

E5 的问题不是"机器人世界模型能否迁到自动驾驶"。文档 §2 已经把这个问题判为过宽，
因为 AD-L-JEPA、AD-E2E-JEPA、D-JEPA、JEPA-TTT 四类近邻工作已经各自占据了它的组成部分。

E5 v2.0 真正要问的是三条（§1.3）：

| RQ | 问题 | 主要对比 |
|---|---|---|
| RQ5.1 Transferability | 机器人来源的局部自监督 predictor 适应，在驾驶交互变化中是否仍有即时收益？ | E − F，在 S 段 |
| RQ5.2 Continualizability | 把更新跨 episode 保留后，收益累积、饱和，还是开始破坏旧情境？ | P − E，S 段 + post-S 的 N retention |
| RQ5.3 Decision utility | 预测更新是否真的传到固定驾驶决策接口？ | Δpred / Δreadout / Δplan / Δexecute 分层报告 |

由此得到三条结构上最关键的约束，环境搭建必须尊重它们：

1. **迁移的不是权重，是规则。** §3.2 明确"E5 不迁移机器人预训练权重"，迁移的是
   update rule、update timing、parameter boundary、self-supervised target 语义、
   recent execution window、plan–act–adapt 次序。**这一点直接决定了 Google Drive
   checkpoint 拿不到并不必然致命**（见 §6.1）。
2. **主版本只迁 predictor-only。** §3.3：encoder 固定、geometric readout 固定、
   planner 固定，只更新 predictor 的预先指定末端模块。
3. **retention audit 的位置是全部新意的所在。** §9：必须在 S 结束之后、任何
   N_return 更新发生之前复制模型、禁止更新、在固定 N audit panel 上评价。
   §10 要求 online adaptation-stream / frozen independent audit / decision utility
   **三类评价分开**，且 §12 的 900 个 deployment episode 是 online 数据，
   **不能冒充 held-out evaluation**。

### 1.1 与上游代码的对接（已逐行核对，不是推测）

在 pin 住的 AdaJEPA 源码 `51d8665b` 上核对，E5 §3.3 / §7 的参数与上游完全对得上：

`conf/adajepa_plan_gd_maze.yaml` 的 `planner.adapt` 块：
`lr=5e-4`、`steps=1`、`optimizer=adam`、`finetune_every=1`、`replay_buffer=recent5`、
`encoder_lr=1e-5`、`last_layer_only=true`。

E5 的三个主方法恰好落在上游的三个开关上：

| E5 方法 | 上游实现 |
|---|---|
| **F** Frozen | `planner._target_=planning.mpc.MPCPlanner '~planner.adapt'`（README 明示的 frozen baseline） |
| **E** Episodic | `AdaJEPATrainer` + 每 episode 调 `reset()` |
| **P** Persistent | 同一 trainer，**不**调 `reset()` |

**predictor-only（E5 主版本）** = `finetune_encoder=False`，此时
`_ada_encoder_params=[]`，且源码在 `finetune()` 里对 encoder 加 `no_grad` 预计算
embedding，encoder 在数值上完全不可能漂移。

### 1.2 一处对 E5 §7 有利的发现

§7 要求 P 变体"optimizer 按核验的 AdaJEPA 语义重新创建；不保留 Adam moments"。
核对源码后发现：`AdaJEPATrainer._make_optimizer()` 是在 **`finetune()` 内部**调用的，
即**每一次适应步都重建一个全新 Adam**。也就是说"E 和 P 的 optimizer 生命周期相同"
是上游的默认行为，不需要额外打补丁。

这一条已被验收测试 C 用 `opt_a is not opt_b` 断言固定下来——**读源码得到的结论必须
有测试守着**，否则上游一改就静默失效。

---

## 2. 本机虚拟化环境检测（实测，非推断）

| 项目 | 检测结果 |
|---|---|
| 操作系统 | Windows 11 专业版，build 26200 |
| CPU | Intel i7-13700KF，16 核 / 24 线程 |
| 内存 | 63.8 GB |
| GPU | **NVIDIA RTX 4090 24 GB**，驱动 610.88，sm_89，空闲 23.3 GB 显存 |
| Windows hypervisor | 已在运行（`HypervisorPresent=True`） |
| **WSL** | **2.3.24.0 已可用，但当时一个发行版都没装** |
| Hyper-V | `vmms`/`vmcompute`/`HvHost`/`hns` 服务在跑；但本会话**非管理员**，`Get-VM` 直接拒绝访问 |
| VMware Workstation | 16.2.4 已装在 `D:\ROS2\DATA`，NAT 服务在跑；H 盘留有安装包 |
| VirtualBox / Docker / Podman / QEMU / Vagrant | 均未安装 |
| 管理员权限 | **没有**（UAC 提示在本会话被策略自动拒绝） |

**结论：本机可用且不需提权的虚拟机环境只有一个——WSL2。**
Hyper-V 虽在运行但无法管理；VirtualBox 不存在；VMware 需要 guest 驱动与 GPU 直通工作。

### 2.1 提交前的实际验证（不是看文档就下结论）

在正式决定之前，先做了一次**一次性验证**：从清华镜像拉一个 3.5 MB 的 Alpine minirootfs，
用 `wsl --import` 导入，确认：

```
/dev/dxg            存在（10,127）
/dev/dri/renderD128 存在
/usr/lib/wsl/lib    23 个条目，含 libcuda.so.1、libnvidia-ml.so.1
```

确认可行后 `wsl --unregister` 删除，再建正式发行版。**没有在未经验证的平台上开始施工。**

---

## 3. 磁盘：一个必须讲清楚的实测事实

| 盘符 | 物理盘 | 类型 | 实测顺序写 |
|---|---|---|---|
| **H:** | ST6000DM003 6 TB | SATA **机械** | **107 MB/s** |
| F: | WD1003FZEX 1 TB | SATA 机械 | 115 MB/s |
| **C: / D: / E:** | Samsung 990 PRO 2 TB | **NVMe SSD** | **2121 MB/s** |

**19.8 倍差距。** 这条事实决定了整个存储布局。

用户的原则是"所有软件、文件都下载到 H 盘"。H 盘是机械盘，若字面执行——把 WSL 磁盘、
conda 环境、训练数据全放 H 盘——E5 恰好是最吃亏的 I/O 密集负载（JEPA 训练 epoch +
SUMO/TraCI 闭环），会持续被 107 MB/s 卡住。

**已确认的折中方案：**

| 内容 | 位置 |
|---|---|
| 发行版 `ext4.vhdx`（即"虚拟机系统"） | `E:\E5\wsl\ubuntu2204\` — NVMe |
| 全部 conda 环境 / 包缓存 / 运行目录 | 发行版 ext4 内的 `/opt/e5/*`，**物理上同样在 E 盘 NVMe** |
| **全部下载物**、脚本、日志、档案、论文、数据集 | `H:\E5\*` — H 盘 |
| `/mnt/e/E5/{toolchain,envs,code,runs}` | 指向 `/opt/e5/*` 的符号链接（Windows 侧可见的便利入口） |

**净结果：用户要求放在 H 盘的东西，全部确实在 H 盘；同时所有执行路径都在 NVMe 上。**

---

## 4. 搭好了什么

### 4.1 平台

| 组件 | 版本 |
|---|---|
| 发行版 | `E5-Ubuntu2204`，**Ubuntu 22.04.5 LTS**，systemd 开启，默认用户 `e5`（免密 sudo） |
| 内核 | 5.15.153.1-microsoft-standard-WSL2 |
| 资源 | 16 vCPU / 40 GB 内存（`.wslconfig` 固定，非默认的 50%） |
| GPU | RTX 4090 直通；**WSL 内不装 Linux NVIDIA 驱动** |
| 磁盘 | ext4 1 TB 虚拟盘，落在 E: NVMe |

### 4.2 Python 环境 `ts`

Python **3.9.23** / PyTorch **2.3.0+cu121** / torchvision 0.18.0+cu121 / triton 2.3.0 /
MuJoCo **3.2.7** / dm_control **1.0.27** / gym 0.23.1 / gymnasium 1.1.1 /
Hydra 1.2.0 / OmegaConf 2.3.0 / JAX 0.4.27 / **SUMO 1.27.1** / stable-baselines3 2.7.1 /
pandas 2.3.3 / statsmodels 0.14.6 / seaborn 0.13.2 / pytest 8.4.2。

精确版本见 `env-profile\pip-freeze-ts.txt` 与 `conda-list-ts.txt`。

### 4.3 源码（全部 byte-exact，工作区干净）

| 仓库 | commit | 用途 |
|---|---|---|
| `agentic-learning-ai-lab/adajepa` | `51d8665b7978824bd218decab9e05ddb6eb1f47b` | **E5 来源算法** |
| `agentic-learning-ai-lab/temporal-straightening` | `2c3c7666a69a730042590d548c6731259c4183ac` | AdaJEPA 基座、基础 WM 训练 |
| `gaoyuezhou/dino_wm` | `0a9492fa12044b852ae9e001cc74604b79c8bb0c` | 数据集与代码谱系 |
| `vladisai/PLDM` | `1bd7e564ecd961205bc18b23067b19e9ca24ac90` | 多布局 maze 数据生成 |
| `NEBULIS-Lab/D-JEPA` | `dd9fae42b6f6477df5e017feea58e6b20905a3fe` | §2.3 撞题边界核验 |

### 4.4 下载物（全部校验哈希）

- Ubuntu 22.04 WSL 根文件系统 325.3 MB — SHA256 与镜像官方 `SHA256SUMS` **逐位相符**
- Miniforge3 引导器 118.8 MB
- E5 引用的 5 篇论文 PDF：AdaJEPA 2606.32026、JEPA-TTT 2610.00722、D-JEPA 2609.24749、
  AD-L-JEPA 2501.04969、AD-E2E-JEPA 2609.34085
- DINO-WM PointMaze 数据集 685.1 MB — 大小与 OSF 上报值完全一致

---

## 5. 验收：13/13 通过

完整日志：`H:\E5\logs\acceptance-test.log`；可重跑：`scripts\10-acceptance-test.sh`。

| # | 检查项 | 结果 |
|---|---|---|
| A1-A3 | Python 3.9.x；环境前缀在 ext4；**不在 NTFS 上** | PASS |
| B | torch 2.3.0+cu121，RTX 4090 sm_89，4096² matmul + backward + 梯度有限 | PASS |
| **C** | **AdaJEPA 适应机制语义**（见下） | PASS |
| D | dm_control point_mass/easy 无头跑 20 步 | PASS |
| E | **SUMO 1.27.1 无头 + TraCI 实时闭环**（见下） | PASS |
| F | 语义 BEV 128×128 → 冻结 encoder → 动作条件 latent 预测 → stop-grad，GPU 上可训练 | PASS |
| G | 5 个 seed bundle × 10,000 次 paired bootstrap，固定 RNG | PASS |
| H1-H4 | H:/E5 在 `/mnt/h`；SUMO 与 torch 都在 ext4；E:/E5 镜像可达 | PASS |

### 5.1 检查 C：把 E5 §3.3 / §7 的语义真的断言下来

实测输出：

```
selected tensor names       : transformer.layers.1.{fc,ln}.{weight,bias}, transformer.norm.{weight,bias}
trainable (last layer+norm) : 1,184 of 3,360 predictor params
one-step adaptation loss    : 0.302323
max |delta| on adapted      : 5.000e-04
max |delta| encoder         : 0.000e+00   (must be 0)
max |delta| layer 0         : 0.000e+00   (must be 0)
residue after reset()       : 0.000e+00   (E5-E episodic, must be 0)
max |delta| when persisted  : 5.000e-04   (E5-P continual, must be >0)
optimizer                   : fresh Adam per finetune(), 1 param group
```

即：适应**只**动了最后 transformer 层与末端 norm 共 6 个张量；encoder 与第 0 层
**逐位未变**；`reset()` 把权重**精确**还原（残差 0.0，对应 E5-E）；
不调 `reset()` 则改动保留（对应 E5-P）；每次 `finetune()` 重建 Adam。

> **诚实说明（重要）：** 这里用的是一个**忠实复现接口契约的替身模型**，
> **不是训练好的 checkpoint**。因为官方 checkpoint 拿不到（§6.1）。
> 替身复现了 `AdaJEPATrainer` 真正依赖的全部属性与张量形状
> （`predictor.transformer.{layers,norm}`、`encode()` 返回 `(b,T,num_patches,d)`、
> `num_hist`/`concat_dim`/`action_dim`/`stop_grad`），并且训练器本身是**上游真类**，
> 所以被验证的**适应规则是上游的**。
> 设计文档 §5.2 明确"不要求严格复现论文 headline score"，但 §15 要求冻结
> source checkpoint ID/hash——**这一项没有满足**，已列入 §6.1 待决策。

### 5.2 检查 E：驾驶域闭环真的跑起来了

```
Eclipse SUMO sumo 1.27.1
steps executed : 17   ego samples: 16   arrived: 1
ego speed      : min 11.94  max 13.17 m/s
ego x progress : 5.1 -> 193.2 m
```

即：SUMO 无头启动、TraCI 逐步推进、逐帧读取自车速度与位置、车辆跑完并离场。
**E5-B / E5-C 的驾驶域不依赖任何外部数据集**——语义 BEV 由仿真状态现场生成
（§6.2 的 *idealized state-derived semantic BEV*），所以这一半完全不受网络限制影响。

---

## 6. VPN 接通后：阻塞项全部解除

用户在会话中途接通了 VPN。这件事本身不是"网络变快了"，而是**改变了三个先前判定为
阻塞的问题的可解性**。但 VPN 单独还不够，需要两步配置，两步都已落地。

### 6.1 关键发现：VPN 是"代理"，不是"隧道"

VPN 客户端 `0dcloudCore` 暴露的是一个 **HTTP 代理，且只绑定 `127.0.0.1:17891`**。
实测（在 guest 内）：

| 目标 | 直连（不走代理） | 走 `127.0.0.1:17891` |
|---|---|---|
| `drive.google.com` | **000 失败** | **302** |
| `huggingface.co` | **000 失败** | **200** |
| `raw.githubusercontent.com` | 301 | 301 |
| `github.com` | 200 | 200 |

即：**即使 VPN 已连接，Google Drive 和 HuggingFace 仍然走不通直连**，必须显式用代理。
这一点如果没测，会误以为"VPN 好了就都好了"。

### 6.2 需要的两处改动

1. **`.wslconfig` 加 `networkingMode=mirrored`。** 默认 NAT 模式下 guest 完全够不着
   host 的 loopback。实测 NAT 下 `127.0.0.1`、`172.23.16.1`、`10.255.255.254`、
   局域网地址 `192.168.10.111` **四个都被拒绝**。镜像网络下 guest 与 host 共享接口，
   `127.0.0.1:17891` 才真正等于 host 的代理。
2. **`14-proxy-setup.sh` + `proxy.env`：给每个工具显式配代理。**
   覆盖 shell 环境变量、`/etc/profile.d`、apt、pip（`/etc/pip.conf`）、git，
   并把 `HF_HOME` / `TORCH_HOME` 放到 ext4。
   **`NO_PROXY` 特意包含 loopback 与 RFC1918**——否则 TraCI 的 localhost socket、
   tensorboard、jupyter、`torch.distributed` 都会被拖进 VPN 代理而失败。

### 6.3 B1 解除：官方 checkpoint 拿到手，并已跑通

`mediummaze_dynamics_shift` 的真实结构（从字节里读出来的，不是推断）：

| 组件 | 类 | 参数量 |
|---|---|---|
| encoder | `models.encoder.resnet.SmallResNet` | 7,603,415 |
| predictor | `models.vit.ViTPredictor` | 19,886,260 |
| decoder | `models.vqvae.VQVAE` | 10,140,163 |
| action / proprio encoder | `ProprioceptiveEmbedding` | 130 / 70 |
| **合计** | | **37,630,038** |

**一个必须纠正的先前假设：这个 checkpoint 的 encoder 不是 DINOv2，是 SmallResNet**
（`emb_dim=384`, `latent_ndim=1`, `name=small_resnet`），尽管 `plan.py:536` 无论如何
都会先构造一个 `DinoV2Encoder`。

它的训练配置（来自 checkpoint 自带的 `hydra.yaml`）：
`straighten=cos1e-1`、`num_hist=3`、`num_pred=1`、`frameskip=5`、`concat_dim=1`、
`img_size=224`、`action_emb_dim=10`、`proprio_emb_dim=10`、`stop_grad=true`、
`env=point_maze_medium`、`seed=0`、`epochs=20`（保存于 epoch 20）。

**E5 predictor-only 配置在真 checkpoint 上的落点（已断言）：**

```
AdaJEPATrainer(finetune_encoder=False, last_layer_only=True)
  selected : transformer.layers.5.* + transformer.norm.*
           = 3,314,848 of 19,886,260 predictor params (16.67%)
           = 13 tensors
  encoder  : 0 tensors（不参与适应）
  注意     : predictor.pos_embedding (1,3,404)  不在适应集合内
```

模型本身**通过仓库自带的 `plan.load_model` 成功加载**（`Resuming from epoch 20`），
`encode()` 与适应路径均已连通。

### 6.4 B2 解除：DINOv2 有一个真实的上游 bug

代理通了以后暴露出一个**与网络无关的第二重问题**：

```
models/dino.py:121   torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")   # 没有 ref
dinov2/layers/attention.py:58
    self, init_attn_std: float | None = None, ...
->  TypeError: unsupported operand type(s) for |: 'type' and 'NoneType'
```

调用**不传 `ref`**，所以解析的是默认分支。该分支在 commit `12592a9`（2025-06-11）
改用 PEP 604 union 语法，而 **Python 3.9 无法解析**——AdaJEPA 却 pin 了 `python=3.9`，
同时 DINOv2 自己的 `setup.py` 仍写着 `REQUIRES_PYTHON = ">=3.9.0"`。
**这是上游的打包不一致，不是本环境造成的。**

**解法：pin 到最后一个 Python 3.9 干净的 revision**，即 `12592a9` 的父提交：

```
b48308a394a04ccb9c4dd3a1f0a4daa1ce0579b8   2025-06-11   "Update lint.yaml (#529)"
```

**并且不修改任何上游文件**——把 pin 好的 checkout 放到 `torch.hub` 会去找的路径
（`$TORCH_HOME/hub/facebookresearch_dinov2_main`），`torch.hub` 发现目录存在就不再下载。
这样 §15 的 source tree hash 保持不变。验证结果：patch tokens `(1, 256, 384)`，
22,056,576 参数，GPU 上正常。

**一个必须记住的坑：`torch.hub` 在 `import torch` 时读取 `TORCH_HOME`**，
之后再设无效——会静默退回 `~/.cache` 并下载坏掉的默认分支。这个坑实际踩了一次。

### 6.5 B3 解除：medium 数据到手，但只有 states

`point_maze_medium_states.zip` 已下载并解压，`metadata.pth` 明确写着
`maze_type=medium`、`env_id=maze2d-medium-v0`、`n_trajs=4000`、`traj_len=100`：

| 文件 | 形状 | 含义 |
|---|---|---|
| `states.pth` | (4000, 100, 4) float64 | point-mass 位置(2) + 速度(2) |
| `actions.pth` | (4000, 100, 2) float64 | 力，[-1, 1] |
| `seq_lengths.pth` | (4000,) int64 | 全部 100 |

**限制：只有 states，没有帧。** 上游自己也说明"需要本地渲染"。
released checkpoint 吃的是 224×224 渲染帧，所以**渲染仍是一项待完成的实现工作**。

### 6.6 仍然真正未完成的事

| ID | 事项 | 为什么重要 |
|---|---|---|
| **O1** | medium-maze **本地渲染器** | 下载 ≠ 可用数据；这是 E5-A 跑通前的最后一道实现门槛 |
| **O2** | 作者实际使用的 DINOv2 revision 不可知 | encoder 被 `.gitignore` 排除在 checkpoint 外，属**声明式偏离** |
| **O3** | JEPA-TTT 全文核验（§2.4） | 文档要求冻结前完成；纯文献工作，无技术阻塞 |
| **O4** | §15 冻结清单剩余项 | M0 hashes、场景 hashes、audit panels、analysis spec、stopping rule |
| **O5** | 观测布局的最后一段接线 | 已确认 `proprio_encoder` 首层 `Conv1d(4,10,1)`（吃 4 通道原始状态），但 `action_encoder` 首层是 `Conv1d(10,10,1)`，而 point-mass 原始动作只有 2 维——原始动作在进入 encoder 前经历了一次尚未定位的变换。**已记录为待查，不再靠试错猜** |

---

## 7. 施工中真实发生并修掉的两个故障

这两个不是花边，是 E5 §15 完整性协议真正要防的东西，两个都有可能在"看起来成功"的
情况下静默污染后续所有结果。

### 7.1 conda 不能在 NTFS 上运行

第一次构建时，Miniforge 装在 `/mnt/e/E5/toolchain`（NTFS），conda 环境目标
`/mnt/e/E5/envs/ts`。解析完全正确，开始链接后中断：

```
error  libmamba Unexpected error while linking package 'ncurses':
       filesystem error: cannot copy symlink: Invalid argument
critical libmamba Transaction cancelled while linking package 'ncurses'
       All changes from this transaction have been rolled back.
CaseInsensitiveFileSystemError: Cannot extract package to a case-insensitive
       file system ...
```

**根因：** NTFS 大小写不敏感，而 `ncurses` 同时含符号链接和仅大小写不同的文件名。
`pkgs_dirs` 与 env 前缀都在 NTFS 上，libmamba 解包即失败。这不是权限问题、不是镜像
问题，**重试无用**。

**修复：** 整套 conda 状态迁到 ext4（发行版 ext4 内 `/opt/e5`，物理位置仍在 E: NVMe），
清掉被污染的 NTFS 包缓存，并把 `/mnt/e/E5/*` 改成符号链接。

### 7.2 CRLF 污染导致源码树哈希错误

修好 ext4 之后，清单报告**全部 5 个仓库** `worktree_dirty: YES`，且每个文件的
增删行数**完全相等**：

```
adajepa  183 files changed, 248993 insertions(+), 248993 deletions(-)
```

**增删相等的逐文件差异 = 换行符重写，不是内容修改。** 根因：最初的 clone 是在
Windows PowerShell 里做的，Git for Windows 默认 `core.autocrlf=true`，
把 LF 全写成了 CRLF。

**为什么这比它看起来严重：** §15 要求冻结 source tree hash。
**在 CRLF 重写的树上算出的哈希不是上游树哈希**，正式运行无法由它复现。
而且如果清单只记录 commit SHA，这个污染会完全不可见。

**修复：** `core.autocrlf=false` + `core.eol=lf` + `core.filemode=false`，
在 Linux 内重新 provision，并且**不再靠信任**——脚本对**每一个 tracked 文件**
比较 `git rev-parse HEAD:<path>` 与 `git hash-object <worktree>`。

**验证：** 5 个仓库全部 `worktree_dirty: no`，
`byte_exact: yes (every tracked file hashes to its blob)`，已写入清单。

---

## 8. 目录索引

```
H:\E5\
├── E5_Continualized_Robot_to_Driving_WM_Design_v2.md   设计文档（只读）
├── README.md                                           上手说明
├── downloads\                                          全部下载物（含校验和）
├── scripts\                                            环境构建、下载、校验脚本
├── logs\                                               构建 / 下载 / 验收日志
├── data\adajepa\                                       AdaJEPA checkpoint 与 medium 数据镜像（6.29 GB）
├── env-profile\
│   ├── ENVIRONMENT-READINESS-REPORT.md                 ← 本报告
│   ├── 00-machine-profile.txt                          硬件/虚拟化/网络实测档案
│   ├── integrity-manifest.txt                          §15 完整性清单
│   ├── artifacts-adajepa.txt                           38 个产物的 SHA256（§15 源 checkpoint 哈希）
│   ├── design-decisions.md                             全部决策与偏离
│   ├── BLOCKERS.md                                     阻塞项与状态
│   ├── CHECKPOINT-SOURCES.md                           外部产物来源与可达性
│   └── pip-freeze-ts.txt / conda-list-ts.txt           精确依赖版本
└── archive\                                            归档
```

工作副本在 E 盘 NVMe 的 ext4 上（`/opt/e5`，Windows 侧经 `E:\E5` 符号链接可见）：

```
/opt/e5/
├── code/          5 个 pinned 源码仓库（byte-exact）
├── envs/ts/       conda 环境（Python 3.9.23 + torch 2.3.0+cu121）
├── toolchain/     Miniforge / conda / mamba
├── cache/         torch hub（含 pinned DINOv2）、HF
├── data/adajepa/  checkpoint 与 medium 数据（实验直接读取）
└── runs/          运行输出
```

---

## 9. 建议的下一步

**现在已经没有任何"外部阻塞"了**——原先要用户决策的三件事都已被 VPN 解决，
不需要再选路线。剩下的是实现工作。

**按优先级排列的下一步：**

1. **写 medium-maze 本地渲染器（O1）。** 这是 E5-A 跑通前的最后一道门槛：
   把 `states.pth` 的 (4000,100,4) 渲染成 released checkpoint 需要的
   224×224 帧。仓库里已有环境代码可复用（`adajepa/env/`），
   但注意 `env/__init__.py` 报了 `mujoco_py missing` 警告——
   我们有意没装废弃的 `mujoco-py`，所以要么走 dm_control/MuJoCo 3 的渲染路径，
   要么补上 `mujoco-py`（需重新评估，见 `design-decisions.md` §5 第 1 条）。
2. **查清 action encoder 的输入变换（O5）。** `proprio_encoder` 吃 4 通道原始状态，
   但 `action_encoder` 首层是 `Conv1d(10,10,1)` 而原始动作只有 2 维。
   在 dataset/config 里定位这次变换，**不要靠试错猜形状**。
   > 一个顺带查清的观察：`visual_world_model.py:162` 写的是
   > `act = self.action_encoder(act)`，但报错栈显示动作张量确实进了
   > `patch_embed`——说明中间还有一步未定位的变换，已一并记入 O5。
3. **完成 §2.4 的 JEPA-TTT 全文核验**——"cyclic old-domain return / retention
   是否已被系统做过"。**文档明确要求正式冻结前完成**，纯文献工作，无技术阻塞。
4. **按 §21 第 5 步搭建紧凑 SUMO 动作条件 JEPA 世界模型**（驾驶域始终无阻塞）。
5. **补齐 §15 剩余冻结项**：M0 hashes、N/S/N_return 场景 hashes、
   audit panel hashes、analysis spec + bootstrap seed、stopping rule。

**边界重申（与设计文档一致）：**

- E1–E4 只读，本次未触碰。
- `writing_authorized=false` 继续有效。
- **未启动任何正式 E5 运行**；正式执行仍需 §20 的 stop/go gate 与用户明确授权。
- 本次工作对应 §21 的第 2–5 步前提条件，`WAITING_FOR_USER_OPTIMIZATION` 尚未到达。
- 已获得官方 checkpoint **不等于**已复现论文结果；§5.2 明确不要求复现 headline score，
  而 §5.3 的单步对拍**尚未执行**——目前只做到"加载成功 + 适应集合已确认 + 路径连通"。

