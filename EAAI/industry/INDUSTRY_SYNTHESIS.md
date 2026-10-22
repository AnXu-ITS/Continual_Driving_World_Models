# 车企算法与实际使用证据核查

> 后续深读已完成：[2026-10-16 写作语料库](writing_corpus/README.md)。新增算法全文编码及当前来源核查，修正了 D18 的 ADS5/WEWA2.0 版本归属，并恢复核查 D09/D34 正文。下面保留 2026-10-14 初始快照，不将旧抓取范围当作当前研究状态。

核验：2026-10-14。14 个系统/案例，16 个来源；其中包括供应商、自动驾驶企业及研究平台，不能统称整车厂。当前为定向核查，不是穷尽式产业系统综述。

“实际使用”分别指量产系统搭载、研发工作流应用、研究/道路原型；这些层级不能合并。企业性能表述仅作企业报告。本轮未运行任何企业算法。

| ID | 企业/系统 | 已公开机制与用途 | 部署证据与边界 | 来源 |
|---|---|---|---|---|
| I01 | XPENG / X-Foresight / VLA 2.0 | 联合未来视觉与动作；chunk 自回归、渐增长时域课程及时间重要性采样 | 官方称已集成 VLA 2.0；VLA 2.0 已量产；企业集成声明不是量产二进制审计；不能认定所有视觉生成组件车端实时运行 | [S01](https://www.xpeng.com/pressroom/news/019e95aed2899e8226228a028d650112) [S02](https://arxiv.org/abs/2605.24892) |
| I02 | XPENG / X-World | 给定运动输入生成未来视频；细节本轮仅官方说明 | not publicly established；不能把研发工作流里的 online RL 移写成量产车端持续梯度更新 | [S01](https://www.xpeng.com/pressroom/news/019e95aed2899e8226228a028d650112) |
| I03 | NIO / NIO WorldModel | 公开训练框架为 world model、SFT、closed-loop RL；网络细节不足 | 2025 年 5 月末 Banyan 推送；2026 年 6 月 18 日新版本推送；多车辆平台 OTA 支持版本迭代，不证明行驶中 WM 参数更新或旧域保持 | [S03](https://ir.nio.com/news-releases/news-release-details/nio-inc-reports-unaudited-first-quarter-2025-financial-results) [S04](https://ir.nio.com/zh-hant/news-releases/news-release-details/nio-inc-provides-june-and-second-quarter-2026-delivery-update/) |
| I04 | Momenta / R7 / Cadillac XT5 PHEV | 企业描述物理交互与运动预测；可执行网络接口未披露 | 2026-09 公告称 XT5 PHEV 上市搭载 R7；部署归属来自供应商，因果理解和性能描述属于企业声明，不是独立实验 | [S05](https://www.momenta.cn/article/609.html) |
| I05 | Huawei / ADS 4 / WEWA | 云端 World Engine；车端 World Action Model | 官方年报全文与 ADS 4 发布正文已归档；支持云端 World Engine / 车端 WAM 架构的企业披露；WAM 不等同完整显式生成式 WM，性能宣称未独立验证 | [S06](https://www-file.huawei.com/admin/asset/v1/pro/view/dec782afd1544f558c32fc76e3141334.pdf) |
| I06 | Waymo / Waymo World Model | 基于 Genie 3 适配驾驶；动作、布局、语言条件；相机与 lidar 输出 | not publicly established for this generative simulator；Driver 的道路里程不能证明该生成器车端执行；real-time simulation 不等于车端控制周期 | [S07](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/) |
| I07 | Wayve / Dreaming about driving prototype | 先从数据训练预测模型，再借助想象学习驾驶行为 | 2018 企业道路演示；同时披露转向扭矩限值干预；有限原型演示，不等同 GAIA、当前量产或无干预道路验证 | [S08](https://wayve.ai/thinking/dreaming-about-driving/) |
| I08 | Wayve / MILE | 模型式模仿学习；WM 与驾驶策略训练/推理实现；CARLA 0.9.11 | 该仓库不证明量产搭载；不是 GAIA 源码，也不是 Wayve 量产软件；公开可用不等于本项目已复现 | [S09](https://github.com/wayveai/mile) |
| I09 | Wayve / GAIA-2 | latent diffusion；ego 动力学、agent 配置、环境与道路语义条件；多相机一致生成 | not publicly established；论文方法与 MILE/量产驾驶模型分开；不将模拟能力写成车端 WM | [S10](https://arxiv.org/abs/2503.20523) |
| I10 | Xiaomi Auto / WorldRec / WorldGen / JWM | 稀疏 3D queries/3D Gaussian 重建；生成模块双向预训练及因果微调；两者融合 | not publicly established；技术报告不自动证明量产部署；不能把 online causal video generation 解释为在线参数学习 | [S11](https://arxiv.org/abs/2605.18137) |
| I11 | Li Auto / Proprietary world model | 年报描述生成物理合理场景；未披露完整网络 | not publicly established；这是企业研发实际使用的披露，不能推导车端实时 WM 或独立安全收益 | [S12](https://ir.lixiang.com/static-files/fb9e1598-72c6-4d7e-8a5a-b125a759104b) |
| I12 | Tesla / FSD demo / Video Generation demo | 官方同一活动分别展示端到端 FSD 与可控视频生成 | 活动列 FSD demo rides；展项并列不能证明 FSD 内部显式运行完整生成式 WM；不作为核心车端 WM 阳性案例 | [S13](https://www.tesla.com/event/tesla-x-cvpr-2026) |
| I13 | OpenDriveLab et al. / WorldEngine | 真实日志重建交互环境并生成长尾变化，支持驾驶策略 RL 后训练 | 论文称 resulting policy 经量产规模系统及道路测试；作者报告；不能因名称或关联而等同华为完整 WEWA 生产源码；道路表现非本项目实验 | [S14](https://arxiv.org/abs/2606.19836) [S15](https://github.com/OpenDriveLab/WorldEngine) |
| I14 | Waymo / Waymax | JAX 驾驶研究仿真框架 | no production on-vehicle claim from this repository；不是 2026 生成式 Waymo World Model 的开源实现 | [S16](https://github.com/waymo-research/waymax) |

## 可用于 EAAI 正文的分层结论

1. **产品对应较明确**：XPENG X-Foresight/VLA 2.0、NIO NWM 和 Momenta R7 有一手发布或车型对应记录。其支持“企业声明的集成/搭载”，不能替代生产软件独立审计。
2. **研发实际使用**：XPENG X-World、Waymo World Model 和理想自研 WM 有训练、仿真或评价用途说明。方法在研发中有用途，不意味着同一生成模型在车端实时运行。
3. **方法公开但部署仍需补证**：GAIA-2、小米 JWM 可确认技术摘要。MILE、WorldEngine、Waymax 可检查研究代码；本轮没有复现。
4. **持续学习仍是独立证据问题**：当前核查未建立这些系统的车端持久参数更新及独立旧场景保持保证。NIO 的多个版本支持发布历史；不能由 OTA 推导 continual learning。

## 对用户原清单的修订

- 保留原清单完整副本于 `user_supplied/`，原文件没有覆盖。新增表只把实际读取到的证据提升为已核查。
- 小米论文原题为 *Xiaomi Auto World Model*，不是清单中的 *Xiaomi EV World Model*。
- 华为发布正文已成功下载（D17），年报完整 PDF 已保存（D37），此前只读搜索摘录的限制已解除；具体性能指标仍是企业宣称。
- WorldEngine 的代码和数据许可分开记录；不把研究平台标为完整生产源码。
- 不把开放代码标记写成“本机已复现”；MILE 权重仅确认仓库存在入口。
- X-Cache、GAIA-1/2/3/4、NVIDIA Cosmos 等已纳入本地资料库；这不等于已经完成逐篇科学编码。

## 本地归档更新

完整来源集合见 [42 条资料目录](materials/README.md)；研究顺序见 [研究问题](RESEARCH_QUESTIONS.md)。本表保留初始 14 个系统的核查框架，不把 42 条资料记录当作 42 个独立系统。Tesla 当前官网只显示活动结束，本轮未保存到历史展项正文，I12 不作为阳性部署证据。

## 审查范围

企业公告：读取支持具体声明的正文。论文：本轮主要核查摘要与身份，未进行全文方法/指标复核。源码：读取官方仓库说明及明确出现的许可证，未安装或运行。未公开/本轮未核实表示证据边界，不表示技术不存在。

机器可读字段见 [industry_evidence.csv](industry_evidence.csv)；逐来源定位、读取范围见 [source_registry.json](source_registry.json)；引文入口见 [industry_sources.bib](industry_sources.bib)。Web 来源可变，以上是核查日的记录。
