# EAAI 研究地图与证据链

中心问题：驾驶世界模型更新后，如何把新域适应、旧能力保持、决策效用和部署约束放在同一条可检查的证据链上？

```mermaid
flowchart LR
  A[产业部署位置与用途] --> B[明确更新对象]
  B --> C[学术机制与迁移条件]
  C --> D[旧与新场景的预测评价]
  D --> E[候选排序与首动作]
  E --> F[闭环行为与资源约束]
  F --> G[接受 拒绝 回滚]
```

每条箭头都是待检查的接口，不能因上一层改善就默认下一层成立。完整定位与建议正文结构见 [POSITIONING](../EAAI/POSITIONING.md)。

| 研究问题 / 正文位置 | 学术与产业材料 | 自有实证 | 当前结论边界 |
|---|---|---|---|
| 范围与证据方法 | [语料说明](CORPUS_GUIDE.md)、[编码规范](../research/evidence/_SCHEMA.md) | 各分支协议和版本记录 | 定向综述与案例深读；没有伪造系统综述筛选流程 |
| 车端、云端仿真与训练链条 | [产业分析](../EAAI/industry/writing_corpus/SURVEY_ANALYSIS.md)、[技术模型](../EAAI/industry/writing_corpus/companies/technical_models.md) | 不用自有缩比实验代表厂商系统 | 部署状态与算法性能证据分开 |
| 更新什么、保持什么 | [持续学习桥接](../EAAI/industry/writing_corpus/CONTINUAL_LEARNING_BRIDGE.md)、[学术目录](LITERATURE_INDEX.md) | E1/E2受控适应；E3离线跨城 | 机器人/通用机制迁移有假设；OTA和缓存变化不能替代参数持续学习证据 |
| 预测如何进入决策 | [评价协议建议](../EAAI/industry/writing_corpus/EVALUATION_PROTOCOL.md) | E1/E2预测—成功率；E5读出/规划诊断 | 区间跨零不等于等效；读出/规划失败限制行为推断 |
| 长序列保持与可塑性 | 学术保持/适应编码 | [E4审计](../EAAI/E4_AUDIT_AND_REBUILD.md)、[v2设计](../EAAI/E4_V2_DESIGN.md) | v1缺基线且时点错误，v2无正式结果 |
| 发布验收、时延与回退 | [产品证据](../EAAI/industry/writing_corpus/companies/production_evidence.md) | [HIL预实验](../hil_v1/README.md) | 主机模拟、单目标参与、双独立目标验证分别标示；不推导道路安全认证 |

写作优先顺序：先锁定定义与证据口径，再完成部署图谱、机制映射和更新后评价框架；实证章节保留阴性结果、协议偏离和缺失项。后续任务见 [当前状态](../EAAI/PROJECT_STATUS.md)，不因仓库重构自动启动新实验。
