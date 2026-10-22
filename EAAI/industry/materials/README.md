# EAAI 产业研究本地资料库

收集日期：2026-10-14。按用户提供的 35 个来源链接建立基础集合，补入 Cosmos 论文、华为年报、Wayve 技术流程与 GAIA-4，并复用 MILE / Waymax 现有全文。此为定向研究资料集，不冒充系统综述的完整检索结果。

**42 条资料记录；16 份 PDF（10 篇研究论文，其中 2 篇复用既有文件；其余为 3 份年报和 3 份公告）；24 个官方/项目网页；4 个固定 commit 的代码与文档压缩包。**

先读 [研究问题与阅读顺序](../RESEARCH_QUESTIONS.md)，也可打开 [离线浏览目录](index.html)。机器清单：[catalog.csv](catalog.csv)、[download_manifest.json](download_manifest.json)。PDF 校验了文件头、可打开页数和题名文本匹配，代码 ZIP 校验了 CRC，全部登记 SHA-256。完整下载不等于完成全文科学编码或复现。

## 正文与补充材料

逐篇页码与仓库版本见 [补充资料索引](SUPPLEMENTS.md)。

正文 PDF 原样保留，包含已检测到的附录/补充说明（4 篇论文出现对应标记；标记是定位线索，不是逐页完整性结论）。已检查论文 landing page 和关联项目页的独立补充文件入口；本批未发现另需单独下载且明确标注为 SI 的文档链接。公开代码及仓库内文档另存为 4 个固定版本 ZIP。网页正文另存为可离线阅读的 HTML 和 TXT。

演示视频、交互控件、训练数据及模型权重没有全部打包；网页的在线媒体链接保留。附录在正文 PDF 内，不重复拆出制造副本。年度报告不按“论文附录”统计。未获取到的材料明确列出，不以摘要代替正文。

## 尚未获得的原始正文

- D09 蔚来 2025-05-25 车型新闻：HTTP 567，浏览器只返回站点导航。相关 NWM 推送可查 D08/D10/D11 的官方 PDF 和 D12 年报，但这些不是 D09 的完整替代件。
- D34 Tesla CVPR 2026：HTTP 403，浏览器当前只显示活动已结束；已保存可见通知。原技术展项正文未成功保存，不能以当前页面确认历史算法细节。

## 按企业与资料类型阅读

| ID | 企业/机构 | 文献或页面 | 本地文件 | 状态 |
|---|---|---|---|---|
| D01 | XPENG | XPENG Showcases Physical AI & World Model at CVPR 2026 | [打开](D01/reader.html) | downloaded_html |
| D02 | XPENG | X-Foresight: A Joint Vision-Action Causal Forecasting Network via Predictive World Modeling | [打开](D02/PDFs/X-Foresight_A_Joint_Vision-Action_Causal_Forecasting_Network_via_Predictive_World_Modeling.pdf) | open_access_downloaded |
| D03 | XPENG | X-World: Controllable Ego-Centric Multi-Camera World Models for Scalable End-to-End Driving | [打开](D03/PDFs/X-World_Controllable_Ego-Centric_Multi-Camera_World_Models_for_Scalable_End-to-End_Driving.pdf) | open_access_downloaded |
| D04 | XPENG | X-Cache: Cross-Chunk Block Caching for Few-Step Autoregressive World Models Inference | [打开](D04/PDFs/X-Cache_Cross-Chunk_Block_Caching_for_Few-Step_Autoregressive_World_Models_Inference.pdf) | open_access_downloaded |
| D05 | XPENG | X-Foresight — A Joint Vision-Action Causal Forecasting Network via Predictive World Modeling | [打开](D05/reader.html) | downloaded_html |
| D06 | XPENG | X-World - 可控制的以自我为中心的多摄世界模型 | [打开](D06/reader.html) | downloaded_html |
| D07 | XPENG | X-Cache · Cross-Chunk Block Caching | [打开](D07/reader.html) | downloaded_html |
| D08 | NIO | NIO Inc. Reports Unaudited First Quarter 2025 Financial Results | [打开](D08/PDFs/NIO_Inc._Reports_Unaudited_First_Quarter_2025_Financial_Results.pdf) | official_alternative_pdf_downloaded |
| D09 | NIO | NIO 20250525001 | 未获得正文 | failed_after_attempt |
| D10 | NIO | NIO Inc. Provides January 2026 Delivery Update | [打开](D10/PDFs/NIO_Inc._Provides_January_2026_Delivery_Update.pdf) | official_alternative_pdf_downloaded |
| D11 | NIO | NIO Inc. Provides June and Second Quarter 2026 Delivery Update | [打开](D11/PDFs/NIO_Inc._Provides_June_and_Second_Quarter_2026_Delivery_Update.pdf) | official_alternative_pdf_downloaded |
| D12 | NIO | NIO 2025 Annual Report | [打开](D12/PDFs/NIO_2025_Annual_Report.pdf) | open_access_downloaded |
| D13 | Momenta | 技术路线 | [打开](D13/reader.html) | downloaded_html |
| D14 | Momenta | Momenta R7，物理AI序章 | [打开](D14/reader.html) | downloaded_html |
| D15 | Momenta | Momenta R7世界模型，上车凯迪拉克 | [打开](D15/reader.html) | downloaded_html |
| D16 | Momenta | Momenta R7世界模型即将推出，上汽大众旗舰ID. ERA 9X 全球首发搭载！ | [打开](D16/reader.html) | downloaded_html |
| D17 | Huawei | 华为发布乾崑智驾ADS 4等解决方案 携手伙伴共向未来 | [打开](D17/reader.html) | downloaded_html |
| D18 | Huawei | HUAWEI ADS™ - HUAWEI Intelligent Automotive Solution | [打开](D18/reader.html) | downloaded_html |
| D19 | OpenDriveLab | World Engine: Towards the Era of Post-Training for Autonomous Driving | [打开](D19/PDFs/World_Engine_Towards_the_Era_of_Post-Training_for_Autonomous_Driving.pdf) | open_access_downloaded |
| D20 | OpenDriveLab | GitHub - OpenDriveLab/WorldEngine: WorldEngine: Towards the Era of Post-Training for Autonomous Driving · GitHub | [打开](D20/reader.html) | downloaded_html |
| D21 | Waymo | The Waymo World Model: A New Frontier For Autonomous Driving Simulation | [打开](D21/reader.html) | downloaded_html |
| D22 | Waymo | Waymax: An Accelerated, Data-Driven Simulator forLarge-Scale Autonomous Driving Research | [打开](D22/reader.html) | downloaded_html |
| D23 | Waymo | GitHub - waymo-research/waymax: A JAX-based simulator for autonomous driving research. · GitHub | [打开](D23/reader.html) | downloaded_html |
| D24 | Waymo | Beginning fully autonomous operations with the 6th-generation Waymo Driver | [打开](D24/reader.html) | downloaded_html |
| D25 | Wayve | Dreaming about driving - autonomous vehicles | [打开](D25/reader.html) | downloaded_html |
| D26 | Wayve | Wayve Labs: Building Embodied AI for the Real World | [打开](D26/reader.html) | downloaded_html |
| D27 | Wayve | GAIA-1: A Generative World Model for Autonomous Driving | [打开](D27/PDFs/GAIA-1_A_Generative_World_Model_for_Autonomous_Driving.pdf) | open_access_downloaded |
| D28 | Wayve | GAIA-2: A Controllable Multi-View Generative World Model for Autonomous Driving | [打开](D28/PDFs/GAIA-2_A_Controllable_Multi-View_Generative_World_Model_for_Autonomous_Driving.pdf) | open_access_downloaded |
| D29 | Wayve | GAIA-3: Scaling World Models to Power Safety and Evaluation - Wayve | [打开](D29/reader.html) | downloaded_html |
| D30 | Wayve | GitHub - wayveai/mile: PyTorch code for the paper "Model-Based Imitation Learning for Urban Driving". · GitHub | [打开](D30/reader.html) | downloaded_html |
| D31 | Xiaomi | Xiaomi Auto World Model: A Joint World Model Integrating Reconstruction and Generation for Autonomous Driving | [打开](D31/PDFs/Xiaomi_Auto_World_Model_A_Joint_World_Model_Integrating_Reconstruction_and_Generation_for_Autonomous_Driving.pdf) | open_access_downloaded |
| D32 | Xiaomi | XiaomiAuto WorldModel — Joint World Model for Autonomous Driving | [打开](D32/reader.html) | downloaded_html |
| D33 | Li_Auto | Li_Auto 2025 Annual Report | [打开](D33/PDFs/Li_Auto_2025_Annual_Report.pdf) | open_access_downloaded |
| D34 | Tesla | Tesla tesla-x-cvpr-2026 | [打开](D34/browser_event_notice.txt) | historical_body_unavailable |
| D35 | NVIDIA | Cosmos-Drive-Dreams: Scalable Synthetic Driving Data Generation with World Foundation Models | [打开](D35/reader.html) | downloaded_html |
| D36 | NVIDIA | Cosmos-Drive-Dreams: Scalable Synthetic Driving Data Generation with World Foundation Models | [打开](D36/PDFs/Cosmos-Drive-Dreams_Scalable_Synthetic_Driving_Data_Generation_with_World_Foundation_Models.pdf) | open_access_downloaded |
| D37 | Huawei | Huawei 2025 Annual Report | [打开](D37/PDFs/Huawei_2025_Annual_Report.pdf) | open_access_downloaded |
| D38 | Wayve | Wayve Technology: Solving Self-Driving with Embodied AI | [打开](D38/reader.html) | downloaded_html |
| D39 | NVIDIA | GitHub - nv-tlabs/Cosmos-Drive-Dreams: Cosmos-Drive-Dreams: Scalable Synthetic Driving Data Generation with World Foundation Models · GitHub | [打开](D39/reader.html) | downloaded_html |
| D40 | Wayve | GAIA-4 World Model - Wayve | [打开](D40/reader.html) | downloaded_html |
| L_B21 | Wayve | Model-Based Imitation Learning for Urban Driving | [打开](../../../library/library/pdf/Model-Based_Imitation_Learning_for_Urban_Driving.pdf) | reused_existing_pdf |
| L_X08 | Waymo | Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research | [打开](../../../library/library/pdf/2023_X08_Waymax_An_Accelerated_Data_Driven_Simulator_for_Large_Scale_Autonomous_Driving_Research.pdf) | reused_existing_pdf |
