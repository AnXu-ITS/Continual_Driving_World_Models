from pathlib import Path
import json
from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH

R=Path(__file__).resolve().parent
A=json.loads((R/'analysis_results.json').read_text('utf-8'))
D=Document();sec=D.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.8);sec.bottom_margin=Cm(1.7);sec.left_margin=Cm(1.9);sec.right_margin=Cm(1.9)
sec.header_distance=Cm(.8);sec.footer_distance=Cm(.8)
for n,size in [('Normal',10.5),('Title',22),('Subtitle',11),('Heading 1',16),('Heading 2',12),('Heading 3',11)]:
 s=D.styles[n];s.font.name='Calibri';s.font.size=Pt(size);s.font.color.rgb=RGBColor(0,0,0)
 s.element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
 s.paragraph_format.space_after=Pt(6);s.paragraph_format.line_spacing=1.12
D.styles['Normal'].paragraph_format.widow_control=True
for style in D.styles:
 if style.type==1:
  pp=style.element.find(qn('w:pPr'))
  if pp is not None:
   for border in list(pp.findall(qn('w:pBdr'))):pp.remove(border)
for name in ['Caption','Header','Footer']:
 D.styles[name].font.color.rgb=RGBColor(70,70,70)
 D.styles[name].font.bold=False
D.styles['Subtitle'].font.italic=False
header=sec.header.paragraphs[0];header.text='T IV  •  E1–E5 实验设计与证据核验';header.style='Caption'
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('技术分析报告  |  2026年10月13日  |  ')
fld=OxmlElement('w:fldSimple');fld.set(qn('w:instr'),'PAGE');footer._p.append(fld)
for r in footer.runs:r.font.size=Pt(8)
plain=[]
def p(t,style=None):
 plain.append(t);return D.add_paragraph(t,style)
def h(t):plain.append('\n'+t);D.add_heading(t,2)
def page(t):
 if len(D.paragraphs)>0:D.add_page_break()
 plain.append('\n\n'+t);D.add_heading(t,1)
def table(head,rows,widths=None):
 plain.append(' | '.join(head));plain.extend(' | '.join(map(str,r)) for r in rows)
 t=D.add_table(rows=1, cols=len(head));t.autofit=False
 if widths:
  for col,w in zip(t.columns,widths):col.width=Cm(w)
 for c,tx in zip(t.rows[0].cells,head):c.text=tx
 for row in rows:
  for c,tx in zip(t.add_row().cells,row):c.text=str(tx)
 for i,row in enumerate(t.rows):
  if widths:
   for cell,w in zip(row.cells,widths):cell.width=Cm(w)
  trPr=row._tr.get_or_add_trPr();cant=OxmlElement('w:cantSplit');trPr.append(cant)
  if i==0:
   rep=OxmlElement('w:tblHeader');trPr.append(rep)
  for c in row.cells:
   tc=c._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
   for tag in ['top','bottom','left','right']:
    el=OxmlElement('w:'+tag);el.set(qn('w:w'),'85');el.set(qn('w:type'),'dxa');mar.append(el)
   tc.append(mar)
   borders=OxmlElement('w:tcBorders')
   for tag in ['top','left','bottom','right']:
    el=OxmlElement('w:'+tag);el.set(qn('w:val'),'single');el.set(qn('w:sz'),'4');el.set(qn('w:color'),'D5D9DE');borders.append(el)
   tc.append(borders)
   if i==0:
    sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'EDF0F3');tc.append(sh)
   for par in c.paragraphs:
    par.paragraph_format.space_after=Pt(2);par.paragraph_format.line_spacing=1.05
    for r in par.runs:r.font.size=Pt(9);r.bold=(i==0)
 D.add_paragraph().paragraph_format.space_after=Pt(0)
 return t
def fmt(x,n=4):return f'{x:.{n}f}'
def interval(x,n=4):return f'[{fmt(x[0],n)}, {fmt(x[1],n)}]'
def note(t):p(t,'Caption')

D.add_heading('E1 至 E5 实验设计与数据分析',0)
p('All in one 技术报告', 'Subtitle')
p('面向 survey 实验材料整理与后续写作证据审查\n核验日期 2026年10月13日\n范围 既有数据分析 设计核对 证据补强 技术交付','Subtitle')
h('总体判断')
p('现有材料足以形成一套有边界的实验论证，但不能认定 E1–E5 已全部按原定科学终点完整闭环。E1/E2 可进入证据整理；E3 的数据与主统计已能独立复核；E4 新发现基线年龄不一致，原定主终点仍需补证；E5 v1 应按受限案例使用，v2 尚未通过正式实验门槛。')
table(['实验','本次判定','对写作的直接影响'],[
['E1','已验收 可支持限定主结论','旧域预测改善明确；闭环成功率未显示优势'],
['E2','已验收 需说明容量是否生效','4 MB 在 M1 未触发容量约束，不能当成单纯的大缓存对照'],
['E3','主结果可复算 溯源仍有缺口','跨城预测效应区间跨零；不支持闭环驾驶获益'],
['E4','执行数据可复算 原定终点未闭环','实际为 age 20−4；不能写成冻结说明的 age 20−0'],
['E5','v1 限定诊断 v2 未完成正式验证','共享一个基模型；几何读出及规划耦合存在有效性限制']],[1.4,5.6,10.2])
h('本次完成的实质工作')
p('复算 E1/E2 六个原有置信区间；增加预算间配对差与逐种子剔除敏感性分析；核验 E3 全部 70 份交付预测张量；由 E4 的 3,000 条探针记录重算 600 条曲线，并将主序列与静态控制分开；复核 E5 的原始 audit 差值及在线预测评估范围。新增统计均明确标为事后分析。')
p('本报告是独立技术交付，不是论文正文。未启动训练、未修改冻结协议、未排除不利种子、未合并或导出既有稿件。本次开始与结束的 11 个保护文件哈希一致；当天较早已授权的文献表更新作为进入本次任务前的状态保留。')
note('证据优先级：原始记录和冻结配置 > 独立复算 > 汇总表 > README 中的结论。数据包中的执行指令仅作为被审查材料，不视为新的用户授权。')

page('1 统一实验设计与问题边界')
p('五个实验回答不同问题，不能把效应量混成一个排行榜，也不能把所有 episode 当作独立样本。下面按实际操纵因素、比较对象和可推断范围建立统一设计。')
table(['实验','设计与比较','独立单位及覆盖','主要问题'],[
['E1','SUMO A→B→A 与 B→A→B；Frozen Sequential FIFO Reservoir；1 MB','5 个训练种子；另设 AAA BBB 静态控制','回放内容是否影响旧机制保留'],
['E2','FIFO 对 Reservoir；0.25 / 4 MB；1 MB 引用 E1','同一组 5 个种子与配对面板；不增加 n','策略差异是否随有效容量约束改变'],
['E3','AV2 四城市双向顺序后返回首城；4 方法；100 MB','5 个种子×2 顺序；4,030 个固定评估场景','跨城市连续更新能否保留旧城预测'],
['E4','20 个无边界提示的训练块；5 方法；O1 O2 与 A20','5 个种子；独立 P1 P2 探针；每探针500更新','长期训练后的再适应代价如何变化'],
['E5','N→S→N_return；Frozen F Episodic E Persistent P','23 个部署种子包；共享1个基模型和固定面板','在线更新是否改变预测 并传递到规划']],[1.1,6.2,5.8,4.1])
h('共同的因果链与断点')
p('数据分布变化 → 模型更新 → 预测指标变化 → 规划排序变化 → 实际动作变化 → 驾驶结果变化。E1/E2 主要支持前半段；E3 只有离线预测层；E4 的闭环读数存在天花板；E5 专门暴露预测到规划这一步可能失效。因此，预测误差下降不能自动被解释为驾驶更安全。')
h('冻结内容与本次新增内容')
p('冻结内容包括种子、训练预算、比较方法、原有指标与停止规则。本次不追溯更改这些项目。预算间配对差、留一法、主序列与控制组分开汇总、额外在线 episode 汇总属于事后核验或探索分析，不替代原主比较。')
p('“运行完成”指记录齐全；“原定终点完成”还要求执行与冻结设计一致；“写作证据可用”还要求统计单位正确且指标有效；“完全复现”则需要模型、环境、数据和版本链均可恢复。这四种状态在本报告中分别判断。')

page('2 E1 回放保留的设计与结果')
h('设计与估计量')
p('机制 A 为 yield，B 为 no_yield。SUMO 步长 0.2 s，历史 10 步、预测 15 步，闭环最长 150 步。每阶段名义采集 20,000 transitions，训练 1,000 次更新，batch 64；回放臂通常为 32 个当前样本加 32 个历史样本。隐藏维度 64，学习率 0.001。主比较使用第二机制学习结束的 M1，返回阶段另行报告。[S1]')
p('ΔE = E_FIFO − E_Reservoir，单位 m；ΔS = 100×(S_Reservoir − S_FIFO)，单位百分点。先在 episode 内聚合预测起点，再依次聚合 episode、ABA/BAB 顺序、种子。95% 区间按完整种子包重采样 10,000 次，RNG 90219。每 seed/regime 有 60 个预测 episode 和 60 个闭环 episode；独立 n 仍为 5。')
e1=[r for r in A['E12_primary'] if r['group']=='E1']
table(['主比较','均值','95% 区间','种子方向'],[[r['metric'],fmt(r['mean']),interval(r['ci']),f"正 {r['positive']} 负 {r['negative']}"] for r in e1],[4.0,2.5,6.2,4.5])
p('旧域预测结果支持 Reservoir 相对 FIFO 的优势；成功率差为 0 个百分点，区间仍容许小幅正向或负向效应，不能认定驾驶表现等效，也不能声称驾驶优势。失败驾驶记录保留在分母中。')
h('返回阶段的补充读数')
rr=[r for r in A['E12_recovery'] if r['group']=='E1']
table(['方法','返回更新0时 E_gap','返回更新1000时 E_gap'],[[m,fmt(next(x['E_gap'] for x in rr if x['arm']==m and x['update']==0)),fmt(next(x['E_gap'] for x in rr if x['arm']==m and x['update']==1000))] for m in ['frozen','sequential','fifo','reservoir']],[5.2,6,6])
note('本表仅含 ABA/BAB 的首域评估，5 seeds×2 orders 等权。端点是事后描述，不是恢复时间阈值，也未检验端点间方法差异。')
p('Reservoir 在返回开始时保留较多，而 FIFO/Sequential 在重新接触旧域后迅速降低误差；这提示保留与再学习不能用同一个指标代替。没有预设恢复容差，因此不能据此写“恢复耗时缩短”。')
h('执行与局限')
p('E1/E2 合计 15 个有效任务、720 个 checkpoint/regime 单元、43,200 条闭环记录；其中 15,600 条为缓存复用，不能算作新增独立测量。E1_61005 原失败与 retry1 均保留，只纳入验收通过的 retry1。AAA/BBB 用作静态控制，不混入主效应或上述返回表。场景与模型规模均有限，不能推广为所有世界模型的结论。')

page('3 E2 预算效应与缓存机制')
p('E2 延续 E1 的面板、种子和训练预算，只比较 FIFO 与 Reservoir 的 250,000 B 和 4,000,000 B 缓存。1,000,000 B 结果来自 E1，是参照点而不是新增重复实验。[S1]')
table(['预算与指标','均值','原有95%区间'],[[r['group']+' '+r['metric'],fmt(r['mean']),interval(r['ci'])] for r in A['E12_primary'] if r['group']!='E1'],[6.1,3,8.1])
h('容量约束是否真的生效')
table(['预算','M1 实际槽位','FIFO 旧域占比','Reservoir 旧域占比','触发容量约束'],[
['0.25 MB','139','0.00%','48.85%','两臂10/10单元'],
['1 MB','558','0.00%','49.80%','两臂10/10单元'],
['4 MB','1767–1786','49.94%','49.94%','两臂0/10单元']],[2.1,3.3,3.5,4.2,4.1])
p('这一缓存账本补强了机制解释：小容量 FIFO 在 M1 已不保留旧域，而 Reservoir 仍保留约一半旧域；4 MB 两臂尚未受容量限制。4 MB 时残余方法差异可以由样本抽样和训练随机路径等因素产生，不能全部归因于历史内容覆盖。容量指 payload 预算，不能与包括对象开销的进程内存混用。')
h('本次事后配对预算差')
table(['同种子配对的差中差','估计值','95%探索区间'],[[r['metric']+' 小预算−大预算',fmt(r['mean']),interval(r['ci_unadjusted_exploratory'])] for r in A['E2_exploratory_paired_budget_difference']],[7,3,7.2])
p('预测差中差为 0.1600 m，5/5 个种子同向，支持“容量约束生效时策略差异更大”的限定解释。成功率差中差区间为 [−3.00, 4.33] 个百分点，不能因为小预算区间不跨零而大预算跨零，就宣称两个预算的驾驶效应显著不同。')
note('差中差采用同一 seed 的 Δsmall−Δlarge，整包 bootstrap 10,000 次，RNG 90219；为本次新增、未作多重比较校正的探索分析。')
p('后续若要声称“大容量仍存在策略性遗忘差异”，应另立协议设计容量确实饱和的流长度或预算，不应修改本次有效结果，也不应增加种子直至显著。')

page('4 E3 跨城市预测的核验')
h('设计与数据层级')
p('后续 AV2 分支 E3 与早期 charter_v1 中许可未核验的 E3 是不同状态记录。已交付分支采用 PIT、MIA、ATX、DTW 四城市正反两个顺序，并返回首城。每条序列 5 个种子、Frozen/Sequential/FIFO/Reservoir 四方法，100 MB 回放；history 50 步、future 60 步，10 Hz。每槽 88,064 B，对应最多 1,135 槽。批量 32，回放臂为 16 当前加 16 历史样本。[S2 S3]')
p('固定测试集共 4,030 场景：PIT 1,001，MIA 1,018，ATX 1,005，DTW 1,006。主终点为 M3 返回之前三个旧城市的 focal ADE，正值 FIFO−Reservoir 表示 Reservoir 更好。场景并非 4,030 个完全独立的训练重复。')
table(['指标','差值 m','95% 区间 m','可接受解释'],[
['主终点 ADE','0.04899','[−0.00753, 0.10635]','方向偏向 Reservoir 但不确定'],
['次要 FDE','0.14343','[−0.03259, 0.31019]','同样未排除零或小幅反向效应']],[3,2.7,5.7,5.8])
p('原统计采用 paired crossed seed × provenance group bootstrap，10,000 次、RNG 91301，同一组采样在顺序间共享，城市→顺序→种子等权。四城 provenance group 数分别为 ATX 52、DTW 89、MIA 46、PIT 57；这些组的多重采样没有把固定四城变成随机城市总体。')
h('新增张量级复核')
p('此前已由全部 10 份 CSV 的 1,450,800 行独立复算主效应。本次再从 70 份 NPZ 中读取 predictions、gt、valid，禁用 pickle，直接按有效时间步计算 ADE，并按固定第60步计算 FDE。共验证 282,100 个交付预测对应项，按 checkpoint/method 单元比较排序后的误差分布，ADE 与 FDE 最大绝对差均为 0。')
p('这一步增加了从坐标张量到误差表的数值一致性证据，但不构成对 object 类型 scenario_id 映射的独立核验。不能将 282,100 与全部 1,450,800 CSV 行等同：前者覆盖交付的预测张量子集，后者还含其他评估检查点。')
h('证据边界')
p('该实验支持真实数据上的跨城预测分析，不测试闭环控制、碰撞或安全。4/5 种子主差值为正，置信区间跨零；不能表述为方法等效或泛化能力已被证明。AV2 获取及许可记录仍需归档；源码 delivery_status.py 与冻结清单的差异还需版本证明。两项不由统计一致性自动消除。')

page('5 E4 原定设计与实际执行的差异')
p('E4 采用 20 blocks×20,000 transitions 的长期流，每 1,000 次到达触发 25 次更新；主流不提供块边界标签。方法为 Frozen、Sequential、Reservoir、DualMemoryInspired、ReservoirCBPInspired；后两者为本项目启发式实现，不应写成对原论文算法的忠实复现。[S2 S3]')
p('回放上限 4 MB，每段 2,033 B，最多 1,967 槽。DualMemory 批次为 16 当前+8近期+8长期；CBP 配置为512个速度头单元、EMA 0.99、maturity 500、替换率10⁻⁵。P1/P2 探针使用独立适应数据、复制权重与新优化器，关闭主回放与 CBP，适应500步，记录 u=0/50/100/250/500。')
table(['核对项目','冻结说明或设计','交付与实际计算'],[
['主年龄差','D_m = C_m,20 − C_m,0','age_baseline 明确为4；实际20−4'],
['probe_ages 字段','冻结 JSON 中为 [0,2]','所有正式探针为 [4,8,12,20]'],
['闭环年龄说明','0/4/8/12/20','交付300单元只覆盖4/8/12/20'],
['主差值复算','ΔP = D_R − D_CBP','−0.021554；只验证20−4的算术'],
['原汇总范围','阅读时易被理解为 O1/O2','history 与 behavior 汇总实际含 A20']],[3.1,6.8,7.3])
h('为何不能把复算通过等同于设计验收')
p('本次从3,000条原始记录重建600条完整曲线，确认为5 seeds×3 orders×5 methods×4 ages×2 probes，每条5个更新点。主差值只使用O1/O2，结果与原报告一致。然而原复算脚本使用 min(ages) 与 max(ages)，因此缺少 age0 时会自然变为20−4。它没有证明冻结声明的20−0已经完成。')
p('已交付的恢复副本和真实400行备份同样没有 age0。dev 中的0/2不能替代正式数据；Frozen 的重复模型状态也不能在未核验权重、probe RNG和优化器条件时自动充当所有方法的 age0。')
h('处置决定')
p('保留全部现有结果，将 −0.021554 明确标为“已执行的 age20 相对 age4 对比”。若实验机器存在原始 age0，应补传并保持原评估条件；若存在正式开始前已批准的年龄修订，应补交时间戳、哈希及差异链；若均不存在，原定主终点应标为未完成或协议偏离，不追溯改写冻结文件。')
note('这一发现修正了此前只按复算 PASS 判断 E4 已完整闭环的口径。当前结论以本次设计对照为准。')

page('6 E4 重新分组后的统计结果')
h('已执行的探针比较')
e4=A['E4_executed_primary'];p(f"主序列 O1/O2 的 ΔP 为 {fmt(e4['mean'],6)}，95% 种子包 bootstrap 区间 {interval(e4['ci'],6)}，n=5，10,000次，RNG 91401。正值有利 CBP；区间跨零，因此未显示 CBP 的稳定优势。这里的 D 只能解释为 C20−C4。")
table(['方法','主序列 C4','主序列 C20','主序列 D','A20 控制 D'],[[m,fmt(next(x['C4'] for x in A['E4_decomposition'] if x['method']==m and x['scope']=='main')),fmt(next(x['C20'] for x in A['E4_decomposition'] if x['method']==m and x['scope']=='main')),fmt(next(x['D20minus4'] for x in A['E4_decomposition'] if x['method']==m and x['scope']=='main')),fmt(next(x['D20minus4'] for x in A['E4_decomposition'] if x['method']==m and x['scope']=='stationary'))] for m in ['Frozen','Sequential','Reservoir','DualMemoryInspired','ReservoirCBPInspired']],[5.4,2.95,2.95,2.95,2.95])
p('在本次已执行的年龄跨度，Reservoir 与 CBP 的 D 均为负，即晚期 AULC 低于早期；不能反向写成“明确发现可塑性衰退”。AULC 同时受初始误差与学习曲线影响，必须结合 E(0)、E(500) 阅读，不能直接等同于纯粹学习速度。')
h('闭环与历史误差按主序列单独汇总')
table(['方法','age20 E_gap m','A/C/D 成功率','B 合流数','四机制混合成功率'],[[m,fmt(next(x['E_gap'] for x in A['E4_history_scopes'] if x['method']==m and x['scope']=='main')), '100%',str(int(next(x['B_merged'] for x in A['E4_behavior'] if x['method']==m)))+'/100',f"{next(x['mixture'] for x in A['E4_behavior'] if x['method']==m)*100:.2f}%"] for m in ['Frozen','Sequential','Reservoir','DualMemoryInspired','ReservoirCBPInspired']],[5.4,3.0,3.0,2.5,3.3])
note('均为5 seeds×2 orders等权。每 method/order/seed/mechanism 实测10个初态，所以B的100是重复面板记录的总分母，不是100个独立训练重复；A/C/D为每单元30个记录。E_gap是四机制等权描述值，各机制值见 analysis_results.json。')
p('A/C/D 全部达到成功率天花板，无法支撑方法优劣。B 的合流并非恒为零；原报告中“B never merges”的文字不适用于全部正式数据。原汇总 Frozen 的 B=18.67%来自混入A20的15单元，而主序列为15%；本表使用重新分组的范围，不覆盖或删除原表。')

page('E4 探针端点与机制分解补表')
p('本页为本次重新分组后的描述性补表，只含O1/O2，不混入A20。每行20条曲线来自5 seeds×2 orders×2 probes；它们仍嵌套在5个独立种子内。年龄age表示主流训练块数，u表示复制模型在独立探针上的更新数，两者不能混淆。')
table(['方法与age','E u0','E u500','改善 E0−EU','归一化AULC'],[[x['method']+' '+str(x['age']),fmt(x['E0']),fmt(x['EU']),fmt(x['improvement']),fmt(x['C'])] for x in A['E4_endpoint_decomposition']],[5.9,2.7,2.7,3.0,2.9])
p('正的E0−EU表示探针内误差下降；负值表示端点上升。AULC还整合中间的50、100、250更新点评估，所以端点改善不能替代整条曲线。也不能把主流年龄增长引起的AULC变化，全部归结为相同初始水平下的学习能力变化。')
h('主序列 age20 历史预测按机制报告')
table(['方法','A','B','C','D'],[[x['method']]+[fmt(x['per_mechanism'][c]) for c in ['A','B','C','D']] for x in A['E4_history_scopes'] if x['scope']=='main'],[5.9,2.825,2.825,2.825,2.825])
note('单位均为m；每机制先在其固定面板内评分，再按seed/order等权。上一页的E_gap为这四机制的等权混合描述，不能取代本表的机制分解。')

page('7 E5 部署更新实验的设计与结果')
h('实际执行单位与对照')
p('E5 v1 交付23个部署种子包，每包F/E/P三臂，共69个单元；每臂N、S、N_return各12个episode，共2,484个episode。F不更新，E按episode重置，P持续保留更新。可更新参数52,240/224,576，约23.26%，编码器固定。[S4 S5]')
p('全部69个单元均指向 /opt/e5/runs/bundles/bundle0/wm_base.pt。它们不是23个独立预训练模型；统计区间是在同一个基模型、同一固定audit面板下对部署随机性的条件推断。23个bundle编号不能掩盖这一限制。')
table(['P−E 差值','均值','95% 区间','解释'],[
['N保留 R_N_pred','0.003917','[−0.000433, 0.008394]','方向上更差 但区间跨零'],
['S变化 transfer_S_pred','0.003835','[−0.000364, 0.008136]','不支持稳定的正向迁移'],
['N返回 return_N_pred','−0.001951','[−0.005249, 0.001142]','相对post-S下降 未确认优势'],
['几何 R_N_geo','14.9241','[1.0876, 31.5793]','读出失效 不作有效主证据']],[4.9,2.5,6,3.8])
note('前三项为潜变量预测误差的差，不是米，也不是成功率。R_N_pred=N_after_S−N_before；return_N_pred=N_after_R−N_after_S；transfer_S_pred=S_after_S−S_before。上述区间沿用已独立复核的交付结果；最后一行仅为失效指标审计保留。')
h('可以支持的结论')
p('固定audit面板上，持续更新并未显示稳定的跨块保留或返回优势。E与F在重置后的audit差值恒为0，是生命周期与重置边界的结构性结果；它不说明E在episode内部没有发生学习。')
h('不能消除的历史限制')
p('v1 中存在候选动作与历史末动作的时间对齐缺陷、leader身份与几何gap读出问题。显著的几何差值不能修复无效测量。补充包明确没有历史正式freeze manifest、独立启动日志或运行前源码快照；62个文件的源码归档是在分析后产生，能帮助理解代码，但不能证明运行前预注册。')
p('因此，包名中的 Formal 仅作为原交付标签保留。对外宜写为“v1 部署实验的受限诊断结果”，不应写成严格预注册、完整版本链验证的正式确认性实验。')

page('8 E5 在线学习证据与规划门槛')
h('在线预测评估范围的纠正')
first=A['E5_online_S_first_episode_reported'];all12=A['E5_online_S_all12_exploratory']
p('源码108-check1-formal-analysis.py使用每个bundle的 ep_S[0]，即S阶段首个episode，而不是12个S episode的均值。交付的 −0.00805589 应按这个范围引用；跨臂动作差则使用了全部276个S episode，两者样本层级不同。[S4]')
table(['相同rollout上 E 相对冻结reference','种子包均值','95%区间','覆盖'],[
['原报告 S首episode',fmt(first['mean'],6),interval(first['ci'],6),'23 bundles×1 episode'],
['本次事后 S全部episode',fmt(all12['mean'],6),interval(all12['ci_unadjusted'],6),'23 bundles×12 episodes']],[6,2.6,5.4,3.2])
p('两种范围均为23/23种子包负向，支持在E自身rollout上预测误差低于冻结reference。本次全S分析先对每个bundle内12个episode等权，再重采样23个bundle，10,000次、RNG 20261008；它是探索性补充，不替换原报告。')
p('E和F跨臂动作均值绝对差为1.6578 m/s²，276对episode没有完全相同的动作序列。因此不能把E与F各自rollout上的误差均值直接解释为相同数据上的预测因果效应，更不能自动推断安全收益。')
h('v2 开发状态')
table(['验证层','已有结果','当前边界'],[
['时间对齐与读出','对齐检查22/22；长读出训练改善ego speed误差','gap误差仍大；仅开发验证'],
['Gate A 环境响应','同初态下S响应243；邻车轨迹可分离','说明环境有响应 不证明规划可利用'],
['Gate B 固定候选探针','160/160对齐；低动作160胜 高动作0胜；更新后翻转0/160','固定候选对未显示排序翻转'],
['Gate C 与正式扩展','Gate C未达到；记录为NO_GO_FORMAL','v2没有完成正式矩阵']],[3,7.3,6.9])
p('Gate B 中预测速度影响量约0.01043 m/s，而动作惩罚量级约1.8，解释了该固定候选对为何难以翻转。但不能写“任何更新都不可能影响行为”：其他探针存在非零动作差。安全项在已观测状态中未激活，也不是整个状态空间的安全证明。')
p('CUDA同步延迟补测仅覆盖3个bundle，F/E/P约22.47/26.60/25.62 ms，相对500 ms控制周期约4.5%–5.3%。这是该实现和设备上的局部成本读数，不代表真实车辆端到端实时部署已经验证。')

page('9 统计稳健性与报告口径')
h('本次逐种子留一敏感性')
sens=[('E1 ΔE',A['E12_primary'][0]),('E2small ΔE',A['E12_primary'][2]),('E2large ΔE',A['E12_primary'][4]),('E3 ADE',A['E3_sensitivity']),('E4 已执行ΔP',A['E4_executed_primary']),('E5 R_N_pred',A['E5_derived']['R_N_pred'])]
table(['终点','独立n','正向种子','留一后均值范围'],[[name,r['n'],f"{r['positive']}/{r['n']}",interval(r['leave_one_out_range'],6)] for name,r in sens],[4.3,2,3,7.9])
p('留一范围反映单个种子对点估计的影响，不是置信区间，也没有产生排除种子的理由。E4有3/5种子为正而总体均值为负，说明少数较大负差会影响平均值；不能仅凭“多数种子”宣布CBP获胜。E3留一均值仍为正也不能推翻其跨零的层级bootstrap区间。')
h('全报告统一的统计规则')
table(['项目','报告要求'],[
['独立单位','E1/E2/E4按训练seed bundle；E3按seed与provenance group；E5按部署bundle且条件于一个基模型'],
['重复与复用','顺序、episode、预测起点、探针更新点与缓存复用结果均不可充作新增独立n'],
['置信区间','原有区间保留原算法；本次预算差和全S在线分析均标事后、未校正多重比较'],
['零与不确定性','跨零表示证据未排除两方向；不能写无效、等效或“证明没有遗忘”'],
['多重比较','不新增p值，不将每个secondary区间作为单独确认性发现；主终点之外以效应量为主'],
['失效与缺失','指标失效与数值缺失分别报告；技术重试不算新增种子；不将失败驾驶从分母删除']],[3.2,14])
p('目前每组5个训练种子限制了方差和尾部估计。不能以episode数量大为由宣称高统计功效。未设置等效界值、实际意义阈值或跨实验统一效应尺度，所以本报告不作等效性或综合方法排名。')

page('10 数据交付与可复现程度')
table(['实验','数据与数值复核','设计和溯源状态','完整重跑条件'],[
['E1/E2','原始索引1265文件约7.76 GB；78项最终产品哈希通过；本次6区间精确复算','冻结协议与重试证据可定位','现有本地技术归档充分；不需为写作重跑'],
['E3','10 CSV约541 MB；70 NPZ约264 MB；主统计和张量数值一致','许可获取记录、1个源码差异待说明','模型checkpoint仅索引；需确认远端保留'],
['E4','3000 probe行；300 history与300 behavior行；20−4精确复算','age0缺失；冻结字段与执行年龄冲突','需age0证据或有效事前修订链；必要时另立补测'],
['E5','69单元原始audit及23部署bundle；共享base映射补齐','正式freeze历史证据不存在；v1效度限制保留','大模型/张量部分未传；历史证据不可事后制造']],[1.7,6,5.5,4])
h('补充包解决了什么')
p('E3原先缺少的数值底表与预测张量现已补齐，满足已有主统计的本地复算；E5的69单元到共享base/面板/源码映射补齐。E34补充包349项有效载荷哈希均通过，E5补充包17项清单文件哈希均通过。这些是交付完整性证据，不自动代表原定科学设计全部实现。')
h('仍保留的归档问题')
p('E34旧运行时清单仍有12项与当前文件不同，集中在状态、图表、汇总及自引用hash文件；外层交付清单正确，且正式原始记录与前包一致。补包VERSION_DIFF_NOTES给出的新旧hash有误，本地已生成VERSION_DIFF_CORRECTED.json，不能继续引用错误差异表。')
p('E3冻结20源码文件中19项匹配，delivery_status.py不匹配；E4冻结13项匹配。E34共110个checkpoint约24.48 GB有索引未在包内；E5 v2三项张量约2.85 GB同样未交付实体。对当前指标复算并非全部必需，但若删除远端原件，就会削弱模型级追溯能力。')
h('成本口径')
p('E3训练记录累计约37.31小时，unit elapsed累计约39.11小时，两者不是同一计量对象；最终恢复进程elapsed约1102秒不是完整实验成本。E4存在GPU共享与恢复重评分，不能将恢复报告的1329秒当总成本。E3的CUDA峰值0与RSS峰值范围不一致，不可解释为无需GPU或超低内存。未获得统一能耗计量，不能比较碳成本。')

page('11 写作证据与允许使用的论断')
p('下面给出可用于后续写作决策的论断级证据表，不将这些条目直接写入当前受保护稿件。每个结论都保留适用场景、统计单位和必要限制。')
table(['候选论断','证据与等级','可用范围或修正'],[
['历史保留受回放策略影响','E1 ΔE=0.1881 m；区间全正；A级数值可复核','限定本SUMO双机制与1 MB；不推广为普遍定理'],
['容量约束改变策略差异','E2账本与配对差中差；B级事后补强','强调4 MB在M1未饱和；不声称成功率交互成立'],
['真实数据迁移仍有不确定性','E3 ADE/FDE区间跨零；A级数值复核','限定四固定城市、所用模型和预算'],
['CBP长期提升已证实','不支持；E4区间跨零且基线偏离','改为已执行20−4对比未显示稳定优势'],
['长期流出现明确可塑性衰退','不支持；多种方法C20<C4','必须区分初始误差、曲线面积与学习速度'],
['更好预测必然改善驾驶','不支持；E1驾驶区间跨零 E4天花板','可指出证据链中的预测与控制层应分开评估'],
['在线更新能降低自身rollout预测误差','E5首S episode及全S补充均负向','条件于当前模型与部署；跨臂数据未受控'],
['持续更新改善保留和安全','不支持；E5主差区间跨零 几何无效','只写受限诊断；不以几何显著替代有效终点'],
['五项实验全部按冻结设计完成','不支持；E4 age0待补 E5 v2未GO','分开列运行完成 设计一致 数值复核与效度']],[5.3,5.8,6.1])
note('A级表示本地数值链已复核，并非期刊通用证据等级，也不等于许可、版本或外推问题已解决。B级为本次事后描述或探索证据。失效指标单列，不参与主结论。')
h('推荐的证据组织顺序')
p('后续实验材料宜先呈现E1/E2的机制与预算结果，再呈现E3跨城外部情境下的不确定性，接着明确E4原定与已执行终点的区别，最后以E5说明预测更新能否进入规划决策需要单独验证。不要以“每个实验必须得到正结果”组织论证。')

page('12 需要从实验机器补充的材料')
p('现有数据足够完成本报告及大部分数值核验。最重要的新增缺口是 E4 原定 age0 证据；其余以溯源与归档为主。下表区分补传既有文件与新实验，避免把一个文件缺口直接变成重跑任务。')
table(['优先级','请求内容','验收标准与影响'],[
['P0 E4','查找正式seed81001–81005、O1/O2、P1/P2、各方法的age0 probe记录；附权重状态hash、probe数据与RNG、更新点','原始结果能组成u=0/50/100/250/500曲线；若不存在，明确不存在。不要用dev结果或事后生成文件冒充'],
['P0 E4','查找正式开始前批准年龄网格或主基线修订的记录','提供时间戳、旧新hash、launch参数及完整差异；若不能证明，只能将20−4标为偏离或事后终点'],
['P1 E3','AV2获取来源、许可接受或数据使用记录；delivery_status.py冻结版或最小差异','能说明数据来源与使用条件，并区分交付脚本与科学代码变更'],
['P1 E34','提供110个checkpoint的远端实际存在性、大小、sha256与备份位置','与现有24.48 GB索引对齐；需要恢复模型时再传实体'],
['P1 E5','确认共享base、audit panels与v2三项大张量的远端备份','与补包索引hash相符；v1历史freeze已确认缺失，不再要求制造证明'],
['P2 资源','有则补GPU共享时间段、进程级显存记录与阶段计时原始日志','统一范围后才报告总成本；没有能耗测量就不补算虚构能耗']],[2,8.0,7.2])
h('已经可以在本地解决的项目')
p('E4汇总混入A20已由本次分组重算处理；E5在线指标只取首个S episode已定位并补充全S分析；E2容量是否生效已通过账本核验；E34错误差异表已有纠正文件。这些不需要再次向实验机器索取相同结果。')
h('不要重复索取的项目')
p('不再索取不存在的“23个独立E5基模型”；实际只用一个共享base。也不要求把已确定不存在的运行前freeze文件事后补成历史证据。补证重点是能改变完成状态、终点解释或模型恢复能力的材料。')

page('13 后续实验设计完善建议')
p('以下是下一轮可采用的设计方案，尚未执行，也不改变当前结果。启动前应另建版本并先锁定终点、预算、随机种子、有效性门槛与停止规则；是否继续应依据科学问题和资源，而不是本轮显著性。')
table(['实验','保留当前结论的做法','若开展新一轮的设计重点'],[
['E1','保留原主比较及失败重试链；不要求补正结果','如研究控制效应，先用开发场景校准非天花板闭环终点，再冻结新的测试集'],
['E2','将4 MB定义为M1未受容量约束的参照','若研究容量策略交互，保证各预算有可量化占用或溢出区间；预先指定差中差为主量'],
['E3','保留跨零结果与城市/场景分层；补数据使用记录','如扩展外推，另留城市或数据域；根据预设精度目标选择种子规模，不追加到显著为止'],
['E4','先查age0与事前修订证据；主流和A20分开','如确需补测，用原M0、原探针条件形成可追溯补充结果；训练设置改变则另立v2'],
['E5','v1作为受限案例；v2停在NO_GO_FORMAL','先修正动作时序和几何有效性，再检验预测变化→候选排序→动作变化→驾驶结果逐层通路']],[1.2,7.2,8.8])
h('E4 补证的决策分支')
p('若找到真实age0：核验hash、配对键、更新网格和评分代码后重算原20−0主量，同时保留已报告20−4。若找到事前有效修订：按修订链报告执行终点并显式说明版本差异。若二者都无：保留本次结果，原终点记为未完成；新评分若获授权须记录为事后补充，不回填为原运行。')
h('E5 新一轮的有效性门槛')
p('开发阶段先锁定正确的候选动作对齐与实体身份，确保学习确实改变与规划有关的量；用固定、预设的探针判断排序与动作敏感性，再在单独冻结的评价集运行。若需要推广到训练随机性，增加独立基模型种子，并采用基模型外层、部署种子内层的层级分析。门槛失败也是有效停止条件，不无限调参直到目标方法获胜。')
p('本次不据此启动新训练或远端任务。报告完成后仍保留实验与稿件的边界；恢复论文正文需要明确写作授权。')

page('14 证据定位与复算交付')
p('下列路径均相对于本项目 Experiment 目录。长路径采用根别名，便于在本地或解压包中定位；压缩包内路径不代表已执行其中脚本。')
table(['编号','证据根与关键文件'],[
['S1','results/charter_v1/\nconfig/charter_v1/analysis_spec.json\ntables/primary_intervals.csv、per_seed_primary.csv、buffer_ledger.csv、recovery_curves.csv\nINDEPENDENT_FINAL_VALIDATION.json'],
['S2','E34_writing_package_2026-10-12.zip\nE34_writing_package/e3_av2_v1 与 e4_long_wm_v1\nprotocol/PROTOCOL_FREEZE.json、scripts/run_formal.py、scripts/recompute_formal.py'],
['S3','E34_E3_E4_material_2026-10-13.7z 已解压至\n.research/experiment_only/supplement_audit_20261013/E34_E3_E4_material_2026-10-13/\n01_P0_E3_formal 与 02_E4_formal 下 results/formal_matrix/'],
['S4','E5_Continual_WM_Research_Paper_Package.zip\n02_E5_v1_Formal_Results/Bundle_Level_Data、Raw_Metrics/formal1_probe\n05_Source_Code/Analysis_Scripts/108-check1-formal-analysis.py\n03_E5_v2_Development 与 08_Literature_and_Limitations'],
['S5','E5_Supplement_Audit_Response.zip\n共享base与69单元映射、源码和资产索引、历史freeze缺失说明'],
['S6','此前审计：.research/experiment_only/package_audit_20261013/audit_evidence.json\n.research/experiment_only/supplement_audit_20261013/supplement_verification.json\n同目录 VERSION_DIFF_CORRECTED.json'],
['S7','本次新增：.research/experiment_only/e1_e5_all_in_one_20261013/\nanalyze.py、analysis_results.json、protection_before.json、delivery_validation.json']],[1.2,16])
h('本次复算方法与复用范围')
p('analyze.py只读取已有结果，不加载训练模型、不写入原数据、不调用旧批处理或旧汇总入口。它以numpy重建种子bootstrap、曲线梯形面积、缓存占比及预测张量误差。analysis_results.json保存全精度值、每种子结果与校验误差；本报告中的四至六位小数仅用于阅读。')
p('E3原主置信区间复算与E5原主区间复核沿用同日已完成的独立审计；本次增做的张量和audit差值核验不冒充重新运行全部原分析。完整性检查的历史结果与本次新增结果已区分。')
h('完成状态')
p('本次E1–E5统一设计核对、既有数据分析、证据边界整理和一体化技术报告已完成。当前最高优先事项为E4 age0或事前修订的证据恢复；在它闭环前，不使用“全部实验严格按冻结方案完成”的表述。')

dest=R/'E1_E5_All_in_One_实验设计与数据分析_20261013.docx'
D.save(dest)
(R/'report_content.txt').write_text('\n'.join(plain),encoding='utf-8')
print(str(dest))
