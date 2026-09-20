import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const here=path.dirname(fileURLToPath(import.meta.url));
const project=path.resolve(here,'../../..');
const output=path.join(project,'Survey_paper/outputs/user-import-20260918');
await fs.mkdir(output,{recursive:true});
const rows=JSON.parse(await fs.readFile(path.join(here,'project_registry.json'),'utf8'));
const wb=Workbook.create();
const sh=wb.worksheets.add('当前文献清单');
const headers=['ID','题名','登记组','类别','年份','纳入状态','核验状态','作者','期刊或来源','DOI 或 arXiv','本地 PDF','证据笔记','用途与边界','补充材料'];
const keys=['id','title','group','category','year','inclusion_status','verification','authors','venue','identifier','local_pdf_path','evidence_note','role','si_status'];
sh.getRange(`A1:N${rows.length+1}`).values=[headers,...rows.map(x=>keys.map(k=>k==='year'?Number(x[k])||null:x[k]||''))];
sh.tables.add(`A1:N${rows.length+1}`,true,'LiteratureRegistry');
sh.freezePanes.freezeRows(1);sh.freezePanes.freezeColumns(2);sh.showGridLines=false;
const base=sh.getRange(`A1:N${rows.length+1}`);base.format.font={name:'Arial',size:10};base.format.verticalAlignment='top';base.format.wrapText=true;base.format.rowHeight=66;
sh.getRange('A1:N1').format={fill:'#20354C',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},rowHeight:30,wrapText:true};
const widths=[8,67,13,7,8,27,36,40,40,39,65,28,72,65];
widths.forEach((w,i)=>sh.getRangeByIndexes(0,i,rows.length+1,1).format.columnWidth=w);
sh.getRange(`A2:N${rows.length+1}`).format.autofitRows();
sh.getRange(`E2:E${rows.length+1}`).setNumberFormat('0');

const evidence=wb.worksheets.add('本轮阅读与引用');evidence.showGridLines=false;
const data=[
 ['ID','主要定位','关键来源位置','支持的论点','不可推出的结论','当前待处理'],
 ['C84','跨领域持续预测','正文 pp.6–9; Tables 3–4,7–8','外部记忆与稀疏回放；AER/FGT 历史保持','驾驶闭环、安全保持','资源预算须含外部记忆'],
 ['D07','近邻综述','PDF pp.2–6,14–16','鲁棒性路线与开放环/闭环评价缺口','作者已完成持续学习实验','模板页眉 2021 不是发表年份'],
 ['S02','驾驶协议与失败诊断','正文 pp.3–6; Table I; Figs.2–3','隐藏任务 ID；单遍在线；泛化/适应/保持分开','已经解决遗忘的算法','One-Shot 与 Few-Shot 预算不同'],
 ['S03','驾驶预测结构扩展','正文 pp.9–10; Tables 3–4','学习新场景后历史回测；分支参数代价','严格零遗忘、task-free 或闭环安全','预印本；ST5 成本与 ST15 性能配置须分开'],
 ['S09','持续预测与先验记忆','正文 pp.5–11; SI p.4 Algorithm 1','保持曲线；按任务域且多 epoch 更新','online 即单遍 task-free；真实交通因果已识别','34B 成本单位/边界不足；SI 已补齐'],
 ['X11','驾驶预测组件','正文 pp.11–13; Tables 7–9','FR 消融；前向成本与更新成本分开','完整 task-free 协议或碰撞保证','任务顺序与重复口径有限；原文数值/表号不一致'],
 ['X15','可塑性诊断','正文 pp.1–6; Methods/Extended Data','新任务学习能力损失与旧知识遗忘不同','ABA 三阶段证明长期可塑性','40 页审稿文件已补齐，不计实验 SI'],
 ['U01','用户前作与评价依据','正文 pp.3–5,8,14–15; SI p.19','反馈依赖、策略循环、尺度分开；持续更新再验证','当前实验已成功或前作提供持续学习实证','本地六作者 vs SSRN/Crossref 五作者']
];
evidence.getRange('A1:F9').values=data;evidence.tables.add('A1:F9',true,'ImportEvidence');evidence.freezePanes.freezeRows(1);
evidence.getRange('A1:F9').format={font:{name:'Arial',size:10},wrapText:true,verticalAlignment:'center',rowHeight:42};
[8,25,36,48,48,48].forEach((w,i)=>evidence.getRangeByIndexes(0,i,9,1).format.columnWidth=w);
evidence.getRange('A1:F1').format={fill:'#20354C',font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},rowHeight:30};
evidence.getRange('A12:F14').values=[['口径','134 核心 + 24 检索增补 + 用户前作 1；登记 159 条不等于正式纳入 159 篇。','','','',''],['材料缺口','正文目标已全部补齐；A12/S01/X03/X10 仍有材料缺口，X14 待最终版附件比对。','','','',''],['版本','2026-09-18；既有 v1/v2 选文表保留为历史；当前状态以本表和证据账本为准。','','','','']];
evidence.getRange('A12:A14').format.font={name:'Arial',size:10,bold:true};
evidence.getRange('B12:F14').format.font={name:'Arial',size:10};
evidence.getRange('B12:B14').format.wrapText=false;evidence.getRange('A12:F14').format.rowHeight=26;
wb.recalculate();
await fs.writeFile(path.join(here,'workbook_inspection.ndjson'),(await wb.inspect({kind:'table',range:'当前文献清单!A1:G5',include:'values,formulas',tableMaxRows:5,tableMaxCols:7,maxChars:4000})).ndjson);
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!',options:{useRegex:true,maxResults:20},summary:'final error scan'});
await fs.writeFile(path.join(here,'workbook_error_scan.ndjson'),errors.ndjson);
for(const [sheetName,range,name] of [['当前文献清单','A1:G7','register-preview'],['本轮阅读与引用','A1:F9','evidence-preview']]) {
 const preview=await wb.render({sheetName,range,scale:1,format:'png'});await fs.writeFile(path.join(here,name+'.png'),new Uint8Array(await preview.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(path.join(output,'Selected_Papers_Survey_v3.xlsx'));
console.log(JSON.stringify({xlsx:path.join(output,'Selected_Papers_Survey_v3.xlsx'),rows:rows.length,sheets:2}));
