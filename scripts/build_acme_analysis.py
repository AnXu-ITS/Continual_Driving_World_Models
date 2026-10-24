"""Build ACME evidence tables and source-number arithmetic; no simulations."""
import argparse
import csv
import io
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'ACME/analysis_20261024'


def load(name):
    return json.loads((BASE/name).read_text(encoding='utf-8'))


def dump(x):
    return json.dumps(x,ensure_ascii=False,indent=2)+'\n'


def build():
    rows=load('resource_evidence.json')['rows']
    sources={s['id']:s for s in load('sources.json')['sources']}
    stream=io.StringIO(newline='')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
    w.writeheader()
    for r in rows:
        w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,list) else v for k,v in r.items()})
    table=['# 计算资源证据表','',
        '生成自resource_evidence.json。NR仅表示所引范围未报告；完整计时排除项、精度和缺失字段见CSV/JSON。所有数值为作者报告，未在本机复现。','',
        '|ID /系统|阶段|设备 /工作负载|报告数值|比较边界|来源|',
        '|---|---|---|---|---|---|']
    def cell(v):
        return str(v).replace('|','/').replace('\n',' ')
    for r in rows:
        refs='；'.join(f'[{x}]({sources[x]["url"]})' for x in r['source_ids'])
        allocation = str(r['devices']) if r['devices'] is not None else 'NR/unclear'
        table.append('|'+ '|'.join(cell(x) for x in [r['id']+' / '+r['system'],r['stage'],r['hardware']+'; devices='+allocation+'; precision='+r['precision']+'; '+r['workload'],r['reported_values'],r['comparison_rule']+'; '+r['excluded_or_unclear_work'],refs+' / '+r['locator']])+'|')
    scaling=[]
    for r in rows:
        if 'scaling_family' not in r:
            continue
        family=r['scaling_family']
        ref=next(x for x in rows if x.get('scaling_family')==family and x['devices']==1)
        speed=ref['chunk_ms']/r['chunk_ms']
        low=r['frames_per_camera_per_chunk']*1000/(r['chunk_ms']+0.5)-1
        high=r['frames_per_camera_per_chunk']*1000/(r['chunk_ms']-0.5)+1
        fps_consistent=low <= r['fps_reported'] <= high
        scaling.append({
            'row_id':r['id'],'family':family,'devices':r['devices'],'chunk_ms':r['chunk_ms'],
            'reported_fps_per_camera':r['fps_reported'],
            'fps_recomputed_from_rounded_ms':r['frames_per_camera_per_chunk']*1000/r['chunk_ms'],
            'fps_matches_time_with_integer_rounding_allowance':fps_consistent,
            'fps_consistency_note':'Allows half-ms rounding of time and up to1FPS integer rounding/truncation; no correction of author values',
            'speedup_from_1gpu_same_family':speed,'parallel_efficiency':speed/r['devices'],
            'allocated_device_seconds_proxy':r['devices']*r['chunk_ms']/1000,
            'proxy_ratio_from_1gpu_same_family':r['devices']*r['chunk_ms']/ref['chunk_ms'],
            'scope':'Derived from rounded hot-path table; excludes off-path KV update, whole service loop, utilization and energy'
        })
    nr=next(r for r in rows if r['id']=='R08_NR')
    reactive=next(r for r in rows if r['id']=='R08_R')
    total_n=nr['scenarios']+reactive['scenarios']
    serial=nr['wall_minutes']+reactive['wall_minutes']
    parallel=max(nr['wall_minutes'],reactive['wall_minutes'])
    audit={
        'source_id':'materials:D19','locator':'PDFp.33 TableS3 and sectionB.3.3',
        'status':'source_scope_ambiguity_excluded_from_cross_system_ranking',
        'reported_total_scenarios':total_n,'reported_parallel_wall_minutes':parallel,
        'reported_total_gpu_hours':6.63,'reported_throughput_scenarios_per_minute':11.59,
        'throughput_if_all_scenarios_complete_in_parallel_wall_time':total_n/parallel,
        'throughput_if_stage_wall_times_are_summed':total_n/serial,
        'device_hours_if_single_8gpu_allocation_for_parallel_wall':8*parallel/60,
        'device_hours_if_each_stage_allocated_8gpus':8*serial/60,
        'note':'These are alternative accounting interpretations, not inferred actual hardware allocation. Preserve source values and flag ambiguity.'
    }
    checks={'date':'2026-10-24','type':'arithmetic_on_published_numbers_not_new_model_experiments','scaling':scaling,'worldengine_scope_audit':audit,
        'worldengine_pretraining_allocated_h100_hours':8*(164+15),
        'worldengine_posttraining_gpu_hours':None,
        'posttraining_note':'11h reported; GPU count for that stage not explicitly restated in cited paragraph',
        'x_foresight_training_step_speedup':24.50/15.40}
    derived=['# 原文资源数值的派生核对','',
        '这是对公开表格的算术分析。派生结果不是运行模型所得，也不是实际利用率、能源消耗或费用。','',
        '## OmniDreams同配置设备扩展','',
        'SV与MV分开作为基线；所有FPS均按每相机定义。派生加速采用所报ms，原文FPS单列保留。MV的8GPU行存在不能用通常整数取整解释的差异，见下文。','',
        '|族|设备数|ms/chunk|原文FPS|同族加速|并行效率|分配设备秒代理|相对1GPU代理|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in scaling:
        derived.append(f'|{s["family"]}|{s["devices"]}|{s["chunk_ms"]}|{s["reported_fps_per_camera"]}|{s["speedup_from_1gpu_same_family"]:.3f}|{100*s["parallel_efficiency"]:.1f}%|{s["allocated_device_seconds_proxy"]:.3f}|{s["proxy_ratio_from_1gpu_same_family"]:.3f}|')
    derived+=['','代理=设备数×报告chunk时间；KV更新独立线程不在Total内；不同工作负载不可直接横排。来源：N16 PDFp.14 Tables2–3，已做视觉核对。',
        '', 'MV的8GPU行报告209ms与74FPS；按表注16帧/chunk应得约76.56FPS。允许ms四舍五入±0.5及FPS整数取整/截断误差1，仍不能得到74。本文保留两项原文值，按ms派生的结果仅是条件性算术；不将74或76.56擅自宣布为已确认实测吞吐。','',
        '## WorldEngine聚合口径','',
        f'- 以并行壁钟时长为分母：576/25.48 = {total_n/parallel:.3f}场景/分钟。',
        f'- 以两阶段时长之和为分母：576/(24.22+25.48) = {total_n/serial:.3f}场景/分钟，接近原文11.59。',
        f'- 同一8GPU分配在25.48分钟内：{8*parallel/60:.3f} GPU小时。',
        f'- 两阶段各自按8GPU累计：{8*serial/60:.3f} GPU小时，接近原文6.63。',
        '- 不能同时将所有数字视为同一明确的8GPU并行平台配置。本文不猜测实际调度，聚合指标不进入跨系统排名。','',
        '## 其他合法与不合法的换算','',
        '- X-Foresight训练step比值24.50/15.40≈1.591；包含注意力实现与mask变化。',
        '- WorldEngine两个明确8H100预训练阶段：(164+15)×8=1432分配H100小时；不含仿真/后训练/验证。',
        '- WorldEngine后训练11小时不换算为GPU小时：该段未重述设备分配。','']
    srcdoc=['# 本分析包来源与阅读范围','',
        '一篇新基础综述；其余为指定版本的补核或继承笔记。ID中paper和materials为不同命名空间。','',
        '|ID /题名|版本|本次采用的阅读范围|原始来源|','|---|---|---|---|']
    for s in sources.values():
        srcdoc.append('|'+ '|'.join(cell(x) for x in [s['id']+' / '+s.get('title',''),s['version'],s['read_scope'],f'[来源]({s["url"]})'])+'|')
    return {
        'resource_evidence.csv':stream.getvalue(),
        'RESOURCE_TABLE.md':'\n'.join(table)+'\n',
        'derived_resource_checks.json':dump(checks),
        'DERIVED_RESOURCE_CHECKS.md':'\n'.join(derived).rstrip()+'\n',
        'SOURCE_INDEX.md':'\n'.join(srcdoc)+'\n'
    }


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    stale=[]
    for name,text in build().items():
        path=BASE/name
        if a.check:
            if not path.exists() or path.read_text(encoding='utf-8')!=text:stale.append(name)
        else:path.write_text(text,encoding='utf-8',newline='\n')
    if stale:raise SystemExit('Stale ACME output: '+', '.join(stale))
    print('ACME tables OK' if a.check else 'ACME tables rebuilt')
