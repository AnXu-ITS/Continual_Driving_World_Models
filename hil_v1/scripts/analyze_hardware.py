"""Independently reconstruct target execution and host-clock feedback latencies."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.protocol import Packet,Role

def stats(values):
    a=np.asarray(values,dtype=np.float64)
    if not len(a):return {'n':0,'p50':None,'p95':None,'p99':None,'max':None}
    return {'n':len(a),'p50':float(np.percentile(a,50)),'p95':float(np.percentile(a,95)),
            'p99':float(np.percentile(a,99)),'max':float(a.max())}

def analyze(path):
    target=json.loads((path/'target_run.json').read_text())
    raw=[json.loads(line) for line in (path/'host_packets.jsonl').read_text().splitlines()]
    channels={name:[] for name in ['obs','guard','execution']};invalid=[]
    for row in raw:
        if 'hex' not in row:invalid.append(row);continue
        p=Packet.decode(bytes.fromhex(row['hex']));channels[row['channel']].append((row,p))
    obs,guard,execution=channels['obs'],channels['guard'],channels['execution']
    plans=[json.loads(line) for line in (path/'host_plans.jsonl').read_text().splitlines()]
    transitions=[];previous=None
    for row,p in guard:
        current=(int(p.payload[2]),p.reason.name)
        if current!=previous:
            transitions.append({'host_ns':row['host_ns'],'guard_tick':p.tick,'plant_tick':p.payload[5],
                                'active':bool(current[0]),'reason':current[1],'limited_command':p.payload[1],
                                'last_accepted_control_seq':p.seq,'accepted_obs_seq':p.obs_seq})
        previous=current
    feedback=[];unaccepted=[]
    for plan in plans:
        if not plan['sent']:continue
        matches=[(row,p) for row,p in guard if p.seq==plan['control_seq'] and p.payload[2]==1]
        if not matches:unaccepted.append(plan['control_seq']);continue
        row,g=matches[0]
        actual=[(r,p) for r,p in execution if p.seq>=g.tick]
        item={'control_seq':plan['control_seq'],'obs_seq':plan['obs_seq'],'guard_output_seq':g.tick,
              'send_to_guard_feedback_ms':(row['host_ns']-plan['send_completed_host_ns'])/1e6,
              'obs_to_guard_feedback_ms':(row['host_ns']-plan['observation_received_host_ns'])/1e6,
              'guard_reported_obs_age_ms':g.payload[6]*10}
        if actual:
            er,ep=actual[0]
            item.update({'execution_tick':ep.tick,'request':ep.payload[0],'actual_action':ep.payload[1],
                         'send_to_execution_feedback_ms':(er['host_ns']-plan['send_completed_host_ns'])/1e6,
                         'obs_to_execution_feedback_ms':(er['host_ns']-plan['observation_received_host_ns'])/1e6})
        feedback.append(item)
    sample_period=target.get('final_model',{}).get('tet_info',{}).get('Rate')
    tet=target.get('final_model',{}).get('tet_info',{})
    summary={'scope':'SINGLE_REAL_TARGET_COLOCATED_SUPERVISOR','hardware_participation':True,
        'dual_hardware_independence':False,'target_completed':target['completed'],'target_tet_seconds':tet,
        'sample_period_s':sample_period,'packet_counts':{k:len(v) for k,v in channels.items()},
        'decode_or_source_failures':invalid,
        'observation_seq_gaps':sum(max(0,obs[i][1].seq-obs[i-1][1].seq-1) for i in range(1,len(obs))),
        'observation_duplicates_or_reorder':sum(obs[i][1].seq<=obs[i-1][1].seq for i in range(1,len(obs))),
        'measured_host_observation_span_s':(obs[-1][0]['host_ns']-obs[0][0]['host_ns'])/1e9 if len(obs)>1 else None,
        'plant_tick_span_s':(obs[-1][1].tick-obs[0][1].tick)*.01 if len(obs)>1 else None,
        'observed_target_error':target.get('final_model_status',''),'guard_transitions':transitions,
        'guard_reason_counts':dict(Counter(p.reason.name for _,p in guard)),
        'active_guard_ticks':sum(p.payload[2]==1 for _,p in guard),'commands_planned':len(plans),
        'commands_sent':sum(p['sent'] for p in plans),'commands_without_acceptance':unaccepted,
        'host_compute_ms':stats([p['full_host_compute_ms'] for p in plans]),
        'history_ms':stats([p['planning']['history_ms'] for p in plans if 'history_ms' in p['planning']]),
        'rollout_ms':stats([p['planning']['rollout_ms'] for p in plans if 'rollout_ms' in p['planning']]),
        'planner_score_ms':stats([p['planning']['planner_score_ms'] for p in plans if 'planner_score_ms' in p['planning']]),
        'serialization_ms':stats([p['serialize_ms'] for p in plans]),
        'send_call_ms':stats([p['send_call_ms'] for p in plans]),
        'guard_feedback_ms':stats([p['send_to_guard_feedback_ms'] for p in feedback]),
        'execution_feedback_ms':stats([p['send_to_execution_feedback_ms'] for p in feedback if 'send_to_execution_feedback_ms' in p]),
        'full_observation_to_execution_feedback_ms':stats([p['obs_to_execution_feedback_ms'] for p in feedback if 'obs_to_execution_feedback_ms' in p]),
        'guard_reported_command_observation_age_ms':stats([p['guard_reported_obs_age_ms'] for p in feedback]),
        'host_compute_deadline_misses':sum(p['full_host_compute_ms']>200 for p in plans),
        'feedback_deadline_misses':sum(p['obs_to_execution_feedback_ms']>200 for p in feedback if 'obs_to_execution_feedback_ms' in p),
        'feedback_measurement_denominator':len(feedback),'feedback_excludes_rejected_and_unsent':True,
        'all_actual_actions_finite_bounded':all(np.isfinite(p.payload[1]) and abs(p.payload[1])<=2 for _,p in execution),
        'prior_applications_preserved':set(target['before_applications']).issubset(set(target['after_applications'])),
        'startup_unchanged':target['startup_before']==target['startup_after'],
        'formal_started':False,
        'measurement_limits':'Feedback RTT uses host monotonic receipt times and includes host socket polling. No cross-machine one-way latency. ModelStatus TET is measured; a separate overrun counter is not yet collected.'}
    (path/'control_feedback.json').write_text(json.dumps(feedback,indent=2),encoding='utf-8')
    (path/'analysis.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);a=p.parse_args()
    result=analyze(a.directory.resolve())
    print(json.dumps({k:result[k] for k in ['packet_counts','target_tet_seconds','host_compute_ms',
        'full_observation_to_execution_feedback_ms','guard_transitions','commands_without_acceptance']},indent=2))
