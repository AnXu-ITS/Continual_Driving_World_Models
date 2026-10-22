"""Host-side rule/WM client for virtual target models; never sends APPROVED_CMD.

Only the target's C supervisor produces final commands. This single-target
development client cannot certify physical independence of two Speedgoats.
"""
import argparse
import hashlib
import json
from pathlib import Path
import select
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.protocol import Packet,PacketError,Kind,Role,Clock

def run(out,bind,target,checkpoint,mode,fault,dual_relay=False,interface=None):
    out.mkdir(parents=True,exist_ok=True)
    model_hash=hashlib.sha256(checkpoint.read_bytes()).digest()
    if mode=='wm':
        from src.wm import CPUPlanner,load_cpu_model
        planner=CPUPlanner(load_cpu_model(checkpoint))
    from src.network import bound_udp
    sockets={}
    for label,port in [('obs',31014 if dual_relay else 31004),('guard',31015 if dual_relay else 31005),('execution',31016 if dual_relay else 31006)]:
        s=bound_udp('127.0.0.1' if dual_relay else bind,port);sockets[s]=label
    sender=bound_udp(bind,0,interface)
    (out/'host_ready.txt').write_text('ready',encoding='utf-8')
    started=time.perf_counter();first=None;first_active=None;next_plan=0;obs_history=[];action_history=[];last_action=0.;seq=0;latest=None
    guard_seen=False;terminal_seen=None;actual_history=[];supervisor_confirmed_hash=None
    pending=[];fault_sent=False
    with (out/'host_packets.jsonl').open('x',encoding='utf-8') as packets,(out/'host_plans.jsonl').open('x',encoding='utf-8') as plans:
        while time.perf_counter()-started<(110 if dual_relay else 60):
            now=time.perf_counter()
            for due,wire in list(pending):
                if now>=due:sender.sendto(wire,(target,31003));pending.remove((due,wire))
            readable,_,_=select.select(list(sockets),[],[],.002)
            for s in readable:
                while True:
                    try:wire,address=s.recvfrom(4096)
                    except BlockingIOError:break
                    received=time.perf_counter_ns()
                    if address[0]!=('127.0.0.1' if dual_relay else target):
                        packets.write(json.dumps({'channel':sockets[s],'host_ns':received,'rejected_source':address[0]})+'\n');continue
                    try:p=Packet.decode(wire)
                    except PacketError as exc:
                        packets.write(json.dumps({'channel':sockets[s],'host_ns':received,'decode_error':exc.reason.name,'hex':wire.hex()})+'\n');continue
                    packets.write(json.dumps({'channel':sockets[s],'host_ns':received,'hex':wire.hex(),'tick':p.tick,'seq':p.seq,'obs_seq':p.obs_seq})+'\n')
                    if sockets[s]=='guard':
                        if p.model_hash!=model_hash:
                            raise RuntimeError('Supervisor acknowledged a different model hash; no command release')
                        guard_seen=True
                        supervisor_confirmed_hash=p.model_hash.hex()
                        if p.payload[2]==1 and first_active is None:first_active=now
                    if sockets[s]=='execution':actual_history.append(p.payload[1])
                    if sockets[s]=='obs' and p.kind==Kind.OBS and p.role==Role.PERFORMANCE:
                        latest,latest_received=p,received
                        if first is None:first=now;next_plan=now
                        if p.flags&2 and terminal_seen is None:terminal_seen=now
            if terminal_seen is not None and now-terminal_seen>1:break
            if first_active is not None and now-first_active>12:break
            if not dual_relay and first is not None and now-first>12:break
            if latest is None or now<next_plan:continue
            if dual_relay and not guard_seen:continue
            if terminal_seen is not None:continue
            elapsed=now-first_active if first_active is not None else 0.;next_plan+=.2
            if now-next_plan>.2:next_plan=now+.2
            if fault=='disconnect' and elapsed>=1.0:continue
            obs_history.append(list(latest.payload))
            if len(obs_history)>1:action_history.append([sum(actual_history)/len(actual_history) if actual_history else last_action])
            actual_history=[]
            obs_history=obs_history[-11:];action_history=action_history[-10:]
            before=time.perf_counter_ns()
            if mode=='wm':result=planner.plan(obs_history,action_history);last_action=result['action']
            else:last_action=1.;result={'action':1.,'profile':'fixed_rule','total_ms':0.}
            computed=time.perf_counter_ns();seq+=1
            proposed=Packet(Kind.PROPOSED_CMD,Role.LAPTOP,Clock.HOST,latest.run_id,seq,latest.seq,
                            monotonic_ns=before,deadline=latest.tick+40,model_hash=model_hash,
                            payload=(last_action,)+(0.,)*7)
            wire=proposed.encode();serialized=time.perf_counter_ns();injected='none';sent=True
            if not fault_sent and elapsed>=1.0 and fault in ['crc','version','delay']:
                fault_sent=True;injected=fault
                if fault=='crc':wire=wire[:100]+bytes([wire[100]^1])+wire[101:]
                elif fault=='version':wire=proposed.changed(model_hash=bytes(32)).encode()
                elif fault=='delay':pending.append((now+.25,wire));sent=False
            if fault=='drop' and 1.0<=elapsed<1.6:sent=False;injected='drop'
            # Admission budget includes observable age on this host, measured in one monotonic clock.
            if serialized-latest_received>=200_000_000:sent=False;injected='host_observation_deadline_miss'
            if sent:sender.sendto(wire,(target,31003))
            completed=time.perf_counter_ns()
            plans.write(json.dumps({'control_seq':seq,'obs_seq':latest.seq,'obs_tick':latest.tick,
                'observation_received_host_ns':latest_received,'planning_started_host_ns':before,
                'send_completed_host_ns':completed,'planning':result,'proposal_hex':wire.hex(),
                'serialize_ms':(serialized-computed)/1e6,'send_call_ms':(completed-serialized)/1e6,
                'full_host_compute_ms':(completed-before)/1e6,'host_observation_age_ms':(completed-latest_received)/1e6,
                'fault':injected,'sent':sent})+'\n');plans.flush();packets.flush()
    (out/'host_complete.json').write_text(json.dumps({'mode':mode,'fault':fault,'received_observation':latest is not None,
        'planned_commands':seq,'checkpoint':str(checkpoint),'model_hash':model_hash.hex(),
        'supervisor_confirmed_hash':supervisor_confirmed_hash,
        'history_action_semantics':'mean received actual acceleration since previous planning frame',
        'scope':'TWO_REAL_TARGETS' if dual_relay else 'SINGLE_REAL_TARGET_COLOCATED_SUPERVISOR','formal_started':False},indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bind',required=True)
    p.add_argument('--target',default='192.168.7.5');p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--mode',choices=['rule','wm'],default='rule');p.add_argument('--fault',choices=['none','crc','version','delay','drop','disconnect'],default='none')
    p.add_argument('--dual-relay',action='store_true');p.add_argument('--interface',type=int)
    a=p.parse_args();run(a.out.resolve(),a.bind,a.target,a.checkpoint.resolve(),a.mode,a.fault,a.dual_relay,a.interface)
