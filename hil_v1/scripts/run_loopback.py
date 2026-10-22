"""Real UDP, separate processes, HOST SIMULATION ONLY; never marks hardware gates pass."""
import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import socket
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.native import Native
from src.protocol import Packet,PacketError,Kind,Role,Clock,Reason

def socket_at(port):
    s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.bind(('127.0.0.1',port));s.setblocking(False);return s

def drain(s):
    data=[]
    while True:
        try:data.append(s.recvfrom(4096)[0])
        except BlockingIOError:break
    return data

def write_rows(path,rows):
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')

def realtime_tick(start,tick,period=.01):
    target=start+tick*period
    remaining=target-time.perf_counter()
    if remaining>0:time.sleep(remaining)
    now=time.perf_counter()
    return now,(now-target)*1000

def plant_worker(out,ready,event,ports,run_id,regime):
    native=Native();native.init_plant([run_id,0 if regime!='S' else 1,0,11,-8,12.5,28,12.5,500,0])
    recv=socket_at(ports['plant']);send=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    ready.put('plant');event.wait();start=time.perf_counter();rows=[]
    for tick in range(500):
        now,late=realtime_tick(start,tick);commands=drain(recv)
        obs,ack,log=native.plant(commands[-1] if commands else None)
        send.sendto(obs,('127.0.0.1',ports['guard_obs']));send.sendto(obs,('127.0.0.1',ports['host_obs']))
        send.sendto(ack,('127.0.0.1',ports['host_execution']))
        rows.append({'host_ns':time.perf_counter_ns(),'local_tick':tick,'schedule_late_ms':late,'state':log,
                     'obs_hex':obs.hex(),'ack_hex':ack.hex(),'input_count':len(commands)})
    write_rows(Path(out)/'plant_HOST_SIMULATION.jsonl',rows)

def guard_worker(out,ready,event,ports,run_id,model_hash):
    native=Native();native.init_guard(run_id,model_hash)
    obs_sock,cmd_sock=socket_at(ports['guard_obs']),socket_at(ports['guard_cmd'])
    send=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    ready.put('guard');event.wait();start=time.perf_counter();rows=[]
    for tick in range(500):
        now,late=realtime_tick(start,tick);observations=drain(obs_sock);commands=drain(cmd_sock)
        approved,ack,log=native.guard(observations[-1] if observations else None,commands[-1] if commands else None)
        send.sendto(approved,('127.0.0.1',ports['plant']));send.sendto(ack,('127.0.0.1',ports['host_guard']))
        rows.append({'host_ns':time.perf_counter_ns(),'local_tick':tick,'schedule_late_ms':late,'guard':log,
                     'approved_hex':approved.hex(),'ack_hex':ack.hex(),'obs_packets':len(observations),
                     'command_packets':len(commands)})
    write_rows(Path(out)/'guard_HOST_SIMULATION.jsonl',rows)

def host_worker(out,ready,event,ports,run_id,checkpoint,fault,regime):
    import threading
    from src.wm import CPUPlanner,load_cpu_model
    planner=CPUPlanner(load_cpu_model(checkpoint));hash_value=hashlib.sha256(Path(checkpoint).read_bytes()).digest()
    obs_sock,ack_sock,exec_sock=socket_at(ports['host_obs']),socket_at(ports['host_guard']),socket_at(ports['host_execution'])
    send=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    ready.put('host');event.wait();start=time.perf_counter();rows=[];receipts=[];history=[];actions=[];last_action=0.;seq=0
    timers=[];send_events=[];previous_wire=None
    def delayed_send(wire):
        send.sendto(wire,('127.0.0.1',ports['guard_cmd']))
        send_events.append({'event':'delayed_send','host_ns':time.perf_counter_ns(),'hex':wire.hex()})
    for frame in range(25):
        _,late=realtime_tick(start,frame,.2)
        for s,label in [(ack_sock,'guard'),(exec_sock,'execution')]:
            for raw in drain(s):receipts.append({'received_host_ns':time.perf_counter_ns(),'channel':label,'hex':raw.hex()})
        observations=drain(obs_sock)
        if not observations:continue
        obs=Packet.decode(observations[-1]);history.append(list(obs.payload))
        if len(history)>1:actions.append([last_action])
        history=history[-11:];actions=actions[-10:]
        result=planner.plan(history,actions);seq+=1;last_action=result['action']
        before=time.perf_counter_ns()
        proposed=Packet(Kind.PROPOSED_CMD,Role.LAPTOP,Clock.HOST,run_id,seq,obs.seq,monotonic_ns=before,
                        deadline=obs.tick+40,model_hash=hash_value,payload=(last_action,)+(0.,)*7)
        wire=proposed.encode();serialized=time.perf_counter_ns();injected='none';sent=True
        if frame==5:
            if fault=='crc':wire=wire[:100]+bytes([wire[100]^1])+wire[101:];injected='crc'
            if fault=='version':wire=proposed.changed(model_hash=bytes(32)).encode();injected='version'
            if fault=='replay':wire=previous_wire;injected='replay'
            if fault=='nan':wire=proposed.changed(payload=(float('nan'),)+(0.,)*7).encode();injected='nan'
            if fault=='delay':
                timer=threading.Timer(.25,delayed_send,args=(wire,));timer.start();timers.append(timer)
                sent=False;injected='250ms_network_send_delay'
        if fault=='drop' and 5<=frame<=7:sent=False;injected='drop'
        if fault=='disconnect' and frame>=5:sent=False;injected='disconnected'
        if sent:send.sendto(wire,('127.0.0.1',ports['guard_cmd']))
        completed=time.perf_counter_ns()
        rows.append({'frame':frame,'obs_seq':obs.seq,'obs_tick':obs.tick,'obs_hex':observations[-1].hex(),
                     'planning':result,'proposal_hex':wire.hex(),'sent':sent,'fault':injected,
                     'serialize_ms':(serialized-before)/1e6,'send_call_ms':(completed-serialized)/1e6,
                     'host_full_compute_ms':result['total_ms']+(completed-before)/1e6,'schedule_late_ms':late,
                     'obs_receive_host_ns':before,'send_completed_host_ns':completed})
        previous_wire=wire
    time.sleep(.21)
    for timer in timers:timer.join(timeout=1)
    for s,label in [(ack_sock,'guard'),(exec_sock,'execution')]:
        for raw in drain(s):receipts.append({'received_host_ns':time.perf_counter_ns(),'channel':label,'hex':raw.hex()})
    write_rows(Path(out)/'host.jsonl',rows);write_rows(Path(out)/'host_receipts.jsonl',receipts)
    write_rows(Path(out)/'injected_send_events.jsonl',send_events)

def run(out,checkpoint,fault,regime,run_id,base_port):
    out.mkdir(parents=True,exist_ok=False)
    names=['plant','guard_obs','guard_cmd','host_obs','host_guard','host_execution']
    ports={name:base_port+i for i,name in enumerate(names)}
    ctx=mp.get_context('spawn');ready,event=ctx.Queue(),ctx.Event()
    digest=hashlib.sha256(checkpoint.read_bytes()).digest()
    args=[(plant_worker,(str(out),ready,event,ports,run_id,regime)),
          (guard_worker,(str(out),ready,event,ports,run_id,digest)),
          (host_worker,(str(out),ready,event,ports,run_id,str(checkpoint),fault,regime))]
    processes=[ctx.Process(target=target,args=params) for target,params in args]
    try:
        for p in processes:p.start()
        ready_names=[ready.get(timeout=20) for _ in processes]
        event.set()
        for p in processes:p.join(timeout=15)
        if any(p.is_alive() or p.exitcode!=0 for p in processes):raise RuntimeError('Loopback child failure')
        manifest={'evidence_level':'HOST_SIMULATION_REAL_UDP','hardware_participation':False,'data_role':'preformal_software',
                  'run_id':run_id,'regime':regime,'fault':fault,'checkpoint':str(checkpoint),'checkpoint_sha256':digest.hex(),
                  'ports':ports,'ready':ready_names,'formal_started':False,'periods_ms':{'plant':10,'guard':10,'wm':200}}
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(out)
    finally:
        for p in processes:
            if p.is_alive():p.terminate()
        for p in processes:p.join(timeout=2)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--fault',choices=['none','crc','version','replay','nan','delay','drop','disconnect'],default='none')
    parser.add_argument('--regime',choices=['N','S','N_return'],default='N');parser.add_argument('--run-id',type=int,default=800101)
    parser.add_argument('--base-port',type=int,default=33001);args=parser.parse_args()
    run(args.out.resolve(),args.checkpoint.resolve(),args.fault,args.regime,args.run_id,args.base_port)
