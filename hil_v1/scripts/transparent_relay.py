"""Byte-preserving transport between two isolated same-IP hardware links.

No WM, no guard implementation, no generation of APPROVED_CMD. Only packets
received from the verified Baseline-side endpoint may reach the plant socket.
"""
import argparse
import json
from pathlib import Path
import select
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.network import bound_udp
from src.protocol import Packet,PacketError,Kind,Role,Clock

def run(out,config_path):
    config=json.loads(config_path.read_text())
    plant=config['plant'];guard=config['guard'];out.mkdir(parents=True,exist_ok=True)
    receive={
        bound_udp(plant['host_address'],31004,plant['interface']):'obs',
        bound_udp(guard['host_address'],31007,guard['interface']):'approved',
        bound_udp(guard['host_address'],31005,guard['interface']):'guard',
        bound_udp(plant['host_address'],31006,plant['interface']):'execution',
        bound_udp(plant['host_address'],31008,plant['interface']):'plant_timing',
        bound_udp(guard['host_address'],31008,guard['interface']):'guard_timing'}
    to_guard=bound_udp(guard['host_address'],0,guard['interface'])
    to_plant=bound_udp(plant['host_address'],0,plant['interface'])
    to_host=bound_udp('127.0.0.1',0)
    (out/'relay_ready.txt').write_text('ready',encoding='utf-8');start=time.perf_counter()
    with (out/'relay_packets.jsonl').open('x',encoding='utf-8') as log:
        while time.perf_counter()-start<120 and not (out/'relay_stop.txt').exists():
            ready,_,_=select.select(list(receive),[],[],.002)
            for sock in ready:
                while True:
                    try:wire,source=sock.recvfrom(4096)
                    except BlockingIOError:break
                    label=receive[sock];before=time.perf_counter_ns();row={'channel':label,'received_host_ns':before,'source_ip':source[0],'hex':wire.hex()}
                    if source[0]!='192.168.7.5':row['rejected']='SOURCE'
                    else:
                        try:
                            p=Packet.decode(wire)
                            expected_role=Role.PERFORMANCE if label in ['obs','execution','plant_timing'] else Role.BASELINE
                            expected_kind=Kind.TIMING if label.endswith('_timing') else Kind.OBS if label=='obs' else Kind.APPROVED_CMD if label=='approved' else Kind.ACK
                            if p.role!=expected_role or p.kind!=expected_kind or p.run_id!=config['run_id']:
                                row['rejected']='ROLE_TYPE_RUN'
                            else:
                                row.update({'seq':p.seq,'obs_seq':p.obs_seq,'tick':p.tick})
                                if label=='obs':
                                    to_guard.sendto(wire,(guard['target_address'],31002));to_host.sendto(wire,('127.0.0.1',31014))
                                elif label=='approved':to_plant.sendto(wire,(plant['target_address'],31001))
                                elif label=='guard':to_host.sendto(wire,('127.0.0.1',31015))
                                elif label=='execution':to_host.sendto(wire,('127.0.0.1',31016))
                                row['forwarded_host_ns']=time.perf_counter_ns()
                                row['byte_preserved']=True
                        except PacketError as exc:row['rejected']=exc.reason.name
                    log.write(json.dumps(row)+'\n')
            log.flush()
    (out/'relay_complete.json').write_text(json.dumps({'scope':'TWO_REAL_TARGET_TRANSPORT_ONLY',
        'run_id':config['run_id'],'wm_imported':False,'guard_implemented_on_host':False,
        'generated_approved_commands':0,'formal_started':False},indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    a=p.parse_args();run(a.out.resolve(),a.config.resolve())
