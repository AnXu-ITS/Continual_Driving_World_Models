"""Per-interface loopback proxy for independent same-IP MATLAB management.

Transports encrypted SSH and XCP bytes; never interprets credentials or issues
target commands. Physical source addresses/interfaces are fixed in run config.
"""
import argparse
import asyncio
import json
from pathlib import Path
import socket
import struct
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.network import bound_udp

class UDPProxy(asyncio.DatagramProtocol):
    def __init__(self,physical,port,stats):
        self.physical,self.port,self.stats=physical,port,stats;self.peers={}
    def connection_made(self,transport):self.transport=transport
    def datagram_received(self,data,address):
        if not address[0].startswith('127.'):return
        if address not in self.peers:
            sock=bound_udp(self.physical['host_address'],0,self.physical['interface'])
            self.peers[address]=sock
            asyncio.create_task(self.responses(sock,address))
        self.peers[address].sendto(data,(self.physical['target_address'],self.port))
        self.stats['udp_out']+=1
    async def responses(self,sock,address):
        loop=asyncio.get_running_loop()
        while True:
            try:data,source=await loop.sock_recvfrom(sock,65535)
            except (OSError,asyncio.CancelledError):break
            if source[0]==self.physical['target_address']:
                self.transport.sendto(data,address);self.stats['udp_in']+=1

async def tcp_peer(reader,writer,physical,port,stats):
    sock=socket.socket(socket.AF_INET,socket.SOCK_STREAM);sock.bind((physical['host_address'],0))
    sock.setsockopt(socket.IPPROTO_IP,31,struct.pack('!I',physical['interface']));sock.setblocking(False)
    remote_writer=None
    try:
        await asyncio.wait_for(asyncio.get_running_loop().sock_connect(sock,(physical['target_address'],port)),timeout=10)
        remote_reader,remote_writer=await asyncio.open_connection(sock=sock)
        stats['tcp_connections']+=1
        async def copy(src,dst):
            while True:
                data=await src.read(65536)
                if not data:break
                dst.write(data);await dst.drain()
        tasks=[asyncio.create_task(copy(reader,remote_writer)),asyncio.create_task(copy(remote_reader,writer))]
        await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
    except Exception as exc:
        stats['tcp_errors'].append({'port':port,'error':str(exc)})
    finally:
        writer.close()
        if remote_writer:remote_writer.close()
        else:sock.close()

async def main(out,config):
    servers=[];transports=[];stats={name:{'tcp_connections':0,'tcp_errors':[],'udp_in':0,'udp_out':0} for name in ['plant','guard']}
    for name,proxy_address in [('plant','127.0.0.50'),('guard','127.0.0.54')]:
        physical=config[name]
        for port in [22,5555,5556]:
            async def handler(reader,writer,p=physical,number=port,s=stats[name]):await tcp_peer(reader,writer,p,number,s)
            servers.append(await asyncio.start_server(handler,proxy_address,port))
        for port in range(5500,5561):
            transport,_=await asyncio.get_running_loop().create_datagram_endpoint(
                lambda p=physical,n=port,s=stats[name]:UDPProxy(p,n,s),local_addr=(proxy_address,port))
            transports.append(transport)
    (out/'management_proxy_ready.txt').write_text('ready',encoding='utf-8');started=time.monotonic()
    while time.monotonic()-started<7200 and not (out/'management_proxy_stop.txt').exists():await asyncio.sleep(.1)
    for server in servers:server.close()
    for transport in transports:transport.close()
    (out/'management_proxy_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--config',type=Path,required=True)
    a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    asyncio.run(main(out,json.loads(a.config.read_text())))
