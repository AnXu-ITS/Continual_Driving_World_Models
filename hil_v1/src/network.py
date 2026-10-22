"""Bind source address AND outgoing interface for isolated same-IP target links."""
import socket
import struct

def bound_udp(address,port,interface=None):
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    sock.bind((address,port))
    if interface is not None:
        # Windows IP_UNICAST_IF (31) expects an IF_INDEX in network byte order.
        sock.setsockopt(socket.IPPROTO_IP,31,struct.pack('!I',interface))
    sock.setblocking(False)
    return sock
