"""Download the authors' Mirai capture and read packet headers from it."""

import hashlib
import io
import struct
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "data" / "mirai.zip"
URL = "https://raw.githubusercontent.com/ymirsky/Kitsune-py/master/mirai.zip"
SHA256 = "c753fa53fa1f252df27ca493f6ad59d98529bb28f25f049571b92a58daa9ddd6"
TELNET = (23, 2323)


def fetch():
    if not PATH.exists():
        with urllib.request.urlopen(URL, timeout=120) as reply:
            content = reply.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("checksum mismatch, the file has changed")
        PATH.parent.mkdir(exist_ok=True)
        PATH.write_bytes(content)
    return PATH


def parse_packet(p):
    """Return (sender MAC, source IP, target IP, source port, target port).

    Addresses that a packet does not have are None. Ports exist for TCP and UDP.
    """
    mac, kind = p[6:12], int.from_bytes(p[12:14], "big")
    if kind == 0x0806:  # ARP carries IP addresses but has no ports
        return mac, p[28:32], p[38:42], None, None
    if kind == 0x0800:
        start, protocol, src, dst = 14 + (p[14] & 15) * 4, p[23], p[26:30], p[30:34]
        first_fragment = (int.from_bytes(p[20:22], "big") & 0x1FFF) == 0
    elif kind == 0x86DD:
        start, protocol, src, dst, first_fragment = 54, p[20], p[22:38], p[38:54], True
    else:
        return mac, None, None, None, None
    if protocol in (6, 17) and first_fragment and len(p) >= start + 4:
        return mac, src, dst, *struct.unpack_from(">HH", p, start)
    return mac, src, dst, None, None


def read_pcap(data):
    """Return arrival times, sizes and parsed headers of every packet."""
    order = "<" if data[:4] == b"\xd4\xc3\xb2\xa1" else ">"
    if struct.unpack_from(order + "I", data)[0] != 0xA1B2C3D4:
        raise ValueError("not a classic pcap file")
    position, times, sizes, headers = 24, [], [], []
    while position < len(data):
        seconds, micros, stored, size = struct.unpack_from(order + "IIII", data, position)
        position += 16
        times.append(seconds + micros / 1e6)
        sizes.append(size)
        headers.append(parse_packet(data[position : position + stored]))
        position += stored
    return np.array(times), np.array(sizes, float), headers


def load():
    with zipfile.ZipFile(io.BytesIO(fetch().read_bytes())) as archive:
        return read_pcap(archive.read("mirai.pcap"))


def attack_start(headers):
    """Index of the first Telnet packet.

    The capture comes without labels. Mirai breaks in over Telnet, and nothing
    in this network uses Telnet before the infection, so its first appearance
    marks the start of the attack.
    """
    return next(i for i, h in enumerate(headers) if h[4] in TELNET)
