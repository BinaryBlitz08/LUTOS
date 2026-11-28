"""Minimal LiteX serial-boot (SFL) uploader over a TCP socket.

litex_term can't drive litex_sim's TCP UART (it runs termios on the fd), so this
reuses LiteX's own SFL frame/CRC to upload a firmware .bin to the device and
jump to it, then relays the device's UART output. Used to boot the LUTOS kernel
in litex_sim.

    python -m hw.soc.sflboot <host> <port> <firmware.bin> [addr] [exit_marker]
"""

from __future__ import annotations

import socket
import sys
import time

from litex.tools.litex_term import (
    SFLFrame, sfl_magic_req, sfl_magic_ack, sfl_cmd_load, sfl_cmd_jump,
    sfl_ack_success, sfl_ack_crcerror)


def _send_frame(s, frame):
    enc = frame.encode()
    for _ in range(16):
        s.sendall(enc)
        b = s.recv(1)
        while b and b not in (sfl_ack_success, sfl_ack_crcerror):
            b = s.recv(1)                     # skip stray (e.g. leftover magic) bytes
        if b == sfl_ack_success:
            return
    raise SystemExit("SFL frame not acked")


def main():
    host, port, binpath = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    addr = int(sys.argv[4], 0) if len(sys.argv) > 4 else 0x40000000
    exit_on = sys.argv[5] if len(sys.argv) > 5 else "[lutos] done."
    data = open(binpath, "rb").read()

    s = socket.create_connection((host, port), timeout=120)
    s.settimeout(60)

    # wait for the device's serial-boot magic request
    buf = b""
    while sfl_magic_req not in buf:
        chunk = s.recv(4096)
        if not chunk:
            raise SystemExit("connection closed before magic")
        sys.stdout.write(chunk.decode("latin1")); sys.stdout.flush()
        buf = (buf + chunk)[-256:]
    s.sendall(sfl_magic_ack)
    time.sleep(0.4)                           # let any in-flight magic drain
    try:
        s.setblocking(False)
        while True:
            if not s.recv(4096):
                break
    except BlockingIOError:
        pass
    s.setblocking(True); s.settimeout(60)

    print(f"\n[sflboot] uploading {len(data)} bytes to 0x{addr:08x}...")
    chunk_sz = 128
    off = 0
    while off < len(data):
        fr = SFLFrame()
        fr.cmd = sfl_cmd_load
        fr.payload = (addr + off).to_bytes(4, "big") + data[off:off + chunk_sz]
        _send_frame(s, fr)
        off += chunk_sz
    print("[sflboot] upload complete; jumping.")
    fr = SFLFrame()
    fr.cmd = sfl_cmd_jump
    fr.payload = addr.to_bytes(4, "big")
    _send_frame(s, fr)

    out = ""
    while True:
        try:
            chunk = s.recv(4096)
        except socket.timeout:
            break
        if not chunk:
            break
        t = chunk.decode("latin1")
        sys.stdout.write(t); sys.stdout.flush()
        out += t
        if exit_on in out:
            break
    print("\n[sflboot] done.")


if __name__ == "__main__":
    main()
