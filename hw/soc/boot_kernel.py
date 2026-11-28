"""Boot the LUTOS kernel firmware in litex_sim over the stdio serial console.

Spawns the litex_sim VexRiscv SoC (serial2console), speaks LiteX serial-boot
(SFL) over the subprocess's stdin/stdout to upload kernel/fw/lutos.bin and jump
to it, then relays the kernel's UART output.  Avoids serial2tcp (crashes on
macOS) and litex_term's TTY-only socket handling.

    PYTHONPATH=~/litex/litex ~/lutos-env/bin/python -m hw.soc.boot_kernel
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

from litex.tools.litex_term import (
    SFLFrame, sfl_magic_req, sfl_magic_ack, sfl_cmd_load, sfl_cmd_jump,
    sfl_ack_success, sfl_ack_crcerror)

HERE = os.path.dirname(__file__)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
FW = os.path.join(REPO, "kernel", "fw", "lutos.bin")
ADDR = 0x40000000
EXIT_ON = b"[lutos] done."


def read_byte(p):
    b = p.stdout.read(1)
    if b == b"":
        raise SystemExit("sim closed stdout")
    return b


def send_frame(p, frame):
    enc = frame.encode()
    for _ in range(32):
        p.stdin.write(enc); p.stdin.flush()
        b = read_byte(p)
        tries = 0
        while b not in (sfl_ack_success, sfl_ack_crcerror) and tries < 4096:
            sys.stdout.buffer.write(b); sys.stdout.flush()   # echo stray text
            b = read_byte(p); tries += 1
        if b == sfl_ack_success:
            return
    raise SystemExit("frame not acked")


def main():
    data = open(FW, "rb").read()
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.expanduser("~/litex/litex")
    env["PATH"] = os.path.expanduser("~/lutos-env/bin") + ":" + env.get("PATH", "")
    env["CXXFLAGS"] = "-std=c++17"
    py = os.path.expanduser("~/lutos-env/bin/python")
    p = subprocess.Popen(
        [py, "-m", "hw.soc.run_litex_sim", "--with-sdram", "--threads", "4"],
        cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, bufsize=0)

    # wait for the serial-boot magic request
    window = b""
    while sfl_magic_req not in window:
        b = read_byte(p)
        sys.stdout.buffer.write(b); sys.stdout.flush()
        window = (window + b)[-64:]
    p.stdin.write(sfl_magic_ack); p.stdin.flush()
    print(f"\n[boot_kernel] magic seen; uploading {len(data)} bytes...", flush=True)

    off = 0
    while off < len(data):
        fr = SFLFrame(); fr.cmd = sfl_cmd_load
        fr.payload = (ADDR + off).to_bytes(4, "big") + data[off:off + 128]
        send_frame(p, fr)
        off += 128
    fr = SFLFrame(); fr.cmd = sfl_cmd_jump
    fr.payload = ADDR.to_bytes(4, "big")
    send_frame(p, fr)
    print("[boot_kernel] jumped; kernel output follows:\n", flush=True)

    out = b""
    while EXIT_ON not in out:
        b = read_byte(p)
        sys.stdout.buffer.write(b); sys.stdout.flush()
        out += b
    print("\n[boot_kernel] done.", flush=True)
    p.terminate()


if __name__ == "__main__":
    main()
