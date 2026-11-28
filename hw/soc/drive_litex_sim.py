"""Drive the LUTX litex_sim run expect-style: wait for the BIOS `litex>` prompt
(so the serialboot phase times out without eating our input), then feed the
mem_write/mem_read script that sets up a tiny model and launches LUTX, and
capture the predicted class LUTX writes back to DRAM.

Run:
    PYTHONPATH=~/litex/litex ~/lutos-env/bin/python -m hw.soc.drive_litex_sim
"""

from __future__ import annotations

import os
import select
import subprocess
import sys
import time

HERE = os.path.dirname(__file__)
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))

COMMANDS = [
    "mem_write 0x40000000 0x1",   "mem_write 0x40000004 0x2",
    "mem_write 0x40000008 0x2",   "mem_write 0x4000000c 0x1",
    "mem_write 0x40000010 0x2",   "mem_write 0x40000014 0x40000100",
    "mem_write 0x40000018 0x40000200",
    "mem_write 0x40000100 0x1",   "mem_write 0x40000104 0x10000",
    "mem_write 0x40000200 0x8",   "mem_write 0x40000204 0xe",
    "mem_write 0x40000300 0x1",   "mem_write 0x40000304 0x0",
    "mem_write 0x40000400 0xdead",
    "mem_write 0xf0001004 0x40000000",   # LUTX.model_desc
    "mem_write 0xf0001008 0x40000300",   # LUTX.in_addr
    "mem_write 0xf000100c 0x40000400",   # LUTX.out_addr
    "mem_write 0xf0001000 0x1",          # LUTX.start
    "mem_read 0xf0001014",               # done
    "mem_read 0x40000400",               # prediction (expect 0x00000001)
]


def main():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.expanduser("~/litex/litex")
    env["PATH"] = os.path.expanduser("~/lutos-env/bin") + ":" + env.get("PATH", "")
    env["CXXFLAGS"] = "-std=c++17"
    py = os.path.expanduser("~/lutos-env/bin/python")
    p = subprocess.Popen(
        [py, "-m", "hw.soc.run_litex_sim", "--with-sdram", "--threads", "4"],
        cwd=REPO, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, bufsize=0)

    transcript = []
    sent = False
    done_reading_deadline = None
    start = time.time()
    while True:
        if time.time() - start > 420:
            break
        r, _, _ = select.select([p.stdout], [], [], 1.0)
        if r:
            chunk = os.read(p.stdout.fileno(), 4096)
            if not chunk:
                break
            text = chunk.decode("utf-8", "ignore")
            transcript.append(text)
            sys.stdout.write(text); sys.stdout.flush()
            joined = "".join(transcript)
            # the "litex> " prompt has no newline and may stay buffered, so
            # trigger on the Console banner (which flushes) once boot has ended.
            if (not sent) and ("Console" in joined) and ("Memtest" in joined):
                time.sleep(2)
                for c in COMMANDS:
                    p.stdin.write((c + "\n").encode()); p.stdin.flush()
                    time.sleep(0.3)
                sent = True
                done_reading_deadline = time.time() + 90
        if sent and done_reading_deadline and time.time() > done_reading_deadline:
            break
    try:
        p.terminate()
    except Exception:
        pass

    full = "".join(transcript)
    # the prediction is the last mem dump of address 0x40000400
    import re
    hits = re.findall(r"0x40000400\s+([0-9a-fA-F ]+)", full)
    print("\n==== RESULT ====")
    if hits:
        last = hits[-1].split()
        word = "".join(reversed(last[:4])) if len(last) >= 4 else last[0]
        print(f"mem[0x40000400] bytes = {last[:4]}  -> prediction word 0x{word}")
        print("PASS" if word.lstrip('0') in ("1",) else "CHECK (expected class 1)")
    else:
        print("no mem_read of 0x40000400 captured")


if __name__ == "__main__":
    main()
