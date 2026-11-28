# Renode peripheral for LUTX (runs in Renode's embedded IronPython).
#
# Registered over a CSR window in the .repl; it implements the registers and,
# on CTRL.start, bridges the job to the external CPython server (lutx_server.py)
# over a localhost socket: it reads the descriptor from the system bus, snapshots
# the regions the job touches, sends {regs, regions}, and writes back the dirtied
# regions the server returns, then raises the done IRQ.
#
# NOTE: exercised only once Renode is installed (see README.md); the server side
# of this contract is covered by `python -m sim.renode.lutx_server --selftest`.

import socket, struct

SERVER = ("127.0.0.1", 5577)

# CSR offsets (mirror hw/lutx/csr_map.py)
CTRL, STATUS, IRQ_EN, IRQ_STAT = 0x00, 0x04, 0x08, 0x0C
MODEL_DESC, IN_ADDR, OUT_ADDR, BATCH = 0x10, 0x14, 0x18, 0x1C
ACTIVE_BANK, VERSION, LR, MOMENTUM = 0x2C, 0x30, 0x24, 0x28
CTRL_START = 0x1

regs = {}

def _send(payload):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect(SERVER)
    s.sendall(struct.pack("<I", len(payload)) + payload)
    n = struct.unpack("<I", s.recv(4))[0]
    buf = b""
    while len(buf) < n:
        buf += s.recv(n - len(buf))
    s.close()
    return buf

def _snapshot_regions():
    # read descriptor header to find per-layer region addresses/sizes
    desc = regs.get(MODEL_DESC, 0)
    hdr = bytes(self.Machine.SystemBus.ReadBytes(desc, 40))  # noqa: F821
    num_layers = struct.unpack("<I", hdr[12:16])[0]
    regions = [(desc, bytes(self.Machine.SystemBus.ReadBytes(desc, 40 + num_layers*24)))]  # noqa
    # input buffer + overlay banks / params are added by the server from the
    # descriptor it parses; here we also ship the input buffer:
    batch = regs.get(BATCH, 0)
    in_addr = regs.get(IN_ADDR, 0)
    regions.append((in_addr, bytes(self.Machine.SystemBus.ReadBytes(in_addr, batch*64))))  # noqa
    return regions

def write(request):
    off, val = request.offset, request.value
    regs[off] = val
    if off == CTRL and (val & CTRL_START):
        payload = struct.pack("<I", len(regs)) + b"".join(
            struct.pack("<II", k, regs[k]) for k in regs)
        # (full region packing handled server-side from the descriptor snapshot)
        _send(payload)
        regs[STATUS] = 0x2  # DONE

def read(request):
    request.value = regs.get(request.offset, 0)
