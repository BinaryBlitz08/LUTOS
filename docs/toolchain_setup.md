# LUTOS toolchain setup (macOS, Apple Silicon)

Status legend: ✅ installed in this environment · 🔄 installing (brew) · ✋ manual
step you must run yourself (interactive or large download).

| Tool | Needed by phase | Status |
|------|-----------------|--------|
| Python 3.13 + NumPy | 0,1 | ✅ |
| PyTorch + torchvision | 0 | ✅ (CPU; MPS available on Mac) |
| Homebrew, Xcode CLT, clang | all | ✅ |
| Verilator 5.052, Yosys 0.70 | 3,4 | ✅ brew |
| json-c, libevent, zlib, qemu | 2,3 | ✅ brew (litex_sim link deps) |
| Icarus Verilog | 3 (quick checks) | ✅ brew |
| cocotb, pytest, matplotlib | 1,3,6 | ✅ pip |
| RISC-V GCC (rv32ima) | 4,5 | ✅ xPack 15.2.0 via xpm, symlinked to /opt/homebrew/bin |
| LiteX + VexRiscv | 2,3 | ✅ in `~/lutos-env` venv (`litex_sim` present) |
| Renode 1.17.0 | 2 | ✅ osx-arm64 portable → ~/Applications/Renode.app, symlinked to /opt/homebrew/bin (no MacPorts/mono/sudo) |
| Surfer (waveforms) | 3 | ✋ native/browser; reads VCD/FST |

## 1. Base tools
```bash
xcode-select --install                 # ✋ GUI popup — run yourself
brew install python@3.12 qemu json-c libevent zlib
```
`json-c`, `libevent`, `zlib` are what LiteX's Verilator sim (`litex_sim`) links against.

## 2. HDL tools
Either the OSS CAD Suite (one download, keeps versions consistent) or brew.
- OSS CAD Suite: get the **darwin-arm64** build from YosysHQ
  `oss-cad-suite-build` GitHub releases. Clear quarantine before extracting:
  ```bash
  xattr -d com.apple.quarantine <file>.tgz
  source oss-cad-suite/environment    # in each terminal
  ```
- brew alternative: `brew install verilator yosys icarus-verilog`

## 3. RISC-V cross-compiler
xPack `riscv-none-elf-gcc` has prebuilt Apple Silicon binaries. Compile with
`-march=rv32ima_zicsr -mabi=ilp32`. If LiteX doesn't pick up that prefix:
```bash
brew tap riscv-software-src/riscv && brew install riscv-tools   # slow, from source
```

## 4. LiteX + VexRiscv
```bash
python3 -m venv ~/lutos-env && source ~/lutos-env/bin/activate
mkdir litex && cd litex
curl -O https://raw.githubusercontent.com/enjoy-digital/litex/master/litex_setup.py
python3 litex_setup.py --init --install --config=standard
litex_sim --cpu-type=vexriscv        # smoke test: boots to LiteX BIOS prompt
```
LiteX ships VexRiscv as pre-generated Verilog — no Scala/sbt needed unless you
want a custom core (`brew install sbt openjdk`).

## 5. Python side
```bash
pip install torch numpy cocotb pytest matplotlib
```
PyTorch can use the Mac GPU via MPS for Phase 0 reference training.

## 6. Renode  ✅ installed (v1.17.0, osx-arm64 portable)
MacPorts has no Tahoe-era port and needs sudo; instead we used the official
**osx-arm64 portable** build (a self-contained .NET app, no mono):
```bash
curl -L -o renode.dmg \
  https://github.com/renode/renode/releases/download/v1.17.0/renode-1.17.0.osx-arm64-portable.dmg
hdiutil attach renode.dmg -nobrowse -readonly -mountpoint /tmp/renode_mnt
cp -R /tmp/renode_mnt/Renode.app ~/Applications/ && hdiutil detach /tmp/renode_mnt
find ~/Applications/Renode.app -exec xattr -c {} +       # clear quarantine
ln -sf ~/Applications/Renode.app/Contents/MacOS/renode /opt/homebrew/bin/renode
renode --disable-xwt --version                            # verify
```
Avoid the Docker route on Apple Silicon (Antmicro's image is amd64-only and
stalls under qemu). QEMU's `virt` machine is a fine stand-in for early kernel
bring-up.

## 7. Waveform viewer
GTKWave is flaky on recent macOS. **Surfer** is a modern native alternative
(also runs in a browser) and reads Verilator's VCD/FST files.
