"""Generate the figures for the LUTOS report as vector PDFs in docs/figures/.

Each figure corresponds to a \\includegraphics in docs/LUTOS_report.tex. Data are
the measured cycle-accurate results (E5/E6/E9), the synthesis/latency model, and
the accuracy run (eval/results/full_best_params.npz run log).

    python -m eval.make_report_figures
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "savefig.bbox": "tight",
})

KERN = "#2C6E9B"
ACCEL = "#B5522E"
HW = "#3E7D4F"
MEM = "#7A5BA6"


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path)                       # vector PDF for LaTeX
    fig.savefig(path[:-4] + ".png", dpi=150)  # PNG mirror (also Overleaf-ready)
    plt.close(fig)
    print("wrote", os.path.relpath(path))


# --- 1. E5: preemption granularity vs inference tail latency ---------------
def fig_preemption():
    labels = ["FIFO\n(run-to-\ncompletion)", "epoch\nboundary",
              "micro-batch\nboundary", "layer\nboundary"]
    tail = [180460, 88971, 31070, 20375]  # cycles
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.bar(labels, [t / 1000 for t in tail],
                  color=[ACCEL, "#C98A6E", "#6E97B5", KERN])
    ax.set_ylabel("inference tail latency (kcycles)")
    ax.set_title("Preemption granularity vs. inference tail latency (E5)")
    for b, t in zip(bars, tail):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3,
                f"{t//1000}k", ha="center", va="bottom", fontsize=9)
    ax.annotate("", xy=(3, 30), xytext=(0, 185),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
    ax.text(1.5, 120, r"$\sim$9$\times$ lower", fontsize=10, style="italic")
    ax.set_ylim(0, 200)
    save(fig, "fig_preemption.pdf")


# --- 2. E6: scheduler tick rate vs accelerator context-switch overhead -----
def fig_ctxswitch_tick():
    import numpy as np
    f = np.logspace(1, 5, 50)          # tick rate 10 Hz .. 100 kHz
    clock = 100e6                      # 100 MHz
    part = 202 * f / clock * 100       # overhead %
    spill = 13894 * f / clock * 100
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.loglog(f, part, color=KERN, lw=2, label="partitioned BRAM (202 cyc)")
    ax.loglog(f, spill, color=ACCEL, lw=2, label="shared + spill (13894 cyc)")
    ax.axhline(100, color="black", ls="--", lw=1)
    ax.text(1.2e4, 120, "100% (saturated)", fontsize=8, ha="right")
    ax.set_xlabel("scheduler tick rate (Hz)")
    ax.set_ylabel("accel. context-switch overhead (%)")
    ax.set_title("Tick rate vs. context-switch overhead (E6, @100 MHz)")
    ax.set_ylim(1e-3, 3e2)
    ax.legend(loc="upper left")
    save(fig, "fig_ctxswitch_tick.pdf")


# --- 3. E9: model-paging LRU hit rate vs overlay slots ---------------------
def fig_paging_lru():
    slots = ["S = 1", "S = 2", "S = 3"]
    hit = [0, 41, 75]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    bars = ax.bar(slots, hit, color=[ACCEL, "#8E7AB0", HW])
    ax.set_ylabel("page-in hit rate (%)")
    ax.set_title("Model paging: LRU hit rate vs. overlay slots (E9)")
    ax.set_ylim(0, 100)
    notes = ["thrashes", "hot model resident", "all resident"]
    for b, h, n in zip(bars, hit, notes):
        ax.text(b.get_x() + b.get_width() / 2, h + 2, f"{h}%",
                ha="center", va="bottom", fontsize=9)
        ax.text(b.get_x() + b.get_width() / 2, 6, n, ha="center",
                va="bottom", fontsize=7.5, color="white", rotation=0)
    save(fig, "fig_paging_lru.pdf")


# --- 4. Deploy / reconfiguration time: bitstream vs truth-table DMA --------
def fig_deploy():
    labels = ["partial bitstream\n(~90 KB, ICAP)", "truth-table DMA\n(~2.4 KB)"]
    us = [225.0, 7.0]
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    bars = ax.bar(labels, us, color=[MEM, HW])
    ax.set_yscale("log")
    ax.set_ylabel("model deploy time (us, log)")
    ax.set_title("Model swap: bitstream vs. truth-table DMA")
    for b, v in zip(bars, us):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:g} us",
                ha="center", va="bottom", fontsize=9)
    ax.text(0.5, 40, r"$\sim$32$\times$ faster", ha="center", fontsize=10,
            style="italic")
    ax.set_ylim(1, 1e3)
    save(fig, "fig_deploy.pdf")


# --- 5. Inference latency by implementation --------------------------------
def fig_infer_latency():
    labels = ["software\n(bit-sliced)", "LUTX overlay\n(P = 64)",
              "hardwired\npipeline"]
    us = [480.0, 1.28, 0.04]
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    bars = ax.bar(labels, us, color=[ACCEL, KERN, HW])
    ax.set_yscale("log")
    ax.set_ylabel("latency per image (us, log)")
    ax.set_title("Inference latency by implementation (full model)")
    tags = ["~2 K img/s", "~781 K img/s", "~100 M img/s"]
    for b, v, t in zip(bars, us, tags):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v:g} us",
                ha="center", va="bottom", fontsize=9)
        ax.text(b.get_x() + b.get_width() / 2, v * 0.35, t, ha="center",
                va="top", fontsize=7.5)
    ax.text(2.0, 120, r"$\sim$12000$\times$ vs SW", ha="center", fontsize=9,
            style="italic")
    ax.set_ylim(1e-2, 2e3)
    save(fig, "fig_infer_latency.pdf")


# --- 6. Accuracy: sharpness annealing closes the discretization gap --------
def fig_annealing():
    ep = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35, 38, 41, 44, 47, 50, 53, 56, 59]
    disc = [89.24, 91.70, 92.22, 92.48, 92.50, 92.78, 93.14, 93.06, 93.06, 93.12,
            93.56, 93.12, 93.22, 93.30, 93.04, 93.12, 92.92, 92.86, 92.96, 92.96]
    rel = [90.60, 92.52, 93.42, 93.46, 93.66, 93.78, 93.76, 93.74, 93.84, 93.94,
           93.92, 93.98, 94.02, 93.98, 94.00, 93.98, 94.06, 94.02, 94.02, 94.00]
    beta = [1.21, 1.52, 1.83, 2.15, 2.46, 2.77, 3.08, 3.40, 3.71, 4.02,
            4.33, 4.65, 4.96, 5.27, 5.58, 5.90, 6.00, 6.00, 6.00, 6.00]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.plot(ep, rel, color=KERN, marker="o", ms=3, lw=1.8, label="relaxed (val)")
    ax.plot(ep, disc, color=ACCEL, marker="s", ms=3, lw=1.8, label="discrete (val)")
    ax.fill_between(ep, disc, rel, color="gray", alpha=0.15)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation accuracy (%)")
    ax.set_title("Sharpness annealing closes the discretization gap")
    ax.set_ylim(88, 95)
    ax.legend(loc="lower right")
    ax2 = ax.twinx()
    ax2.plot(ep, beta, color=HW, ls="--", lw=1.4, label=r"$\beta$ (sharpness)")
    ax2.set_ylabel(r"sharpness $\beta$", color=HW)
    ax2.tick_params(axis="y", labelcolor=HW)
    ax2.set_ylim(0, 7)
    ax2.grid(False)
    ax2.legend(loc="center right")
    save(fig, "fig_annealing.pdf")


if __name__ == "__main__":
    fig_preemption()
    fig_ctxswitch_tick()
    fig_paging_lru()
    fig_deploy()
    fig_infer_latency()
    fig_annealing()
    print("done ->", os.path.relpath(OUT))
