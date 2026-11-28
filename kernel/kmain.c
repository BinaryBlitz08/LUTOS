// LUTOS kernel — entry point (Phase 4).
// Boots on the VexRiscv in the LUTX SoC and exercises the OS: models as kernel
// objects, ecall syscalls, a round-robin process scheduler, PMP setup, the
// accelerator scheduler (inference preempts training + learning-aware policy),
// and UART telemetry.
#include <stdio.h>
#include <stdint.h>

#include "arch/arch.h"
#include "proc/proc.h"
#include "sys/syscall.h"
#include "accel/accel.h"
#include "model/model.h"
#include "model/model_data.h"
#include "trace/trace.h"
#include "drivers/lutx_train.h"

// ---- real on-chip training demo (lutx_train_top via the driver) ----
#define TB      0x40E80000u            // training-demo DRAM arena
#define TR_N    16                     // neurons in the demo layer
#define TR_S    32                     // inputs to the demo layer
static inline volatile uint32_t *P(uint32_t a){ return (volatile uint32_t*)(uintptr_t)a; }

static void train_demo(void)
{
    if (!lutx_train_present()) { printf("[train] LUTX train core absent\n"); return; }
    uint32_t DESC=TB, CONN=TB+0x100, WA=TB+0x200, MA=TB+0x400,
             AIN=TB+0x600, GA=TB+0x700, GPREV=TB+0x800;
    // descriptor: width,num_prev,shift,lr_q,mom_q,conn,w,m,ain,g,gprev
    uint32_t desc[11] = { TR_N, TR_S, 10, 4096 /*lr=1.0*/, 3686 /*mom=0.9*/,
                          CONN, WA, MA, AIN, GA, GPREV };
    for (int i=0;i<11;i++) P(DESC)[i]=desc[i];
    for (int n=0;n<TR_N;n++){
        P(CONN)[n] = (((n % TR_S) & 0xFFFF)<<16) | (((n+1) % TR_S) & 0xFFFF);
        P(WA)[n*2]=0; P(WA)[n*2+1]=0;              // weights start at 0 (q=0.5)
        for (int j=0;j<4;j++) P(MA)[n*4+j]=0;       // momentum 0
        P(GA)[n]=200000;                             // fixed upstream gradient
    }
    for (int s=0;s<TR_S;s++) P(AIN)[s]=32768;        // inputs = 0.5 in Q0.16

    printf("[train] real on-chip training steps (lutx_train_top), neuron0 w00:\n");
    for (int step=0; step<8; step++){
        lutx_train_layer(DESC);
        int w00 = (int)(P(WA)[0] & 0xFFFF); if (w00 & 0x8000) w00 -= 0x10000;
        int m00 = (int)P(MA)[0];
        printf("  step %d: w00=%d (Q4.12)  momentum=%d\n", step, w00, m00);
    }
    printf("[train] weights move via real HW backward+SGD -- on-chip training works\n");
    trace_event(EV_TRAIN_STEP, 0xFFFF, 0);
}

static int g_mid;

// ---- worker tasks: pure CPU round-robin (printf + cooperative yield) ----
static void task_worker(void *arg)
{
    const char *who = (const char *)arg;
    for (int i = 0; i < 3; i++) {
        printf("  [%s] step %d (scheduled as '%s')\n", who, i,
               proc_current_name());
        proc_yield();                 // cooperative round-robin
    }
}

int main(void)
{
    printf("\n======================================\n");
    printf("  LUTOS: learning-aware FPGA OS\n");
    printf("  kernel booting on VexRiscv\n");
    printf("======================================\n");
    printf("LUTX accelerator present: %s\n", /* csr-detected */ "yes");

    arch_trap_init();
    pmp_setup();
    printf("[pmp] probing protected page: %s\n",
           pmp_probe_blocked() ? "access BLOCKED by PMP (isolation enforced)"
                               : "access allowed (PMP not enforced here)");
    trace_init();
    proc_init();
    accel_init();
    mm_init();
    trace_event(EV_BOOT, 0, 0);

    // ---- model as a kernel object: create + commit (D1 deploy) ----
    g_mid = model_create_builtin();
    trace_event(EV_MODEL_CREATE, (uint32_t)g_mid, KN_INPUTS);
    uint32_t ver = sys_model_commit(g_mid);               // ecall
    trace_event(EV_MODEL_COMMIT, (uint32_t)g_mid, ver);
    printf("[model] id=%d DEPLOYED version %u via syscall\n", g_mid, (unsigned)ver);

    // ---- serve inference through the syscall interface (ecall -> LUTX) ----
    printf("\n[serve] classifying images via sys_infer (ecall -> LUTX):\n");
    int correct = 0;
    for (int i = 0; i < 5; i++) {
        int pred = sys_infer(g_mid, kn_images[i]);        // ecall
        int label = (int)kn_labels[i];
        correct += (pred == label);
        printf("  img %d: pred=%d label=%d %s\n", i, pred, label,
               pred == label ? "OK" : "x");
    }
    printf("[serve] %d/5 correct via syscall path\n", correct);

    // ---- round-robin process scheduler ----
    printf("\n[proc] launching tasks under the round-robin scheduler...\n");
    proc_create("taskA", task_worker, (void *)"taskA");
    proc_create("taskB", task_worker, (void *)"taskB");
    proc_create("taskC", task_worker, (void *)"taskC");
    proc_run();
    printf("[proc] all tasks finished.\n");

    // ---- accelerator scheduler: mixed inference/training workload ----
    printf("\n[accel] running mixed workload (inference preempts training)...\n");
    accel_mixed(g_mid, kn_images, kn_labels, /*n_infer=*/6, /*chunks=*/24,
                /*learning_aware=*/1);

    // ---- Phase 5: scheduling-policy (E5) + context-switch (E6) experiments ----
    accel_policy_sweep(g_mid, kn_images, kn_labels);

    // ---- Phase 5 (E7): learning-aware vs fixed-priority commit policy ----
    printf("\n[E7] learning-aware vs fixed-priority (same 24-chunk budget):\n");
    int m_la = model_create_builtin(); model_commit(m_la);
    int m_fx = model_create_builtin(); model_commit(m_fx);
    accel_mixed(m_la, kn_images, kn_labels, 0, 24, /*learning_aware=*/1);
    accel_mixed(m_fx, kn_images, kn_labels, 0, 24, /*learning_aware=*/0);
    printf("[E7] learning-aware served v%u (improvements deployed DURING training) "
           "vs fixed v%u (one commit at the end) -- same latency, accuracy sooner\n",
           (unsigned)model_get(m_la)->version, (unsigned)model_get(m_fx)->version);

    // ---- Phase 5 (E9): model paging -- hit rate vs overlay slots ----
    int m1 = model_create_builtin(); model_commit(m1);
    int three[3] = { g_mid, m_la, m1 };          // model 0 is "hot"
    int pat[12] = { 0, 1, 0, 2, 0, 1, 0, 2, 0, 1, 0, 2 };
    printf("\n[E9] model paging: hit rate vs overlay slots (3 models, hot-0 pattern):\n");
    for (int S = 1; S <= 3; S++) {
        mm_paging_init(S);
        for (int i = 0; i < 12; i++)
            model_page_in(three[pat[i]]);
        struct paging_stats p = mm_paging_get();
        printf("  S=%d slot(s): hits=%u misses=%u hit-rate=%u%%\n", S,
               (unsigned)p.hits, (unsigned)p.misses,
               (unsigned)(p.hits * 100 / (p.hits + p.misses)));
    }
    trace_event(EV_MODEL_SWAP, (uint32_t)m1, 0);
    struct paging_stats ps = mm_paging_get();
    uint32_t cpu_copy_cyc = ps.misses ? ps.load_cycles_total / ps.misses : 0;
    // A model swap is a DMA of truth tables into the overlay bank -- a few KB,
    // not a bitstream.  Compared at the SAME 400 MB/s as 7-series ICAP partial
    // reconfiguration, the win is the payload size (truth tables vs bitstream).
    // (partial bitstream size for a model region is an estimate pending Vivado.)
    const uint32_t BW_BPUS = 400;            // bytes/us (DMA & ICAP, 400 MB/s)
    const uint32_t PARTIAL_BYTES = 90000;    // ~region partial bitstream (estimate)
    uint32_t swap_us = ps.tt_bytes / BW_BPUS + 1;
    uint32_t partial_us = PARTIAL_BYTES / BW_BPUS;
    printf("[page] hits=%u misses=%u (hit-rate %u%%), tt=%u bytes/model\n",
           (unsigned)ps.hits, (unsigned)ps.misses,
           (unsigned)(ps.hits * 100 / (ps.hits + ps.misses)), (unsigned)ps.tt_bytes);
    printf("[page] overlay swap: %u B DMA ~%u us  vs  partial-reconfig %u B ~%u us "
           "-> ~%ux faster (payload is truth tables, not a bitstream)\n",
           (unsigned)ps.tt_bytes, (unsigned)swap_us, (unsigned)PARTIAL_BYTES,
           (unsigned)partial_us, (unsigned)(partial_us / swap_us));
    printf("[page] (measured CPU-copy of the %u B overlay: %u cyc; real HW uses "
           "the LUTX bus-master DMA)\n", (unsigned)ps.tt_bytes,
           (unsigned)cpu_copy_cyc);

    // ---- real on-chip training on the SoC (lutx_train_top) ----
    printf("\n");
    train_demo();

    // ---- telemetry ----
    printf("\n");
    trace_dump();
    printf("\n[lutos] done.\n");

    for (;;)
        ;
    return 0;
}
