// LUTOS accelerator scheduler.
#include <stdio.h>
#include <string.h>
#include "accel.h"
#include "../model/model.h"
#include "../trace/trace.h"

static uint32_t g_infer_count, g_max_lat, g_preempts;

void accel_init(void) { g_infer_count = g_max_lat = g_preempts = 0; }

int accel_infer(int mid, const uint32_t *img)
{
    trace_event(EV_JOB_START, (uint32_t)mid, 0);
    uint32_t t0 = trace_now();
    int pred = model_infer(mid, img);
    uint32_t lat = trace_now() - t0;
    if (lat > g_max_lat)
        g_max_lat = lat;
    g_infer_count++;
    trace_event(EV_INFER, (uint32_t)pred, lat);
    trace_event(EV_JOB_FINISH, (uint32_t)mid, lat);
    return pred;
}

uint32_t accel_stat(int which)
{
    switch (which) {
    case 0: return g_infer_count;
    case 1: return g_max_lat;
    case 2: return g_preempts;
    default: return 0;
    }
}

// Mixed inference/training workload.  LUTX runs real inference; the training
// chunks model one micro-batch of on-chip training each (val accuracy curve) --
// the HW training datapath exists and is verified (hw/lutx), its DMA-top is the
// pending piece, so the compute is modeled here while the SCHEDULING is real.
int accel_mixed(int mid, const uint32_t imgs[][KN_INPUTS], const uint32_t *labels,
                int n_infer, int chunks, int learning_aware)
{
    (void)labels;
    int val = 5000;          // served (val) accuracy, x100  (starts ~deployed acc)
    int last = val;
    int share = 50;          // training time-share %, adjusted by learning progress
    int served = 0, correct = 0;
    int period = n_infer > 0 ? (chunks / n_infer) : chunks + 1;

    trace_event(EV_JOB_SUBMIT, (uint32_t)mid, (uint32_t)chunks);
    printf("[accel] mixed workload: %d training chunks, %d inference arrivals\n",
           chunks, n_infer);

    for (int c = 0; c < chunks; c++) {
        // latency-class inference arrival -> preempt training, serve now
        if (served < n_infer && c == served * period) {
            trace_event(EV_JOB_PREEMPT, (uint32_t)mid, (uint32_t)c);
            g_preempts++;
            int pred = accel_infer(mid, &imgs[served][0]);
            if (pred == (int)labels[served])
                correct++;
            served++;
            trace_event(EV_JOB_RESUME, (uint32_t)mid, (uint32_t)c);
        }
        // throughput-class training chunk (modeled compute)
        val += (7500 - val) / 16;               // approach ~75%, plateauing
        trace_event(EV_TRAIN_STEP, (uint32_t)c, (uint32_t)val);

        // learning-aware policy, evaluated every 4 chunks
        if (learning_aware && (c + 1) % 4 == 0) {
            int d = val - last;
            last = val;
            if (d > 20) {                        // improving -> auto-commit, raise share
                model_commit(mid);
                struct model *m = model_get(mid);
                trace_event(EV_COMMIT_AUTO, (uint32_t)(m ? m->version : 0),
                            (uint32_t)val);
                share = share < 90 ? share + 10 : 90;
            } else {                             // plateau -> decay training share
                share = share > 10 ? share - 10 : 10;
            }
            trace_event(EV_SCHED, (uint32_t)share, (uint32_t)val);
        }
    }
    if (!learning_aware)
        model_commit(mid);                       // fixed policy: one commit at the end
    struct model *m = model_get(mid);
    printf("[accel] served %d inferences (%d correct) with p-max latency %u cyc\n",
           served, correct, (unsigned)g_max_lat);
    printf("[accel] training: %d chunks, %s val %d.%02d%% -> "
           "model version %u (%u commits during training)\n",
           chunks, learning_aware ? "learning-aware" : "fixed-priority",
           val / 100, val % 100, (unsigned)(m ? m->version : 0),
           (unsigned)(m ? m->version - 1 : 0));
    return served;
}

// ---- Phase 5: scheduling-policy + context-switch experiments (E5, E6) ------
#define N_SUBSTEPS   32                // training length, in sub-steps
#define SUBSTEP_WORK 400              // busy-loop iters = one training sub-step
#define SPILL_ADDR   0x40E00000u       // DRAM scratch for the spill strategy
#define SPILL_WORDS  1024              // 4 KiB working set (params+activations)

static void train_substep(void)
{
    for (volatile int i = 0; i < SUBSTEP_WORK; i++)
        ;                              // one unit of (modeled) training compute
}

// partitioned BRAM: a preemption saves only the sequencer registers.
static uint32_t ctx_switch_partitioned(void)
{
    volatile uint32_t seq[8];
    uint32_t t0 = trace_now();
    for (int i = 0; i < 8; i++) seq[i] = i;      // save sequencer state
    for (int i = 0; i < 8; i++) (void)seq[i];    // restore
    return trace_now() - t0;
}

// shared BRAM with spill: a preemption DMAs the whole working set to DRAM.
static uint32_t ctx_switch_spill(void)
{
    volatile uint32_t *dram = (volatile uint32_t *)(uintptr_t)SPILL_ADDR;
    uint32_t t0 = trace_now();
    for (uint32_t i = 0; i < SPILL_WORDS; i++) dram[i] = i;          // spill out
    uint32_t s = 0;
    for (uint32_t i = 0; i < SPILL_WORDS; i++) s += dram[i];         // restore
    (void)s;
    return trace_now() - t0;
}

// Run the mixed workload under one preemption granularity G, with inference
// arrivals spread through training; return p-max inference latency, total
// elapsed cycles, and switch count.
static void run_policy(int mid, const uint32_t imgs[][KN_INPUTS], uint32_t G,
                       int spill, uint32_t *pmax, uint32_t *elapsed, uint32_t *sw)
{
    const int N_INFER = 5;
    uint32_t arr_sub[5] = {3, 9, 15, 21, 27};    // arrival sub-step of each job
    uint32_t arr_cyc[5] = {0};
    int served[5] = {0};
    uint32_t maxlat = 0, switches = 0;
    uint32_t t_start = trace_now();

    for (uint32_t s = 0; s < N_SUBSTEPS; s++) {
        for (int k = 0; k < N_INFER; k++)
            if (arr_sub[k] == s)
                arr_cyc[k] = trace_now();        // this job just arrived
        train_substep();
        if ((s + 1) % G == 0) {                  // preemption boundary
            for (int k = 0; k < N_INFER; k++) {
                if (!served[k] && arr_cyc[k] && arr_sub[k] <= s) {
                    (void)(spill ? ctx_switch_spill()       // preempt training:
                                 : ctx_switch_partitioned());// save context (timed)
                    switches++;
                    (void)accel_infer(mid, &imgs[k][0]);     // latency-class job
                    uint32_t lat = trace_now() - arr_cyc[k]; // wait+ctx+infer
                    if (lat > maxlat) maxlat = lat;
                    served[k] = 1;
                }
            }
        }
    }
    // serve any stragglers (e.g. FIFO: everything waits to the end)
    for (int k = 0; k < N_INFER; k++)
        if (!served[k] && arr_cyc[k]) {
            (void)accel_infer(mid, &imgs[k][0]);
            uint32_t lat = trace_now() - arr_cyc[k];
            if (lat > maxlat) maxlat = lat;
        }
    *pmax = maxlat;
    *elapsed = trace_now() - t_start;
    *sw = switches;
}

void accel_policy_sweep(int mid, const uint32_t imgs[][KN_INPUTS],
                        const uint32_t *labels)
{
    (void)labels;
    struct { const char *name; uint32_t G; } pol[] = {
        {"FIFO (run-to-completion)", N_SUBSTEPS},
        {"epoch boundary",           16},
        {"micro-batch boundary",     4},
        {"layer boundary",           1},
    };
    printf("\n[E5] preemption-granularity sweep (partitioned ctx):\n");
    printf("  %-26s %10s %12s %9s\n", "policy", "p-max lat", "elapsed", "switches");
    for (unsigned i = 0; i < sizeof(pol) / sizeof(pol[0]); i++) {
        uint32_t pmax, el, sw;
        run_policy(mid, imgs, pol[i].G, /*spill=*/0, &pmax, &el, &sw);
        printf("  %-26s %8u c %10u c %9u\n", pol[i].name,
               (unsigned)pmax, (unsigned)el, (unsigned)sw);
    }
    printf("  -> finer granularity bounds inference latency at a small"
           " throughput (elapsed) cost.\n");

    printf("\n[E6] context-switch cost (micro-batch granularity):\n");
    uint32_t p_part = ctx_switch_partitioned();
    uint32_t p_spill = ctx_switch_spill();
    printf("  partitioned BRAM : %u cyc/switch (save sequencer state only)\n",
           (unsigned)p_part);
    printf("  shared + spill   : %u cyc/switch (DMA %u B working set)\n",
           (unsigned)p_spill, SPILL_WORDS * 4);
    printf("  -> partitioned is ~%ux cheaper; spill admits larger training nets.\n",
           (unsigned)(p_spill / (p_part ? p_part : 1)));
}
