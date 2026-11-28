// LUTOS telemetry trace buffer.
#include <stdio.h>
#include <generated/csr.h>
#include "trace.h"

#define TRACE_CAP 256

struct trace_rec { uint32_t ts; uint8_t ev; uint32_t a, b; };
static struct trace_rec buf[TRACE_CAP];
static uint32_t head;

static const char *ev_name[] = {
    "BOOT", "MODEL_CREATE", "MODEL_COMMIT", "JOB_SUBMIT", "JOB_START",
    "JOB_PREEMPT", "JOB_RESUME", "JOB_FINISH", "MODEL_SWAP", "INFER",
    "TRAIN_STEP", "SCHED", "COMMIT_AUTO",
};

// Real cycle counter via the LiteX timer0 (the VexRiscv cycle CSR reads 0 in
// this sim variant).  timer0 is a free-running down-counter from 0xFFFFFFFF.
uint32_t trace_now(void)
{
#ifdef CSR_TIMER0_BASE
    timer0_update_value_write(1);
    return 0xFFFFFFFFu - timer0_value_read();
#else
    return 0;
#endif
}

void trace_init(void)
{
    head = 0;
#ifdef CSR_TIMER0_BASE
    timer0_en_write(0);
    timer0_reload_write(0xFFFFFFFFu);
    timer0_load_write(0xFFFFFFFFu);
    timer0_en_write(1);                 // free-running
#endif
}

void trace_event(enum trace_ev ev, uint32_t a, uint32_t b)
{
    struct trace_rec *r = &buf[head % TRACE_CAP];
    r->ts = trace_now();
    r->ev = (uint8_t)ev;
    r->a = a;
    r->b = b;
    head++;
}

void trace_dump(void)
{
    uint32_t n = head < TRACE_CAP ? head : TRACE_CAP;
    printf("[trace] %u events:\n", (unsigned)head);
    for (uint32_t i = 0; i < n; i++) {
        struct trace_rec *r = &buf[i];
        printf("  t=%-10u %-12s a=%u b=%u\n",
               (unsigned)r->ts, ev_name[r->ev], (unsigned)r->a, (unsigned)r->b);
    }
}
