// LUTOS telemetry: a ring buffer of timestamped kernel events, dumped over UART
// for the evaluation scripts (job submit/start/preempt/resume/finish/swap).
#ifndef LUTOS_TRACE_H
#define LUTOS_TRACE_H
#include <stdint.h>

enum trace_ev {
    EV_BOOT, EV_MODEL_CREATE, EV_MODEL_COMMIT,
    EV_JOB_SUBMIT, EV_JOB_START, EV_JOB_PREEMPT, EV_JOB_RESUME,
    EV_JOB_FINISH, EV_MODEL_SWAP, EV_INFER, EV_TRAIN_STEP,
    EV_SCHED, EV_COMMIT_AUTO,
};

void     trace_init(void);
void     trace_event(enum trace_ev ev, uint32_t a, uint32_t b);
void     trace_dump(void);           // print the whole buffer over UART
uint32_t trace_now(void);            // CPU cycle timestamp

#endif
