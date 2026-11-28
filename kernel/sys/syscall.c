// LUTOS syscall dispatch (called from the trap handler on ecall).
#include "syscall.h"
#include "../proc/proc.h"
#include "../accel/accel.h"
#include "../model/model.h"
#include "../trace/trace.h"

uint32_t syscall_dispatch(uint32_t num, uint32_t a0, uint32_t a1, uint32_t a2)
{
    (void)a2;
    switch (num) {
    case SYS_YIELD:
        proc_yield();
        return 0;
    case SYS_INFER:
        return (uint32_t)accel_infer((int)a0, (const uint32_t *)(uintptr_t)a1);
    case SYS_TRAIN_SUBMIT:
        trace_event(EV_JOB_SUBMIT, a0, 0);
        return 0;
    case SYS_MODEL_COMMIT: {
        model_commit((int)a0);
        struct model *m = model_get((int)a0);
        return m ? m->version : 0;
    }
    case SYS_TRACE:
        trace_event((enum trace_ev)a0, a1, 0);
        return 0;
    case SYS_ACC_STATS:
        return accel_stat((int)a0);
    default:
        return (uint32_t)-1;
    }
}
