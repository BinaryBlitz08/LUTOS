// LUTOS syscall interface (invoked from tasks via ecall).
#ifndef LUTOS_SYSCALL_H
#define LUTOS_SYSCALL_H
#include <stdint.h>

enum {
    SYS_YIELD        = 1,
    SYS_INFER        = 2,   // a0=mid, a1=image* -> predicted class
    SYS_TRAIN_SUBMIT = 3,   // a0=mid -> job id
    SYS_MODEL_COMMIT = 4,   // a0=mid -> version
    SYS_TRACE        = 5,   // a0=ev, a1=arg
    SYS_ACC_STATS    = 6,   // a0=which -> counter
};

// kernel-side dispatch (called from the trap handler)
uint32_t syscall_dispatch(uint32_t num, uint32_t a0, uint32_t a1, uint32_t a2);

// user-side wrappers: trap into the kernel via ecall (a7=num, a0..a2=args)
static inline uint32_t _ecall(uint32_t num, uint32_t a0, uint32_t a1, uint32_t a2)
{
    register uint32_t rnum __asm__("a7") = num;
    register uint32_t r0  __asm__("a0") = a0;
    register uint32_t r1  __asm__("a1") = a1;
    register uint32_t r2  __asm__("a2") = a2;
    __asm__ volatile ("ecall"
                      : "+r"(r0)
                      : "r"(rnum), "r"(r1), "r"(r2)
                      : "memory");
    return r0;
}

static inline void     sys_yield(void)        { _ecall(SYS_YIELD, 0, 0, 0); }
static inline int      sys_infer(int mid, const uint32_t *img)
    { return (int)_ecall(SYS_INFER, (uint32_t)mid, (uint32_t)(uintptr_t)img, 0); }
static inline int      sys_train_submit(int mid)
    { return (int)_ecall(SYS_TRAIN_SUBMIT, (uint32_t)mid, 0, 0); }
static inline uint32_t sys_model_commit(int mid)
    { return _ecall(SYS_MODEL_COMMIT, (uint32_t)mid, 0, 0); }
static inline void     sys_trace(uint32_t ev, uint32_t arg)
    { _ecall(SYS_TRACE, ev, arg, 0); }

#endif
