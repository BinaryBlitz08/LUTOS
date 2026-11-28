// LUTOS process manager: cooperative round-robin over kernel tasks, each with
// its own DRAM stack and a context switched by proc_switch (arch/trap.S).
#include <stdint.h>
#include "proc.h"
#include "../arch/arch.h"

#define MAXT       8
#define STACK_BASE 0x40C00000u      // task stacks in DRAM (sram is only 8 KiB)
#define STACK_SZ   0x4000u          // 16 KiB per task
#define CTX_WORDS  14               // ra + s0..s11 (matches proc_switch)

enum { T_FREE, T_READY, T_RUNNING, T_DEAD };

struct task {
    uint32_t    *sp;
    int          state;
    void       (*fn)(void *);
    void        *arg;
    const char  *name;
};

static struct task tasks[MAXT];
static int ntasks, cur;

static void trampoline(void)
{
    struct task *t = &tasks[cur];
    t->fn(t->arg);
    t->state = T_DEAD;
    proc_yield();                   // never returns
    for (;;)
        ;
}

void proc_init(void)
{
    for (int i = 0; i < MAXT; i++)
        tasks[i].state = T_FREE;
    tasks[0].state = T_RUNNING;     // the running kmain context
    tasks[0].name = "kmain";
    ntasks = 1;
    cur = 0;
}

int proc_create(const char *name, void (*fn)(void *), void *arg)
{
    if (ntasks >= MAXT)
        return -1;
    int id = ntasks++;
    struct task *t = &tasks[id];
    uint32_t *top = (uint32_t *)(uintptr_t)(STACK_BASE + (id + 1) * STACK_SZ);
    uint32_t *sp = top - CTX_WORDS;
    sp[0] = (uint32_t)(uintptr_t)trampoline;   // ra -> trampoline on first entry
    for (int i = 1; i < CTX_WORDS; i++)
        sp[i] = 0;                             // s0..s11
    t->sp = sp;
    t->fn = fn;
    t->arg = arg;
    t->name = name;
    t->state = T_READY;
    return id;
}

static int pick_next(void)
{
    for (int k = 1; k <= ntasks; k++) {
        int i = (cur + k) % ntasks;
        if (tasks[i].state == T_READY)
            return i;
    }
    return -1;
}

void proc_yield(void)
{
    int prev = cur;
    if (tasks[prev].state == T_RUNNING)
        tasks[prev].state = T_READY;
    int next = pick_next();
    if (next < 0) {                 // nobody else ready
        if (tasks[prev].state == T_READY)
            tasks[prev].state = T_RUNNING;
        return;
    }
    tasks[next].state = T_RUNNING;
    cur = next;
    proc_switch(&tasks[prev].sp, tasks[next].sp);
}

void proc_run(void)
{
    while (pick_next() >= 0)
        proc_yield();               // returns here each time a task yields to us
}

const char *proc_current_name(void) { return tasks[cur].name; }
