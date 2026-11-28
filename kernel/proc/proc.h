// LUTOS process manager: cooperative round-robin kernel tasks.
#ifndef LUTOS_PROC_H
#define LUTOS_PROC_H
#include <stdint.h>

void proc_init(void);                               // task 0 = the running kmain
int  proc_create(const char *name, void (*fn)(void *), void *arg);
void proc_yield(void);                              // round-robin to the next task
void proc_run(void);                                // run tasks until all exit
const char *proc_current_name(void);

#endif
