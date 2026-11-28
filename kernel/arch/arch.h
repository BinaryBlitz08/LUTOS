// LUTOS arch layer: trap vector install, PMP setup, context switch.
#ifndef LUTOS_ARCH_H
#define LUTOS_ARCH_H
#include <stdint.h>

void arch_trap_init(void);                 // install mtvec = lutos_trap_vec
void pmp_setup(void);                      // configure PMP regions (isolation)
int  pmp_probe_blocked(void);              // 1 if PMP blocks the protected page

// cooperative context switch (defined in trap.S)
void proc_switch(uint32_t **old_sp, uint32_t *new_sp);

extern void lutos_trap_vec(void);

#endif
