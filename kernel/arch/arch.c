// LUTOS arch layer: RISC-V trap/CSR setup and PMP configuration.
#include <stdio.h>
#include <stdint.h>
#include "arch.h"
#include "../sys/syscall.h"

static inline uint32_t csr_mcause(void)
{ uint32_t x; __asm__ volatile("csrr %0, mcause" : "=r"(x)); return x; }
static inline uint32_t csr_mepc(void)
{ uint32_t x; __asm__ volatile("csrr %0, mepc" : "=r"(x)); return x; }
static inline void csr_set_mepc(uint32_t x)
{ __asm__ volatile("csrw mepc, %0" :: "r"(x)); }

volatile int g_pmp_probing;      // set around a deliberate PMP-protected access
volatile int g_pmp_fault;        // set by the handler when that access faults

// C trap handler, called from lutos_trap_vec with a pointer to the 32-word GPR
// frame (frame[i] == xi).  Handles ecall (syscalls) and recovers a probed PMP
// access fault; reports anything else.
void lutos_trap_c(uint32_t *frame)
{
    uint32_t mc = csr_mcause();
    if (!(mc & 0x80000000u)) {
        uint32_t ec = mc & 0xff;
        if (ec == 11 || ec == 8) {                 // ecall from M- or U-mode
            frame[10] = syscall_dispatch(frame[17], frame[10], frame[11],
                                         frame[12]);         // a0 = ret
            csr_set_mepc(csr_mepc() + 4);           // step past the ecall
            return;
        }
        // access faults: instr(1), load(5), store(7) -- recover if probing PMP
        if ((ec == 1 || ec == 5 || ec == 7) && g_pmp_probing) {
            g_pmp_fault = 1;
            csr_set_mepc(csr_mepc() + 4);           // skip the faulting insn
            return;
        }
        printf("[trap] exception mcause=%u mepc=0x%08x (halting)\n",
               (unsigned)(mc & 0xff), (unsigned)csr_mepc());
        for (;;)
            ;
    }
    // (machine timer/external interrupts would be dispatched here)
}

void arch_trap_init(void)
{
    __asm__ volatile("csrw mtvec, %0" :: "r"((uintptr_t)lutos_trap_vec));
}

#define PMP_PROTECTED 0x40B00000u        // a 256-byte "secret" page, access-denied

// Configure PMP (needs a PMP-enabled core, e.g. --cpu-variant secure): region 0
// is a LOCKED, no-permission NAPOT region over PMP_PROTECTED, so even M-mode
// faults on it -- a concrete isolation demonstration.  Other memory has no
// matching region and stays accessible.
void pmp_setup(void)
{
    // NAPOT encoding of (base, 256): pmpaddr = (base | (256/2 - 1)) >> 2
    uint32_t napot = (PMP_PROTECTED | 0x7Fu) >> 2;
    __asm__ volatile("csrw pmpaddr0, %0" :: "r"(napot));
    // pmpcfg0.byte0 = L(0x80) | A=NAPOT(0x18) | no R/W/X  -> deny + locked
    uint32_t cfg = 0x80u | 0x18u;
    __asm__ volatile("csrw pmpcfg0, %0" :: "r"(cfg));
    uint32_t rb;
    __asm__ volatile("csrr %0, pmpcfg0" : "=r"(rb));
    printf("[pmp] locked deny region @0x%08x, pmpcfg0=0x%08x %s\n",
           (unsigned)PMP_PROTECTED, (unsigned)rb,
           (rb & 0xff) ? "(PMP active)" : "(not enforced by this core)");
}

// Probe the protected page: a load that PMP must block.  Returns 1 if PMP
// faulted (blocked), 0 if the access went through (PMP not enforced).
int pmp_probe_blocked(void)
{
    extern volatile int g_pmp_probing, g_pmp_fault;
    g_pmp_fault = 0;
    g_pmp_probing = 1;
    volatile uint32_t v = *(volatile uint32_t *)(uintptr_t)PMP_PROTECTED;
    (void)v;
    g_pmp_probing = 0;
    return g_pmp_fault;
}
