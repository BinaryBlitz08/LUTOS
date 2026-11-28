// LUTOS LUTX training driver: program the CSRs, launch, poll, keep caches
// coherent with LUTX's DMA to DRAM.
#include <generated/csr.h>
#include <system.h>
#include "lutx_train.h"

int lutx_train_present(void)
{
#ifdef CSR_LUTXT_BASE
    return 1;
#else
    return 0;
#endif
}

#ifdef CSR_LUTXT_BASE
void lutx_train_layer(uint32_t desc)
{
    flush_cpu_dcache();
#ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#endif
    lutxt_desc_addr_write(desc);
    lutxt_start_write(1);
    while (!lutxt_done_read())
        ;
    flush_cpu_dcache();                 // see LUTX's DMA writes (new w/m, gprev)
#ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#endif
}
#else
void lutx_train_layer(uint32_t desc) { (void)desc; }
#endif
