// LUTOS LUTX accelerator driver: program the CSRs, launch, poll, and keep the
// CPU caches coherent with LUTX's DMA to DRAM.
#include <generated/csr.h>
#include <system.h>
#include "lutx.h"

int lutx_present(void)
{
#ifdef CSR_LUTX_BASE
    return 1;
#else
    return 0;
#endif
}

#ifdef CSR_LUTX_BASE
uint32_t lutx_infer(uint32_t desc, uint32_t in, uint32_t out)
{
    // make the model/input the CPU just wrote visible to LUTX's DMA
    flush_cpu_dcache();
#ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#endif
    lutx_model_desc_write(desc);
    lutx_in_addr_write(in);
    lutx_out_addr_write(out);
    lutx_start_write(1);
    while (!lutx_done_read())
        ;
    // invalidate so the CPU sees LUTX's DMA writes (prediction) from DRAM
    flush_cpu_dcache();
#ifdef CONFIG_L2_SIZE
    flush_l2_cache();
#endif
    return 0;
}
#else
uint32_t lutx_infer(uint32_t desc, uint32_t in, uint32_t out)
{
    (void)desc; (void)in; (void)out;
    return 0;  // no LUTX in this build
}
#endif
