// LUTOS LUTX accelerator driver.
#ifndef LUTOS_LUTX_H
#define LUTOS_LUTX_H
#include <stdint.h>

// Run one blocking inference: LUTX reads the model at `desc` and the input batch
// at `in`, writes the predicted class(es) to `out`.  Returns busy-cycle count.
// Caches are flushed/invalidated around the DMA so the CPU and LUTX agree.
uint32_t lutx_infer(uint32_t desc, uint32_t in, uint32_t out);

// True if the LUTX CSR block is present in this SoC build.
int lutx_present(void);

#endif
