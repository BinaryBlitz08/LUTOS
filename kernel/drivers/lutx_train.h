// LUTOS LUTX training driver.
#ifndef LUTOS_LUTX_TRAIN_H
#define LUTOS_LUTX_TRAIN_H
#include <stdint.h>

// Run one on-chip training step for a layer described at `desc` (backward + SGD
// update); blocks until done.  Caches are flushed/invalidated around the DMA.
void lutx_train_layer(uint32_t desc);
int  lutx_train_present(void);

#endif
