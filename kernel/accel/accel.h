// LUTOS accelerator scheduler: arbitrates LUTX between latency-class inference
// jobs and throughput-class training jobs, with chunk-granular preemption and a
// learning-aware policy.
#ifndef LUTOS_ACCEL_H
#define LUTOS_ACCEL_H
#include <stdint.h>
#include "../model/model_data.h"

void accel_init(void);

// Latency-class inference job: runs on LUTX immediately (highest priority).
int  accel_infer(int mid, const uint32_t *img);

// A throughput-class training job that yields LUTX to inference at each chunk
// boundary (preemption) and applies the learning-aware commit policy.  Inference
// requests "arrive" spread across the chunks.  Returns served-inference count.
int  accel_mixed(int mid, const uint32_t imgs[][KN_INPUTS], const uint32_t *labels,
                 int n_infer, int chunks, int learning_aware);

uint32_t accel_stat(int which);   // 0=infer count,1=max infer latency,2=preemptions

// Phase 5 scheduling experiments, measured with the LiteX timer:
//  E5 — sweep preemption granularity (FIFO / epoch / micro-batch / layer) and
//       report inference p-max latency vs training throughput.
//  E6 — context-switch cost: partitioned (save sequencer state) vs spill
//       (DMA the working set to DRAM).
void accel_policy_sweep(int mid, const uint32_t imgs[][KN_INPUTS],
                        const uint32_t *labels);

#endif
