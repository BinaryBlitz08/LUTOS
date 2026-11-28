/* Auto-generated from hw/lutx/csr_map.py — do not edit. */
#ifndef LUTX_CSR_H
#define LUTX_CSR_H

#ifndef LUTX_BASE
#define LUTX_BASE 0xf0000000UL
#endif
#define LUTX_REG(o) (*(volatile unsigned int *)(LUTX_BASE + (o)))

#define LUTX_CTRL         0x00
#define LUTX_STATUS       0x04
#define LUTX_IRQ_EN       0x08
#define LUTX_IRQ_STAT     0x0c
#define LUTX_MODEL_DESC   0x10
#define LUTX_IN_ADDR      0x14
#define LUTX_OUT_ADDR     0x18
#define LUTX_BATCH        0x1c
#define LUTX_LAYER_RANGE  0x20
#define LUTX_LR           0x24
#define LUTX_MOMENTUM     0x28
#define LUTX_ACTIVE_BANK  0x2c
#define LUTX_VERSION      0x30
#define LUTX_CTX_ADDR     0x34
#define LUTX_CTX_CMD      0x38
#define LUTX_CYCLES       0x3c
#define LUTX_STALLS       0x40

#define LUTX_CTRL_START  0x1
#define LUTX_CTRL_ABORT  0x2
#define LUTX_CTRL_MODE_SHIFT 4
#define LUTX_MODE_INFER    0
#define LUTX_MODE_FWD      1
#define LUTX_MODE_BACKWARD 2
#define LUTX_MODE_UPDATE   3
#define LUTX_STATUS_BUSY  0x1
#define LUTX_STATUS_DONE  0x2
#define LUTX_STATUS_ERROR 0x4
#define LUTX_IRQ_DONE  0x1
#define LUTX_IRQ_ERROR 0x2
#define LUTX_IRQ_CHUNK 0x4

#endif /* LUTX_CSR_H */

