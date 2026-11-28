// LUTOS model manager: lay a model into DRAM in the LUTX descriptor format,
// track it as a versioned kernel object, and serve inference through the driver.
#include <stdint.h>
#include <string.h>
#include "model.h"
#include "model_data.h"
#include "../drivers/lutx.h"

#define MAX_MODELS 8
// DRAM scratch arena for model + buffers: 8 MiB into main_ram, well past the
// firmware image.  .bss is only 8 KiB of sram, so the arena cannot be a static
// array -- it is raw DRAM that LUTX DMAs against.
#define ARENA_ADDR  (0x40000000UL + 0x00800000UL)

static uint32_t arena_top;            // byte offset into the arena
static struct model models[MAX_MODELS];
static int nmodels;

static uint32_t alloc_words(uint32_t n)
{
    uint32_t addr = ARENA_ADDR + arena_top;
    arena_top += n * 4;
    return addr;                      // DRAM byte address
}
static inline volatile uint32_t *p(uint32_t addr)
{
    return (volatile uint32_t *)(uintptr_t)addr;
}

void mm_init(void)
{
    arena_top = 0;
    nmodels = 0;
    memset(models, 0, sizeof(models));
}

int model_create_builtin(void)
{
    if (nmodels >= MAX_MODELS)
        return -1;
    struct model *m = &models[nmodels];
    m->id = nmodels;
    m->state = M_CREATED;
    m->version = 0;
    m->num_inputs = KN_INPUTS;
    m->num_classes = KN_CLASSES;
    m->infer_count = 0;

    // descriptor: [num_layers, num_inputs, num_classes, group_size] + per-layer
    // [width, conn_addr, tt_addr]
    uint32_t desc = alloc_words(4 + 3 * KN_LAYERS);
    uint32_t conn_addr[KN_LAYERS], tt_addr[KN_LAYERS];
    for (int li = 0; li < KN_LAYERS; li++) {
        uint32_t w = kn_width[li];
        conn_addr[li] = alloc_words(w);
        for (uint32_t k = 0; k < w; k++)
            p(conn_addr[li])[k] = kn_conn[kn_conn_off[li] + k];
        tt_addr[li] = alloc_words(w);
        for (uint32_t k = 0; k < w; k++)
            p(tt_addr[li])[k] = kn_tt[kn_tt_off[li] + k];
    }
    p(desc)[0] = KN_LAYERS;
    p(desc)[1] = KN_INPUTS;
    p(desc)[2] = KN_CLASSES;
    p(desc)[3] = KN_GROUP;
    for (int li = 0; li < KN_LAYERS; li++) {
        p(desc)[4 + 3 * li + 0] = kn_width[li];
        p(desc)[4 + 3 * li + 1] = conn_addr[li];
        p(desc)[4 + 3 * li + 2] = tt_addr[li];
    }
    m->desc = desc;
    m->in_buf = alloc_words(KN_INPUTS);
    m->out_buf = alloc_words(4);
    m->state = M_TRAINED;
    nmodels++;
    return m->id;
}

int model_commit(int mid)
{
    struct model *m = model_get(mid);
    if (!m)
        return -1;
    m->state = M_DEPLOYED;
    m->version++;
    return 0;
}

struct model *model_get(int mid)
{
    if (mid < 0 || mid >= nmodels)
        return 0;
    return &models[mid];
}

// ---- Phase 5: model paging ------------------------------------------------
// The overlay holds S model slots.  A model whose truth tables are not resident
// is a slot miss: evict the LRU model and DMA its tables into the overlay.  This
// is reconfiguration at memory speed (a few KB of truth tables) vs a bitstream.
#define MAX_SLOTS 4
#define OVERLAY_ADDR 0x40D00000u          // on-overlay residency region in DRAM

static int slot_mid[MAX_SLOTS];
static uint32_t slot_lru[MAX_SLOTS];
static int n_slots;
static uint32_t lru_clock;
static struct paging_stats pg;

extern uint32_t trace_now(void);           // from trace/ (LiteX timer cycles)

uint32_t model_tt_bytes(int mid)
{
    struct model *m = model_get(mid);
    if (!m)
        return 0;
    // descriptor: word[0]=num_layers; per-layer record word[0]=width.
    volatile uint32_t *d = p(m->desc);
    uint32_t nl = d[0], bytes = 0;
    for (uint32_t li = 0; li < nl; li++)
        bytes += d[4 + 3 * li] * 4;          // one tt word per neuron
    return bytes;
}

void mm_paging_init(int slots)
{
    n_slots = slots < MAX_SLOTS ? slots : MAX_SLOTS;
    lru_clock = 0;
    for (int i = 0; i < MAX_SLOTS; i++) {
        slot_mid[i] = -1;
        slot_lru[i] = 0;
    }
    pg.hits = pg.misses = pg.load_cycles_total = pg.tt_bytes = 0;
}

int model_page_in(int mid)
{
    for (int i = 0; i < n_slots; i++)
        if (slot_mid[i] == mid) {           // resident -> hit
            slot_lru[i] = ++lru_clock;
            pg.hits++;
            return 1;
        }
    // miss: pick the LRU slot (or a free one)
    int victim = 0;
    for (int i = 1; i < n_slots; i++)
        if (slot_mid[i] == -1 || slot_lru[i] < slot_lru[victim])
            victim = i;
    // DMA the model's truth tables into the overlay (memory-speed swap), timed
    struct model *m = model_get(mid);
    uint32_t bytes = model_tt_bytes(mid), words = bytes / 4;
    volatile uint32_t *d = p(m->desc);
    uint32_t t0 = trace_now();
    volatile uint32_t *dst = p(OVERLAY_ADDR);
    uint32_t w = 0, nl = d[0];
    for (uint32_t li = 0; li < nl; li++) {
        volatile uint32_t *tt = p(d[4 + 3 * li + 2]);   // tt_addr
        uint32_t width = d[4 + 3 * li];
        for (uint32_t k = 0; k < width; k++)
            dst[w++] = tt[k];
    }
    (void)words;
    uint32_t cyc = trace_now() - t0;
    slot_mid[victim] = mid;
    slot_lru[victim] = ++lru_clock;
    pg.misses++;
    pg.load_cycles_total += cyc;
    pg.tt_bytes = bytes;
    return 0;
}

struct paging_stats mm_paging_get(void) { return pg; }

int model_infer(int mid, const uint32_t *image)
{
    struct model *m = model_get(mid);
    if (!m || m->state != M_DEPLOYED)
        return -1;
    volatile uint32_t *in = (volatile uint32_t *)(uintptr_t)m->in_buf;
    for (uint32_t k = 0; k < m->num_inputs; k++)
        in[k] = image[k];
    lutx_infer(m->desc, m->in_buf, m->out_buf);
    m->infer_count++;
    return (int)(*(volatile uint32_t *)(uintptr_t)m->out_buf);
}
