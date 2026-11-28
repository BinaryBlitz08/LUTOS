// LUTOS model manager: neural models as first-class, versioned kernel objects.
#ifndef LUTOS_MODEL_H
#define LUTOS_MODEL_H
#include <stdint.h>

enum mstate { M_CREATED, M_TRAINING, M_PAUSED, M_TRAINED, M_DEPLOYED, M_RETIRED };

struct model {
    int          id;
    enum mstate  state;
    uint32_t     version;
    uint32_t     desc;        // DRAM address of the LUTX descriptor
    uint32_t     in_buf;      // DRAM input batch buffer
    uint32_t     out_buf;     // DRAM output buffer
    uint32_t     num_inputs;
    uint32_t     num_classes;
    uint32_t     infer_count;
};

void          mm_init(void);                 // reset the DRAM arena + model table
int           model_create_builtin(void);    // build the embedded model, return id
int           model_commit(int mid);         // -> DEPLOYED, bump version
struct model *model_get(int mid);

// Classify one image (array of KN_INPUTS 0/1 words); returns predicted class.
int           model_infer(int mid, const uint32_t *image);

// ---- Phase 5: model paging (overlay slots + LRU) ----
struct paging_stats {
    uint32_t hits, misses, load_cycles_total, tt_bytes;
};
void                 mm_paging_init(int n_slots);  // S overlay slots (2..4)
int                  model_page_in(int mid);       // 1=hit, 0=miss (DMA-loaded)
uint32_t             model_tt_bytes(int mid);       // truth-table bytes of a model
struct paging_stats  mm_paging_get(void);

#endif
