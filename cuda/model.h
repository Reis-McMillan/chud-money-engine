// C interface to the order model's CUDA graphs. See model.cu.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int channels;    // per-event inputs
    int globals;     // per-book inputs
    int context;     // events per book state
    int width;       // encoder width
    int layers;
    int heads;
    int head_width;
    int features;    // per-order inputs
    int outputs;     // per-order outputs: fill logits, then values
    int max_orders;  // orders scored per run
} CmeConfig;

enum { CME_FULL = 0, CME_HEAD = 1 };

typedef struct CmeModel CmeModel;

// `weights`: every parameter concatenated in the order model.cu reads them. NULL on failure, with `err` filled.
CmeModel* cme_create(const CmeConfig* config, const float* weights, size_t n_weights, char* err, size_t err_len);
void cme_destroy(CmeModel* m);

// Pinned host buffers, valid for the model's life. Write the inputs, run a graph, read the outputs.
float* cme_events(CmeModel* m);       // channels x context
float* cme_glob(CmeModel* m);         // globals
float* cme_orders(CmeModel* m);       // max_orders x features
const float* cme_out(CmeModel* m);    // max_orders x outputs
const float* cme_z(CmeModel* m);      // head_width: the encoded book (CME_FULL only)

// Launch a graph and wait for it. 0 on success, else a CUDA error code for cme_error.
int cme_run(CmeModel* m, int graph);
void cme_profile(CmeModel* m, int runs);
const char* cme_error(int code);

#ifdef __cplusplus
}
#endif
