#pragma once
#include "kernels/common/expert_types.h"
#include <cuda_runtime_api.h>
#include <cstdint>
namespace seppia::ada89 {
struct Status {
    const char* mode;
    const char* status;
    const char* sha;
    unsigned sites;
    unsigned up_layers;
    unsigned down_layers;
    unsigned up_executions;
    unsigned down_executions;
    unsigned shared_executions;
    unsigned auxiliary_executions;
    unsigned hc_executions;
    unsigned qsa_executions;
    unsigned iq_executions;
    unsigned gate_executions;
    unsigned paired_executions;
    unsigned output_executions;
    unsigned scan_executions;
    unsigned select_executions;
    unsigned attention_executions;
    unsigned tree_executions;
    unsigned route_executions;
    unsigned recurrent_executions;
    unsigned long long head_executions;
    unsigned long long head_candidates;
    unsigned head_mib;
    unsigned fold_executions;
};
void select(const char* mode);
void close() noexcept;
bool ready();
// This restricted output is safe only as input to unmodified argmax.
void disable_head() noexcept;
void allow_head(const void* data,const void* scales);
bool cache_head(const void* data,const void* scales,cudaStream_t stream);
void head(const int* q,const float2* ds,float* out,int m,cudaStream_t stream,bool bounds_only=false);
bool fold(const void* x,const void* gate,const float* rows,const float* columns,void* out,
          void* taps,int n,int stride,int slot,cudaStream_t stream);
Status stats();
void pack(kernels::Expert& expert,cudaStream_t stream,int count=256);
void validate(const void* packed,void* out,int rows,int cols,cudaStream_t stream);
bool up(const uint16_t* x,int m,const int32_t* idx,const kernels::Expert& expert,
        uint16_t* out,cudaStream_t stream);
bool down(const uint16_t* act,int m,const int32_t* idx,const float* weights,
          const kernels::Expert& expert,const float* conv,float* state,float* out,float* hist,
          uint16_t* scratch,uint32_t* counters,const uint8_t* tree,cudaStream_t stream);
void grid(unsigned up_y,unsigned down_y);
bool gate(const void* wg,const void* wu,const int32_t* q,const float2* ds,
          float* scratch,uint32_t* sync,uint16_t* out,int32_t* qo,float2* dso,
          int m,cudaStream_t stream,bool force_test=false);
bool s8tc(const void* tile,const int32_t* qs,const float2* ds,uint16_t* out,
          int rows,int cols,int m,cudaStream_t stream,bool force_test=false);
}
