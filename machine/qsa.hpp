#pragma once
#include "kernels/attn/gqa_qsa.h"
#include <cuda_runtime_api.h>
namespace seppia::ada89 {
// Device counter owned by the module, valid until close().
unsigned* selector_count() noexcept;
unsigned* tree_count() noexcept;
bool score(const kernels::attn::QsaIndexSelect& input,int blocks,float* scores,
           uint32_t* done,cudaStream_t stream,bool force_test=false);
}
