#pragma once
#include "kernels/attn/gqa_qsa.h"
#include <cuda_runtime_api.h>
namespace seppia::ada89 {
bool attention(const kernels::attn::GqaPrefill& input,int dense,int hs,int rs,
               float scale_log2e,cudaStream_t stream);
}
