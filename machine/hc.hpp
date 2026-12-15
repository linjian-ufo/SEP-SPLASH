#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstddef>
namespace seppia::ada89 {
// Fixed-shape Q8_0 HC path. Restrict to 114-SM devices to match the
// measured 8-way reduction order.
bool hc_reduce(const void* tile,const int32_t* q,const float2* ds,float* partial,unsigned* sync,
               uint16_t* out,float* tail,int32_t* qo,float2* dso,int rows,int m,cudaStream_t stream,bool force=false);
}
