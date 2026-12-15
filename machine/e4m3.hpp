#pragma once
#include "seppia/weights.h"
#include <cuda_runtime_api.h>
#include <cstdint>
namespace seppia::ada89 {
void fp8_test(uint32_t* out,cudaStream_t stream);
bool fp8_gate(const weights::Dense& a,const weights::Dense& b,const void* x,void* y,int m,
              cudaStream_t stream,bool force_test=false);
bool fp8_output(const weights::Dense& w,const void* x,void* y,int m,cudaStream_t stream,
                bool force_test=false);
}
