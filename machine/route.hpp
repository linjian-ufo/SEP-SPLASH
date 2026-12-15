#pragma once
#include <cuda_runtime_api.h>
#include "kernels/dense/dense.h"
namespace seppia::ada89 {
bool route(const kernels::dense::Router&,cudaStream_t,bool force_test=false);
}

