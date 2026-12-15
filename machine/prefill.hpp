#pragma once
#include "kernels/moe/moe.h"
namespace seppia::ada89 {
bool prefill(bool up,const kernels::Expert& e,const uint16_t* x,uint16_t* out,
             int tokens,const kernels::moe::RouteWork& work,cudaStream_t stream);
}
