#pragma once
#include <cuda_runtime_api.h>
namespace sm89_screen {
// Candidate filtering for a split Q8_0 head. Valid exclusively for raw
// argmax. A discarded word can *never* attain the selected BF16 score.
constexpr int V=248320,K=2048,B=K/32,G=V/16;
static_assert(V%256==0);
using U64=unsigned long long;
struct alignas(128) Sketch {
    uint2 hi[G*B][32];
    unsigned short wt[G*B][16];
    unsigned corrupt;
};
struct alignas(128) Bounds {
    U64 seeds[8][32];
    unsigned cutoff[8];
    unsigned count;
    unsigned bad;
    int2 bias[8][64];
    int idx[V];
};

struct alignas(128) Storage {
    Sketch sketch;
    Bounds work;
    U64 calls;
    U64 kept;
};
} // namespace sm89_screen
