// Splash Windows. Runtime data exchanged with src/budget.rs via a synchronous C ABI.
#pragma once
#include <cstdint>
namespace seppia {
struct SplashFit {
    float theta[8]{};
    int32_t rows = 8;
    int32_t enabled = 0;
    int32_t min_current = 0; // zero selects lagged row prediction
    float floor = 0.0f;
    float prices[4]{};
};
struct SplashScores {
    float probability[8];
    float cap[8];
    float chance[8];
};
struct SplashRound {
    int32_t rows;
    int32_t emitted;
    int32_t sample;
    int32_t parent[8];
    int32_t tokens[8];
    int32_t choices[8];
    SplashScores scores;
    double milliseconds;
};
using SplashObserve = void (*)(void*, const SplashRound*, SplashFit*);
struct SplashBudget {
    SplashObserve observe = nullptr;
    void* opaque = nullptr;
    SplashFit fit;
};
#ifndef __CUDACC__
inline thread_local SplashBudget splash_budget{};
#endif
}

