#pragma once
namespace seppia::models::qwen4 {
struct SplashPolicy {
    bool mapped_ple = true;
    bool tree = true;
    bool mapped = false;
    bool compact_draft = true;
    int compact_rows = 0;
    unsigned long long compact_passes = 0;
    float tree_temperature = 1.25f;
    float depth_decay = 0.95f;
    int width = 4;
};
inline thread_local SplashPolicy splash_policy{};
}
