// Compare both Qwen4 temporal patch planes, normal stills, and padded
// rows against an independent CPU reference. No model weights are required.
#include "models/qwen4/kernels/vision/vision.h"

#include <cuda_runtime_api.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace vk = seppia::models::qwen4::vk;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static uint16_t cpu_patch(uint8_t v) {
    const float f = (static_cast<float>(v) - 127.5f) / 127.5f;
    const auto bits = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((bits + 0x7fff + ((bits >> 16) & 1u)) >> 16);
}

static std::size_t trial(int rows, int cols, int planes, bool swap) {
    const int height = rows * 32, width = cols * 32;
    const int count = rows * cols * 4, padded = (count + 63) / 64 * 64;
    const int stride = 768 * planes;
    std::vector<uint8_t> src(planes * width * height * 3);
    for (int t = 0; t < planes; ++t)
        for (int y = 0; y < height; ++y)
            for (int x = 0; x < width; ++x)
                for (int c = 0; c < 3; ++c)
                    src[((t * height + y) * width + x) * 3 + c] =
                        static_cast<uint8_t>(y * 47 + x * 23 + c * 19 + (swap ? 1-t : t) * 107);
    std::vector<uint16_t> out(padded * stride);
    uint8_t* rgb = nullptr;
    uint16_t* dst = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&rgb), src.size()));
    check(cudaMalloc(reinterpret_cast<void**>(&dst), out.size()*2));
    check(cudaMemcpy(rgb, src.data(), src.size(), cudaMemcpyHostToDevice));
    check(cudaMemset(dst, 0x5a, out.size()*2));
    vk::patchify(rgb, height, width, rows, cols, dst, padded, nullptr, planes == 2);
    check(cudaGetLastError());
    check(cudaMemcpy(out.data(), dst, out.size()*2, cudaMemcpyDeviceToHost));
    check(cudaFree(dst));
    check(cudaFree(rgb));
    std::size_t seen = 0;
    for (int t = 0; t < planes; ++t) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const auto tile = (y / 32) * cols + x / 32;
                const auto patch = tile * 4 + ((y / 16) % 2) * 2 + ((x / 16) % 2);
                for (int c = 0; c < 3; ++c) {
                    const auto off = patch * stride + t * 768 + c * 256 + (y % 16) * 16 + (x % 16);
                    auto value = src[((t * height + y) * width + x) * 3 + c];
                    if (out[off] != cpu_patch(value))
                        throw std::runtime_error("RGB, spatial or temporal order differs from reference");
                    ++seen;
                }
            }
        }
    }
    for (std::size_t i = seen; i < out.size(); ++i)
        if (out[i]) throw std::runtime_error("non-zero temporal padding");
    return out.size();
}

int main() {
    try {
        std::size_t n = 0;
        for (const int rows : {1, 3, 11, 19}) {
            const int cols = 2 * rows + 1;
            n += trial(rows, cols, 1, false);
            n += trial(rows, cols, 2, false);
            n += trial(rows, cols, 2, true);
        }
        std::printf("Qwen4 video: %zu BF16 patch values match bitwise (still, forward, reverse, padding)\n", n);
        return 0;
    } catch (const std::exception& err) {
        std::fprintf(stderr, "video test failed: %s\n", err.what());
        return 1;
    }
}
