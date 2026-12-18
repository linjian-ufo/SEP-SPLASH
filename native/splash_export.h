#pragma once

// Keep the same C ABI for Rust on Windows and Linux.
#if defined(_WIN32)
#define SPLASH_EXPORT extern "C" __declspec(dllexport)
#else
#define SPLASH_EXPORT extern "C" __attribute__((visibility("default")))
#endif
