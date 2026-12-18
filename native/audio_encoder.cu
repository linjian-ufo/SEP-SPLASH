// Direct acoustic features for Qwen4. CUDA kernels use BF16 and FP32 reductions.
// Soft acoustic posteriors are projected directly. No decoder, text or token IDs.
#include "splash_export.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using B = __nv_bfloat16;
constexpr int bins = 257, frames = 3000, samples_max = 480000;
constexpr int joint_dim = 46432;
constexpr int hidden = 2048, voice_dim = 25056, event_dim = 528, event_slots = 4;
constexpr int voice_steps = 512, ast_steps = 1216, ast_valid = 1214, ast_width = 768;
constexpr size_t work_bytes = 8u << 20, pack_bytes = 945207968;
constexpr int threads = 256;
int blocks(int n) { return (n + threads - 1) / threads; }

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void check(cublasStatus_t rc) {
    if (rc != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLASLt error " + std::to_string(static_cast<int>(rc)));
}
struct Buffer {
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (ptr) cudaFree(ptr); }
    void* ptr = nullptr;
    void alloc(size_t n) { check(cudaMalloc(&ptr, n)); }
    template<class T> T* as() const { return static_cast<T*>(ptr); }
};
struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
    operator cudaStream_t() const { return handle; }
};
struct Blas {
    cublasLtHandle_t h{};
    Blas() { check(cublasLtCreate(&h)); }
    ~Blas() { cublasLtDestroy(h); }
};

// Row-major X * W^T, with one alternative orientation for attention probabilities * V.
struct Product {
    cublasLtMatmulDesc_t op{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t algo{};
    ~Product() {
        if (op) cublasLtMatmulDescDestroy(op);
        for (auto m : {a,b,c}) if (m) cublasLtMatrixLayoutDestroy(m);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
    }
    void init(Blas& blas, int rows, int inner, int out, int batch = 1, bool transpose = true) {
        check(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const auto trans = transpose ? CUBLAS_OP_T : CUBLAS_OP_N;
        check(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
        auto layout = [batch](cublasLtMatrixLayout_t& m, int r, int col) {
            check(cublasLtMatrixLayoutCreate(&m, CUDA_R_16BF, r, col, r));
            if (batch > 1) {
                const int64_t stride = int64_t(r) * col;
                check(cublasLtMatrixLayoutSetAttribute(m, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                                       &batch, sizeof(batch)));
                check(cublasLtMatrixLayoutSetAttribute(m, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                                       &stride, sizeof(stride)));
            }
        };
        layout(a, transpose ? inner : out, transpose ? out : inner);
        layout(b, inner, rows);
        layout(c, out, rows);
        check(cublasLtMatmulPreferenceCreate(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &work_bytes, sizeof(work_bytes)));
        int count = 0;
        check(cublasLtMatmulAlgoGetHeuristic(blas.h, op, a, b, c, c, pref, 1, &algo, &count));
        if (!count || algo.state != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("No BF16 audio GEMM for this device");
    }
    void run(Blas& blas, cudaStream_t s, void* ws, const B* x, const B* w, B* y, float scale = 1.f) {
        const float zero = 0.f;
        check(cublasLtMatmul(blas.h, op, &scale, w, a, x, b, &zero, y, c, y, c, &algo.algo,
                            ws, work_bytes, s));
    }
};

__device__ float f(B x) { return __bfloat162float(x); }
__device__ B bf(float x) { return __float2bfloat16_rn(x); }
__device__ float gelu(float x) { return .5f * x * (1.f + erff(x * .7071067811865475f)); }

template<bool maximum = false>
__device__ float reduce(float v, float* scratch) {
    int t = threadIdx.x;
    scratch[t] = v;
    __syncthreads();
    for (int step = threads / 2; step; step >>= 1) {
        if (t < step) scratch[t] = maximum ? fmaxf(scratch[t], scratch[t + step])
                                          : scratch[t] + scratch[t + step];
        __syncthreads();
    }
    float value = scratch[0];
    __syncthreads();
    return value;
}

// Shared 25 ms frames and 10 ms hops. The two encoders expect different
// windows, input scales and triangular filters. Never expose PCM to the LLM.
__global__ void spectrum(const int16_t* pcm, int count, const float2* basis,
                         const float* windows, float* power) {
    __shared__ float wave[401], scratch[threads];
    const int t = blockIdx.x, k = threadIdx.x;
    float sum = 0.f;
    for (int i = k; i < 400; i += threads) {
        const int pos = t * 160 + i;
        const float a = pos < count ? float(pcm[pos]) : 0.f;
        wave[i+1] = a;
        sum += a;
    }
    const float mean = reduce(sum, scratch) * .0025f;
    if (!k) wave[0] = wave[1];
    __syncthreads();
    __shared__ float2 pair[400];
    for (int i = k; i < 400; i += threads) {
        const float x = (wave[i+1] - mean) - .97f * (wave[i] - mean);
        pair[i] = make_float2(x * windows[i], x * windows[400+i] * (1.f / 32768.f));
    }
    __syncthreads();
    // The Nyquist bin has zero weight in both banks.
    float ar = 0, ai = 0, br = 0, bi = 0;
    #pragma unroll 4
    for (int i = 0; i < 400; ++i) {
        const float2 ph = basis[i * bins + k], v = pair[i];
        ar = fmaf(ph.x, v.x, ar);
        ai = fmaf(ph.y, v.x, ai);
        br = fmaf(ph.x, v.y, br);
        bi = fmaf(ph.y, v.y, bi);
    }
    power[t*256+k] = ar*ar + ai*ai;
    power[(frames+t)*256+k] = br*br + bi*bi;
}

__global__ void filterbank(const float* power, const float* filters, int nf, float* mel) {
    const int t = blockIdx.x, k = threadIdx.x;
    __shared__ float sv[256], ast[256];
    sv[k] = power[t*256+k];
    ast[k] = power[(frames+t)*256+k];
    __syncthreads();
    if (k >= 208 || (k >= 80 && t < nf - 1024)) return;
    const float* x = k < 80 ? sv : ast;
    float v = 0.f;
    #pragma unroll 8
    for (int i = 0; i < 256; ++i) v = fmaf(x[i], filters[k*bins+i], v);
    mel[t*208+k] = logf(fmaxf(v, 1.1920928955078125e-7f));
}

__global__ void speech_input(const float* mel, const float* mean, const float* positions,
                             const float* prefix, int nf, int valid, int padded, B* dst) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= padded * 560) return;
    const int row = i / 560, dim = i % 560;
    float z = 0.f;
    if (row < 4) z = prefix[i];
    else if (row < valid) {
        int t = min(max((row - 4) * 6 + dim / 80 - 3, 0), nf - 1);
        z = (mel[t*208 + dim%80] + mean[dim]) * mean[560+dim];
    }
    dst[i] = bf(22.627416998f * z + positions[i]);
}

__global__ void patches(const float* mel, int nf, B* dst) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= ast_steps * 256) return;
    int row = i / 256 - 2;
    float v = 0;
    if (row >= 0 && row < ast_valid - 2) {
        int freq = row / 101 * 10 + i % 256 / 16;
        int t = max(0,nf-1024) + row % 101 * 10 + i % 16;
        if (t < nf) v = mel[t*208 + 80 + freq];
    }
    dst[i] = bf((v + 4.2677393f) / (2.f * 4.5689974f));
}

__global__ void scene_input(B* x, const B* bias, const B* cls, const B* pos) {
    int i = blockIdx.x * threads + threadIdx.x;
    if (i >= ast_steps * ast_width) return;
    if (i >= ast_valid * ast_width) { x[i] = bf(0); return; }
    const float z = i < 2 * ast_width ? f(cls[i]) : f(x[i]) + f(bias[i % ast_width]);
    x[i] = bf(z + f(pos[i]));
}

// Estimate a background spectrum from low-energy 100 ms blocks. Operate only
// on the speech bank. The event encoder receives the original power spectrum,
// so noise suppression cannot erase, e.g., a doorbell from both branches.
__global__ void suppress(float* power, int nf, int level) {
    __shared__ float average[300];
    const int k = blockIdx.x, num = (nf + 9) / 10;
    for (int j = threadIdx.x; j < num; j += threads) {
        float sum = 0.f;
        int last = min(nf,j*10+10);
        for (int t = j*10; t < last; ++t) sum += power[t*256+k];
        average[j] = sum / (last-j*10);
    }
    __syncthreads();
    // Compute the lower quintile without sorting the full spectrum.
    __shared__ float floor;
    const int rank = (num-1) / 5;
    for (int j = threadIdx.x; j < num; j += threads) {
        int below = 0;
        for (int i=0; i<num; ++i)
            below += average[i]<average[j] || (average[i]==average[j] && i<j);
        if (below==rank) floor = average[j];
    }
    __syncthreads();
    const float noise = floor * (level == 1 ? 1.4f : 2.f);
    const float low_cut = k <= 2 ? (level == 1 ? .2f : .05f) : 1.f;
    const float min_gain = level == 1 ? .16f : .04f;
    for (int t = threadIdx.x; t < nf; t += threads) {
        float& p = power[t*256+k];
        const float gain = fmaxf(min_gain,1.f-noise/(p+.05f*average[t/10]+1e-8f));
        p *= gain * low_cut;
    }
}

__global__ void norm(const B* x, B* y, const B* w, const B* bias, int cols, float eps) {
    __shared__ float scratch[threads];
    const int off = blockIdx.x * cols;
    float sum = 0.f, square = 0.f;
    for (int i = threadIdx.x; i < cols; i += threads) {
        float v = f(x[off + i]);
        sum += v;
        square = fmaf(v, v, square);
    }
    const float mean = reduce(sum, scratch) / cols;
    float var = reduce(square, scratch) / cols - mean * mean;
    const float inv = rsqrtf(fmaxf(var, 0.f) + eps);
    for (int i = threadIdx.x; i < cols; i += threads)
        y[off + i] = bf((f(x[off+i]) - mean) * inv * f(w[i]) + f(bias[i]));
}

__global__ void to_heads(const B* qkv, const B* bias, B* out, int n, int valid, int nh, int dim) {
    const int i = blockIdx.x * threads + threadIdx.x, d = nh*dim;
    if (i >= n*3*d) return;
    int row = i / (3*d), channel = i % (3*d);
    int idx = (channel / dim * n + row) * dim + channel % dim;
    out[idx] = bf(row < valid ? f(qkv[i]) + f(bias[channel]) : 0.f);
}
__global__ void attention(B* scores, int n, int valid) {
    __shared__ float scratch[threads];
    B* row = scores + blockIdx.x * n;
    const int k = threadIdx.x;
    float top = -CUDART_INF_F;
    for (int i = k; i < valid; i += threads) top = fmaxf(top, f(row[i]));
    top = reduce<true>(top, scratch);
    float sum = 0.f, vals[5];
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int i = k + j*threads;
        vals[j] = i < valid ? __expf(f(row[i]) - top) : 0.f;
        sum += vals[j];
    }
    float inv = 1.f / reduce(sum, scratch);
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int i = k + j*threads;
        if (i < n) row[i] = bf(vals[j] * inv);
    }
}
__global__ void merge_heads(const B* x, B* out, int n, int d, int dim) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n*d) out[i] = x[((i%d)/dim * n + i/d) * dim + i%dim];
}
__global__ void residual(B* x, const B* y, const B* bias, int n, int d,
                         const B* v, const B* fsmn, bool first) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n*d) return;
    const int c = i % d;
    float delta = f(y[i]) + f(bias[c]);
    if (fsmn) {
        const int t = i / d, p = (c/128 * n + t) * 128 + c % 128;
        float z = 0.f;
        #pragma unroll
        for (int j = -5; j <= 5; ++j)
            if (t+j >= 0 && t+j < n)
                z = fmaf(f(v[p+j*128]), f(fsmn[c*11 + j+5]), z);
        delta += z + f(v[p]);
    }
    x[i] = bf((first ? 0.f : f(x[i])) + delta);
}
__global__ void activation(B* x, const B* bias, int n, int d, bool scene) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n*d) {
        float z = f(x[i]) + f(bias[i%d]);
        x[i] = bf(scene ? gelu(z) : fmaxf(0.f, z));
    }
}
__global__ void pool_scene(B* x) {
    const int k = blockIdx.x * threads + threadIdx.x;
    if (k < ast_width) x[k] = bf((f(x[k]) + f(x[k+ast_width])) * .5f);
}

struct Plan {
    Product qkv, first, scores, context, out, up, down, basis, project, joint;
    int n;
    Plan(Blas& b, int rows, bool scene) : n(rows) {
        int d = scene ? 768 : 512, nh = scene ? 12 : 4;
        qkv.init(b,n,d,d*3);
        first.init(b,n,scene ? 256 : 560,scene ? d : d*3);
        scores.init(b,n,d/nh,n,nh);
        context.init(b,n,n,d/nh,nh,false);
        out.init(b,n,d,d);
        up.init(b,n,d,d*4);
        down.init(b,n,d*4,d);
        basis.init(b,scene ? 1 : n,d,scene ? event_dim : voice_dim);
        if (!scene) joint.init(b,n/2,joint_dim,hidden,1,false);
        project.init(b,scene ? 1 : n,scene ? event_dim : voice_dim,
                     scene ? event_slots*hidden : hidden,1,false);
    }
};

// Variable-rate pooling retains temporal order. These are frame offsets, never
// vocabulary indices. The only host outputs are a row count, modality and BF16.
struct Gate {
    int rows, modality;
    int speech, scene, no_voice;
    int active[voice_steps];
    int offsets[voice_steps];
    float unit[voice_steps], mass[voice_steps][3];
    int count, pooled, jobs;
    int begin[voice_steps], length[voice_steps], job[voice_steps], slots[voice_steps/2];
};
__global__ void voice_projection(B* x, const B* bias, int valid, Gate* state) {
    __shared__ float scratch[threads];
    const int t = blockIdx.x, k = threadIdx.x;
    B* row = x + t * voice_dim;
    const int end = t == 0 ? 25055 : 24880;
    float best = -CUDART_INF_F;
    for (int j = k; j < end; j += threads)
        best = fmaxf(best, f(row[j]) + f(bias[j]));
    best = reduce<true>(best, scratch);
    float mass = 0.f, square = 0.f;
    for (int j = k; j < end; j += threads) {
        if (t && j < 3) continue;
        float a = __expf(f(row[j]) + f(bias[j]) - best);
        mass += a;
        square = fmaf(a,a,square);
    }
    mass = reduce(mass, scratch);
    square = reduce(square, scratch);
    if (!t && !k) {
        const float nonvoice = __expf(f(row[24992])+f(bias[24992])-best);
        state->no_voice = nonvoice > mass * .85f;
    }
    const float blank = __expf(f(row[0])+f(bias[0])-best);
    const bool active = t >= 4 && t < valid && mass > blank && mass > 1e-8f;
    if (!k) state->active[t] = active;
    const float mult = active ? 1.f / fmaxf(sqrtf(square), .33f * mass) : 0.f;
    if (!k) state->unit[t] = active ? 1.f/(mult*mass) : 0.f;
    __syncthreads();
    // Keep the full distribution. There is no greedy/beam search, CTC decoding
    // or token lookup. A dense GEMM maps the soft basis straight to hidden space.
    for (int j = k; j < voice_dim; j += threads) {
        const bool emit = active && j >= 3 && j < 24880;
        row[j] = bf(emit ? mult * __expf(f(row[j])+f(bias[j])-best) : 0.f);
    }
}
__global__ void event_projection(B* x, const B* bias, Gate* state) {
    __shared__ float scratch[threads];
    int k = threadIdx.x;
    float peak = -CUDART_INF_F;
    for (int j = k; j < event_dim - 1; j += threads)
        if (j > 7) peak = fmaxf(peak,f(x[j])+f(bias[j]));
    peak = reduce<true>(peak, scratch);
    float a[3], sum = 0.f, square = 0.f;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        int j = k + i*threads;
        a[i] = j > 7 && j < event_dim - 1 ?
              __expf((f(x[j])+f(bias[j])-peak) * 2.5f) : 0.f;
        sum += a[i];
        square += a[i]*a[i];
    }
    sum = reduce(sum,scratch);
    square = reduce(square,scratch);
    if (!k) {
        const float voice = f(x[0])+f(bias[0]);
        state->speech = voice > -.85f;
        state->scene = peak > -.32f ? 2 :
            (peak > -2.f && peak > voice && square > .08f*sum*sum ? 1 : 0);
    }
    __syncthreads();
    const float scale = 1.f / fmaxf(.45f * sum,sqrtf(square));
    for (int i = 0; i < 3; ++i) {
        const int j = k + threads*i;
        if (j < event_dim) x[j] = bf(a[i] * scale);
    }
}
// Pool nearby acoustic responses with the joint basis. No label, word or
// vocabulary index is picked, reconstructed, copied to the host or cached.
// Temporal boundaries use total probability over every competing path.
__global__ void order_frames(Gate* g, int valid) {
    int n = 0;
    for (int i = 4; i < valid; ++i)
        if (g->active[i]) g->offsets[n++] = i;
    g->count = n;
}

__device__ float joint_response(const B* x, const Gate* g, const ushort4 path, int i, int length) {
    const unsigned int p[4] = {path.x,path.y,path.z,path.w};
    float v = 1.f;
    #pragma unroll
    for (int k=0; k<4; ++k) {
        if (k < length) {
            const int t=g->offsets[i+k];
            if (p[k] < 3 || p[k] >= 24880) return 0.f;
            v *= f(x[t*voice_dim+p[k]]) * g->unit[t];
        }
    }
    return v;
}

__device__ int width(int j) { return j<28200 ? 2 : (j<40024 ? 3 : 4); }

__global__ void support(const B* x, const ushort4* paths, Gate* g) {
    __shared__ float scratch[threads];
    int i=blockIdx.x;
    if (i>=g->count) return;
    float total[3]={0.f,0.f,0.f};
    for (int j=threadIdx.x; j<joint_dim; j+=threads) {
        int length=width(j);
        if (i+length<=g->count) {
            float w=joint_response(x,g,paths[j],i,length);
            total[length-2]+=w;
        }
    }
    #pragma unroll
    for (int a=0;a<3;++a) {
        float mass=reduce(total[a],scratch);
        if (!threadIdx.x) g->mass[i][a]=mass;
    }
}

__global__ void segment(Gate* g) {
    int i=0, n=0, jobs=0;
    constexpr float threshold=.32f;
    while (i<g->count) {
        int w=1;
        for (int k=2;k<=4;++k)
            if (g->mass[i][k-2]>threshold && i+k<=g->count) w=k;
        if (w==2 && (g->mass[i+1][1]>threshold || g->mass[i+1][2]>threshold)) w=1;
        g->begin[n]=i;
        g->length[n]=w;
        if (w>1) {
            g->job[n]=jobs;
            g->slots[jobs++]=n;
        }
        n++;
        i+=w;
    }
    g->jobs=jobs;
    g->pooled=n;
}

__global__ void joint_projection(const B* x, const ushort4* paths, const Gate* g, B* weights) {
    __shared__ float scratch[threads];
    int job=blockIdx.x;
    // Unused rows are zeroed: partial batches cannot see old acoustic values.
    B* out=weights+job*joint_dim;
    if (job>=g->jobs) {
        for (int j=threadIdx.x; j<joint_dim; j+=threads) out[j]=bf(0);
        return;
    }
    int slot=g->slots[job], i=g->begin[slot], len=g->length[slot];
    float norm=0.f;
    for (int j=threadIdx.x; j<joint_dim; j+=threads) {
        float v=width(j)==len ? joint_response(x,g,paths[j],i,len) : 0.f;
        norm=fmaf(v,v,norm);
        out[j]=bf(v);
    }
    float scale=1.f/fmaxf(.10f,sqrtf(reduce(norm,scratch)));
    __syncthreads();
    for (int j=threadIdx.x; j<joint_dim; j+=threads) out[j]=bf(f(out[j])*scale);
}

__global__ void select_frames(Gate* state) {
    int count = state->pooled;
    if (state->no_voice && !state->speech) count = 0;
    const bool ambient = count ? state->scene == 2 : state->scene && !state->speech;
    state->modality = (count ? 1 : 0) | (ambient ? 2 : 0);
    state->rows = count + (ambient ? event_slots : 0);
}
__global__ void stitch(const Gate* g, const B* voice, const B* scene, const B* joint, B* output) {
    int t = blockIdx.x;
    if (t >= g->rows) return;
    int front = (g->modality & 2) ? event_slots : 0;
    B* dst = output + t*hidden;
    if (t < front) {
        for (int j=threadIdx.x; j<hidden; j+=threads) dst[j]=scene[t*hidden+j];
        return;
    }
    int slot=t-front, i=g->begin[slot], n=g->length[slot];
    for (int j=threadIdx.x; j<hidden; j+=threads) {
        float y=f(voice[g->offsets[i]*hidden+j]);
        if (n>1) {
            for (int a=1;a<n;++a) y+=f(voice[g->offsets[i+a]*hidden+j]);
            y=.1f*y/n + .9f*f(joint[g->job[slot]*hidden+j]);
        }
        dst[j]=bf(y);
    }
}

struct Array {
    const B* w{};
    const B* b{};
};
struct Layer {
    Array norm1, qkv, out, norm2, up, down;
    const B* memory{};
};
struct Params {
    std::array<Layer,70> speech;
    std::array<Layer,12> scene;
    Array bridge, voice_norm, voice_basis, patch, ast_norm, event_norm, event_basis;
    const B *cls{}, *pos{}, *acoustic{}, *events{};
    const ushort4* paths{};
    const B* joint{};
    const float *windows{}, *bank{}, *cmvn{}, *positions{}, *prefix{};
    const float2* dft{};
    void prepare(const uint8_t* base) {
        const auto* fp = reinterpret_cast<const float*>(base);
        auto full = [&](size_t n) { auto a = fp; fp += n; return a; };
        dft = reinterpret_cast<const float2*>(full(400*bins*2));
        windows = full(800);
        bank = full(208*bins);
        cmvn = full(1120);
        positions = full(voice_steps*560);
        prefix = full(4*560);
        auto* ptr = reinterpret_cast<const B*>(fp);
        auto take = [&](size_t n) { auto a = ptr; ptr += n; return a; };
        auto pair = [&](size_t size, int dim = 1) { return Array{take(size*dim),take(size)}; };
        auto get = [&](Layer& l, int width, int input, bool sanm) {
            l.norm1 = pair(input);
            l.qkv = pair(width*3,input);
            if (sanm) l.memory = take(width*11);
            l.out = pair(width,width);
            l.norm2 = pair(width);
            l.up = pair(width*4,width);
            l.down = pair(width,width*4);
        };
        for (int i=0; i<70; ++i) {
            if (i==50) bridge = pair(512);
            get(speech[i],512,i ? 512 : 560,true);
        }
        voice_norm = pair(512);
        voice_basis = pair(voice_dim,512);
        acoustic = take(voice_dim*hidden);
        patch = pair(ast_width,256);
        cls = take(2*ast_width);
        pos = take(ast_valid*ast_width);
        for (auto& layer : scene) get(layer,ast_width,ast_width,false);
        ast_norm = pair(ast_width);
        event_norm = pair(ast_width);
        event_basis = pair(event_dim,ast_width);
        events = take(event_dim*event_slots*hidden);
        paths = reinterpret_cast<const ushort4*>(take(4*joint_dim));
        joint = take(joint_dim*hidden);
        if (reinterpret_cast<const uint8_t*>(ptr) != base + pack_bytes - 64)
            throw std::runtime_error("Invalid acoustic parameter layout");
    }
};
struct AcousticEncoder {
    Stream stream;
    Blas blas;
    Params params;
    Buffer weights, work, samples, mel, power, x, y, tmp, qkv, heads, ctx, attn, ff;
    Buffer voice, scene, gate, output, links, joint;
    std::unique_ptr<Plan> sv, ast;

    AcousticEncoder(const uint8_t* data, size_t len) {
        if (!data || len != pack_bytes || std::memcmp(data,"SPLAUD03",8))
            throw std::invalid_argument("Incompatible audio adapter. Rebuild with pack_audio.py");
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free,&total));
        if (free < (1200ull<<20))
            throw std::runtime_error("Direct audio needs at least 1200 MiB of free VRAM");
        weights.alloc(len-64);
        params.prepare(weights.as<uint8_t>());
        check(cudaMemcpyAsync(weights.ptr,data+64,len-64,cudaMemcpyHostToDevice,stream));
        check(cudaStreamSynchronize(stream));
        work.alloc(work_bytes);
        samples.alloc(samples_max*sizeof(int16_t));
        mel.alloc(frames*208*sizeof(float));
        power.alloc(2*frames*256*sizeof(float));
        constexpr int matrix = ast_steps*ast_width*sizeof(B);
        x.alloc(matrix);
        y.alloc(matrix);
        tmp.alloc(matrix);
        qkv.alloc(3*matrix);
        heads.alloc(3*matrix);
        ff.alloc(4*matrix);
        ctx.alloc(matrix);
        static_assert(12 * ast_steps * ast_steps >= voice_dim * voice_steps,"projection scratch too small");
        attn.alloc(12*ast_steps*ast_steps*sizeof(B));
        voice.alloc(voice_steps*hidden*sizeof(B));
        scene.alloc(event_slots*hidden*sizeof(B));
        gate.alloc(sizeof(Gate));
        links.alloc(voice_steps/2*joint_dim*sizeof(B));
        joint.alloc(voice_steps/2*hidden*sizeof(B));
        output.alloc((voice_steps+event_slots)*hidden*sizeof(B));
        ast = std::make_unique<Plan>(blas,ast_steps,true);
    }
    ~AcousticEncoder() { cudaStreamSynchronize(stream); }

    void gemm(Product& op, const B* a, const B* b, B* out, float scale = 1.f) {
        op.run(blas,stream,work.ptr,a,b,out,scale);
    }
    void normalize(int n, const B* a, B* dest, Array w, int d = 512, float eps = 1e-5f) {
        norm<<<n,threads,0,stream>>>(a,dest,w.w,w.b,d,eps);
    }
    void layer(Plan& plan, const Layer& l, int valid, bool first = false) {
        const bool env = !l.memory;
        const int n = plan.n, d = env ? 768 : 512, nh = env ? 12 : 4, dim = d/nh;
        const float eps = env ? 1e-12f : 1e-5f;
        B *a = x.as<B>(), *b = y.as<B>(), *q = heads.as<B>(), *v = q + 2*n*d;
        normalize(n,a,b,l.norm1,first ? 560 : d,eps);
        gemm(first ? plan.first : plan.qkv,b,l.qkv.w,qkv.as<B>());
        to_heads<<<blocks(n*d*3),threads,0,stream>>>(qkv.as<B>(),l.qkv.b,q,n,valid,nh,dim);
        gemm(plan.scores,q,q+n*d,attn.as<B>(),1.f/std::sqrt(float(dim)));
        attention<<<n*nh,threads,0,stream>>>(attn.as<B>(),n,valid);
        gemm(plan.context,attn.as<B>(),v,ctx.as<B>());
        merge_heads<<<blocks(n*d),threads,0,stream>>>(ctx.as<B>(),b,n,d,dim);
        gemm(plan.out,b,l.out.w,tmp.as<B>());
        residual<<<blocks(n*d),threads,0,stream>>>(a,tmp.as<B>(),l.out.b,n,d,v,l.memory,first);
        normalize(n,a,b,l.norm2,d,eps);
        gemm(plan.up,b,l.up.w,ff.as<B>());
        activation<<<blocks(n*d*4),threads,0,stream>>>(ff.as<B>(),l.up.b,n,d*4,env);
        gemm(plan.down,ff.as<B>(),l.down.w,b);
        residual<<<blocks(n*d),threads,0,stream>>>(a,b,l.down.b,n,d,nullptr,nullptr,false);
    }

    int encode(const int16_t* pcm, int count, uint16_t* out, size_t cap, int* modality, int noise) {
        // Suppress silence and constant DC even for non-HTTP callers.
        *modality = 0;
        if (count < 400) return 0;
        const auto bounds = std::minmax_element(pcm,pcm+count);
        if (int(*bounds.second) - int(*bounds.first) < 32) return 0;
        const int nf = (count-400)/160+1;
        const int valid = 4 + (nf+5)/6;
        const int n = ((valid+15)/16)*16;
        if (n > voice_steps || nf > frames) throw std::invalid_argument("Audio input too long");
        if (!sv || sv->n != n) sv = std::make_unique<Plan>(blas,n,false);
        check(cudaMemcpyAsync(samples.ptr,pcm,count*sizeof(int16_t),cudaMemcpyHostToDevice,stream));
        spectrum<<<nf,threads,0,stream>>>(samples.as<int16_t>(),count,params.dft,
                                          params.windows,power.as<float>());
        if (noise && nf >= 50) suppress<<<256,threads,0,stream>>>(power.as<float>(),nf,noise);
        filterbank<<<nf,threads,0,stream>>>(power.as<float>(),params.bank,nf,mel.as<float>());
        speech_input<<<blocks(n*560),threads,0,stream>>>(mel.as<float>(),params.cmvn,
            params.positions,params.prefix,nf,valid,n,x.as<B>());
        layer(*sv,params.speech.front(),valid,true);
        for (int i=1; i<50; ++i) {
            layer(*sv,params.speech[i],valid);
        }
        normalize(n,x.as<B>(),x.as<B>(),params.bridge);
        for (int i=50; i<70; ++i) {
            layer(*sv,params.speech[i],valid);
        }
        normalize(n,x.as<B>(),y.as<B>(),params.voice_norm);
        gemm(sv->basis,y.as<B>(),params.voice_basis.w,attn.as<B>());
        auto* info = gate.as<Gate>();
        voice_projection<<<n,threads,0,stream>>>(attn.as<B>(),params.voice_basis.b,valid,info);
        gemm(sv->project,attn.as<B>(),params.acoustic,voice.as<B>());
        order_frames<<<1,1,0,stream>>>(info,valid);
        support<<<valid,threads,0,stream>>>(attn.as<B>(),params.paths,info);
        segment<<<1,1,0,stream>>>(info);
        joint_projection<<<n/2,threads,0,stream>>>(attn.as<B>(),params.paths,info,links.as<B>());
        gemm(sv->joint,links.as<B>(),params.joint,joint.as<B>());

        patches<<<blocks(ast_steps*256),threads,0,stream>>>(mel.as<float>(),nf,ff.as<B>());
        gemm(ast->first,ff.as<B>(),params.patch.w,x.as<B>());
        scene_input<<<blocks(ast_steps*ast_width),threads,0,stream>>>(
            x.as<B>(),params.patch.b,params.cls,params.pos);
        for (const auto& l : params.scene) layer(*ast,l,ast_valid);
        normalize(2,x.as<B>(),y.as<B>(),params.ast_norm,ast_width,1e-12f);
        pool_scene<<<blocks(ast_width),threads,0,stream>>>(y.as<B>());
        normalize(1,y.as<B>(),x.as<B>(),params.event_norm,ast_width,1e-12f);
        gemm(ast->basis,x.as<B>(),params.event_basis.w,attn.as<B>());
        event_projection<<<1,threads,0,stream>>>(attn.as<B>(),params.event_basis.b,info);
        gemm(ast->project,attn.as<B>(),params.events,scene.as<B>());
        select_frames<<<1,1,0,stream>>>(info);
        stitch<<<valid+event_slots,threads,0,stream>>>(info,voice.as<B>(),scene.as<B>(),joint.as<B>(),output.as<B>());
        check(cudaGetLastError());
        int result[2] = {};
        check(cudaMemcpyAsync(result,info,sizeof(result),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        if (result[0]<0 || result[0]>valid || size_t(result[0])*hidden>cap)
            throw std::invalid_argument("Audio output buffer too small");
        if (result[0]) {
            check(cudaMemcpyAsync(out,output.ptr,size_t(result[0])*hidden*sizeof(B),
                                  cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
        }
        *modality = result[1];
        return result[0];
    }
};
void message(char* msg, size_t cap, const char* what) {
    if (msg && cap) std::snprintf(msg,cap,"%s",what);
}
} // namespace

SPLASH_EXPORT void* splash_audio_open(const uint8_t* data, size_t n,
                                                          char* msg, size_t cap) noexcept {
    try { return new AcousticEncoder(data,n); }
    catch (const std::exception& e) { message(msg,cap,e.what()); }
    catch (...) { message(msg,cap,"Audio initialization failed"); }
    return nullptr;
}
SPLASH_EXPORT int splash_audio_encode(void* ctx, const int16_t* pcm, size_t n,
                                                         uint16_t* out, size_t capacity, int* modality, int noise,
                                                         char* msg, size_t cap) noexcept {
    try {
        if (!ctx || !pcm || !out || !modality || !n || n > samples_max || noise < 0 || noise > 2)
            throw std::invalid_argument("Invalid direct audio buffer");
        return static_cast<AcousticEncoder*>(ctx)->encode(pcm,static_cast<int>(n),out,capacity,modality,noise);
    } catch (const std::exception& e) { message(msg,cap,e.what()); }
    catch (...) { message(msg,cap,"Acoustic encoding failed"); }
    return -1;
}
SPLASH_EXPORT void splash_audio_close(void* p) noexcept {
    delete static_cast<AcousticEncoder*>(p);
}
