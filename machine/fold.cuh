// Combine the FP8 GEMM scale epilogue and four-lane HC pre-mix.
// The scaled gate still rounds once to BF16 before sigmoid.
#pragma once
#include "kernels/common/convert.cuh"
namespace ada89 {
template<int Pairs>struct alignas(4*Pairs) GatePack {uint32_t p[Pairs];};
template<int Pairs,int U,int Threads>
__device__ __forceinline__ void scale_mix(const GatePack<Pairs>* __restrict__ x,
        const GatePack<Pairs>* __restrict__ gate,const float* __restrict__ rs,
        const float2* __restrict__ cs,GatePack<Pairs>* __restrict__ out,
        GatePack<Pairs>* __restrict__ taps,int stride,int slot){
    using namespace seppia::kernels;
    constexpr int Width=2048/(2*Pairs);
    const int pos=blockIdx.x*Threads+threadIdx.x,r=pos/Width,j=pos%Width;
    const float scale=__ldg(rs+r);
    float sum[Pairs*2]={};
#pragma unroll U
    for(int c=0;c<4;c++){
        const auto a=x[(r*4+c)*Width+j];
        const auto z=gate[(r*4+c)*Width+j];
#pragma unroll
        for(int k=0;k<Pairs;k++){
            const float2 s=__ldg(cs+(c*Width+j)*Pairs+k);
            const float g0=round_bf16(__fmul_rn(bf16_lo_to_f32(z.p[k]),__fmul_rn(scale,s.x)));
            const float g1=round_bf16(__fmul_rn(bf16_hi_to_f32(z.p[k]),__fmul_rn(scale,s.y)));
            sum[k*2]=__fmaf_rn(bf16_lo_to_f32(a.p[k]),sigmoid_f32(g0),sum[k*2]);
            sum[k*2+1]=__fmaf_rn(bf16_hi_to_f32(a.p[k]),sigmoid_f32(g1),sum[k*2+1]);
        }
    }
    GatePack<Pairs> v{};
#pragma unroll
    for(int k=0;k<Pairs;k++)v.p[k]=pack_bf16x2(sum[2*k]*.25f,sum[2*k+1]*.25f);
    out[pos]=v;
    if(taps)taps[(size_t(r)*stride+slot)*Width+j]=v;
}
}
extern "C" __global__ void __launch_bounds__(256) ada89_scale_mix(
        const void* x,const void* z,const float* rs,const float* cs,void* out,
        void* taps,int stride,int slot) {
    ada89::count_call<16>();
    using Pack=ada89::GatePack<4>;
    ada89::scale_mix<4,4,256>(static_cast<const Pack*>(x),static_cast<const Pack*>(z),
        rs,reinterpret_cast<const float2*>(cs),static_cast<Pack*>(out),
        static_cast<Pack*>(taps),stride,slot);
}
