// Fixed-K SM89 integer GEMV. Seppia's S8TC tile already arranges the
// signed 8-bit tensor-core lanes. Preserve its four-way reduction order.
#pragma once
#include "kernels/dense/s8tc_tiles.cuh"
namespace ada89 {
using Tile=seppia::kernels::dense::detail::S8tcTileQ8_0;
static_assert(sizeof(Tile)==544);
using namespace seppia::kernels;
__device__ __forceinline__ int4 tile_dot(uint4 a,uint32_t b0,uint32_t b1){
    int4 c{};
    // Reserve the four-register/dual-register allocation for the assembler.
    // The unfinished allocation image treats both signed operands as U8.
    // assemble.py emits the actual signed instruction, then audits nvdisasm.
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x),"+r"(c.y),"+r"(c.z),"+r"(c.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
    return c;
}

template<int K, int Unroll>
__device__ __forceinline__ void dense(const Tile* __restrict__ w,const int32_t* __restrict__ q,
    const float2* __restrict__ ds,uint16_t* __restrict__ out,int rows,int m) {
    constexpr int N=K/32;
    static_assert(N%(4*Unroll)==0);
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
    count_call<2>();
    const Tile* group=w+blockIdx.x*N;
    const int v=(g<m?g:0)*N*8+t;
    const int x=(2*t<m?2*t:0)*N,y=(2*t+1<m?2*t+1:0)*N;
    float4 acc{};
    constexpr auto ev=l2::Evict::first;
    const uint64_t pol=l2::policy<ev>();
#pragma unroll Unroll
    for(int j=0;j<N/4;j++){
        const int b=warp+4*j;
        const auto& wt=group[b];
        const uint4 a=K==2048?l2::ld_stream_256b<ev>(wt.q+lane,pol):l2::ld_stream<ev>(wt.q+lane,pol);
        const float fa=__half2float(__ldg(wt.d+g));
        const float fb=__half2float(__ldg(wt.d+g+8));
        const uint32_t b0=__ldg(q+v+b*8);
        const uint32_t b1=__ldg(q+v+b*8+4);
        const float sx=__ldg(&ds[x+b].x);
        const float sy=__ldg(&ds[y+b].x);
        const int4 c=tile_dot(a,b0,b1);
        acc.x=__fmaf_rn(fa*sx,float(c.x),acc.x);
        acc.y=__fmaf_rn(fa*sy,float(c.y),acc.y);
        acc.z=__fmaf_rn(fb*sx,float(c.z),acc.z);
        acc.w=__fmaf_rn(fb*sy,float(c.w),acc.w);
    }
    __shared__ float2 sm[4][64];
    sm[warp][lane]=make_float2(acc.x,acc.y);
    sm[warp][lane+32]=make_float2(acc.z,acc.w);
    __syncthreads();
    const int tm=tid&7;
    if(tm<m){
        float sum=0;
#pragma unroll
        for(int j=0;j<4;++j)sum+=reinterpret_cast<const float*>(sm[j])[tid];
        out[tm*rows+blockIdx.x*16+(tid>>3)]=f32_to_bf16_bits(sum);
    }
}
} // namespace ada89

#define ADA_DENSE(K,U) \
extern "C" __global__ void __launch_bounds__(128,1) \
ada89_s8tc_##K(const ada89::Tile* w,const int32_t* q,const float2* ds,uint16_t* out,int rows,int m){ \
    ada89::dense<K,U>(w,q,ds,out,rows,m); \
}
ADA_DENSE(512,4)
ADA_DENSE(1024,4)
ADA_DENSE(2048,8)
ADA_DENSE(4096,4)
#undef ADA_DENSE
