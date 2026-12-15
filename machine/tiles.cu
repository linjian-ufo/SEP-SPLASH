// Native SM89 Q8_0 tiles for the Qwen4 2048/512 path. This is the allocation
// and scheduling shell. Build only through assemble.py. The intermediate ELF
// contains arithmetic slots, NOT a runnable dequantizer.
#include "kernels/moe/moe_device.cuh"

using namespace seppia::kernels;
using namespace seppia::kernels::moe;
using namespace seppia::kernels::moe::detail;
using u32 = uint32_t;
using u16 = uint16_t;
using u8 = uint8_t;

extern "C" {
__device__ u32 ada89_counts[17] = {};
}
namespace ada89 {
template<int Which>
__device__ __forceinline__ void count_call() {
    if((blockIdx.x|blockIdx.y|threadIdx.x)==0)atomicAdd(ada89_counts+Which,1u);
}
// Exactly one thread block owns every byte of one GPU row. A packed row
// has the same byte count as the GGUF row. Layout is [low16][high16][scales].
// XOR maps the 256 signed codes bijectively to unsigned biased bytes.
template<int K>
__device__ __forceinline__ void pack(u16* raw) {
    constexpr int N=K/32;
    __shared__ u16 cache[N*17];
    const int t=threadIdx.x;
    auto* line=raw+size_t(blockIdx.x)*(N*17);
    for(int j=t;j<N*17;j+=blockDim.x)cache[j]=line[j];
    __syncthreads();
    for(int j=t;j<N*16;j+=blockDim.x) {
        const int chunk=(j/8)%N;
        const int word=(j&7)+(j/(N*8))*8;
        line[j]=cache[chunk*17+1+word]^0x8080u;
    }
    if(t<N)line[N*16+t]=cache[t*17];
}

template<int Byte>
__device__ __forceinline__ float emit(unsigned data) {
    static_assert(Byte>=0 && Byte<4);
    unsigned f;
#ifdef ADA89_REFERENCE
    // Numerically independent CUDA implementation used in tests.
    f=0x47000000u|(((data>>(8*Byte))&255u)<<8);
#else
    // These register-allocation markers become SM89 PRMT instructions,
    // one for each byte. The post-assembler rejects unresolved markers.
    asm volatile("mad.lo.u32 %0,%1,%2,%3;" : "=r"(f) :
                 "r"(data), "n"(0x6eab1001+Byte), "r"(0x47000000u));
#endif
    return __uint_as_float(f);
}

// 0x4700XX00 is precisely 32768 + XX. Subtracting 32896 restores
// q in [-128,127]. Keep the multiply separate to preserve signed zero.
template<int Byte>
__device__ __forceinline__ float value(unsigned data,float s) {
    return __fmul_rn(__fsub_rn(emit<Byte>(data),32896.f),s);
}
__device__ __forceinline__ void decode(unsigned codes,float s,u32& a,u32& b) {
    a=pack_bf16x2(value<0>(codes,s),value<1>(codes,s));
    b=pack_bf16x2(value<2>(codes,s),value<3>(codes,s));
}

template<int K>
__device__ __forceinline__ void load(const u8* __restrict__ bytes,int row,int chunk,u32 (&out)[16]) {
    const u8* group=bytes+size_t(row)*(K+K/16);
    const auto* q=reinterpret_cast<const uint4*>(group);
    const auto* scales=reinterpret_cast<const __half*>(group+K);
    // Expert rows are read once per visit. Keep shared activations hot
    // by bypassing L1 allocation on the two streaming 16-byte loads.
    // The assembler installs STREAM (NA) at every evict_last marker.
    auto fetch=[](const uint4* p){
        uint4 v;
        asm volatile("ld.global.nc.L1::evict_last.v4.u32 {%0,%1,%2,%3}, [%4];"
              : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
        return v;
    };
    const uint4 first=fetch(q+chunk);
    const uint4 last=fetch(q+chunk+K/32);
    const float s=__half2float(scales[chunk]);
    const u32 word[8]={first.x,first.y,first.z,first.w,last.x,last.y,last.z,last.w};
#pragma unroll
    for(int i=0;i<8;i++) decode(word[i],s,out[i*2],out[i*2+1]);
}
__device__ __forceinline__ void compute(float (&d)[4],const u32 (&a)[16],const u32 (&b)[16],const u32 (&v)[16]){
#pragma unroll
    for(int j=0;j<8;j++) {
        const u32 frag[4]={a[2*j],b[2*j],a[2*j+1],b[2*j+1]};
        mma_m16n8k16_bf16(d,frag,v[2*j],v[2*j+1]);
    }
}

template<bool Tree>
__device__ __forceinline__ void down(const u16* __restrict__ act,const int* __restrict__ idx,
                const float* __restrict__ wts,const u8* __restrict__ w,int m,
                const float* __restrict__ conv_w,float* __restrict__ conv_state,
                float* __restrict__ out,float* __restrict__ hist,u16* __restrict__ down_y,
                u32* __restrict__ arrived,const u8* __restrict__ tree_mask) {
    count_call<1>();
    __shared__ float part[4][32][4];
    __shared__ int first[8*8+256];
    __shared__ float sbuf[8][16];
    __shared__ bool last;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3;
    const int tile=blockIdx.x,nslots=m*8,c=4*warp+t;
    const int lo=lane<nslots?idx[lane]:-1;
    const int hi=lane+32<nslots?idx[lane+32]:-1;
    for_each_unique_slot<true>(idx,nslots,lo,hi,[&](int slot,int e,uint64_t mask){
        const int row=e*2048+tile*16+g;
        u32 a[16],b[16],v[16];
        load<512>(w,row,c,a);
        load<512>(w,row+8,c,b);
        load_act_chunk_or_zero<false,512>(act,mask,g,m,c,v);
        float d[4]={};
        compute(d,a,b,v);
        store_down_split_tile<4>(warp,lane,g,t,tile,slot,m,d,part,down_y);
    });
    finish_down_split<Tree,2048,256>(tile,m,warp,lane,lo,hi,wts,conv_w,conv_state,out,hist,
                                     down_y,arrived,first,sbuf,last,tree_mask);
}
}

extern "C" __global__ void ada89_pack_up(u16* w){ada89::pack<2048>(w);}
extern "C" __global__ void ada89_pack_down(u16* w){ada89::pack<512>(w);}
extern "C" __global__ void ada89_validate(const u8* w,u32* result,int k) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    u32 v[16];
    if(k==2048)ada89::load<2048>(w,t/64,t%64,v);
    else ada89::load<512>(w,t/16,t%16,v);
#pragma unroll
    for(int j=0;j<16;j++)result[t*16+j]=v[j];
}

extern "C" __global__ void __launch_bounds__(512,1)
ada89_moe_up(const u16* __restrict__ x,const int* __restrict__ idx,
             const u8* __restrict__ w,int m,u16* __restrict__ y) {
    ada89::count_call<0>();
    __shared__ float red[16][32][4];
    __shared__ float tile_out[16][9];
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,g=lane>>2,t=lane&3;
    const int tile=blockIdx.x,nslots=m*8,c=4*warp+t;
    const int lo=lane<nslots?idx[lane]:-1;
    const int hi=lane+32<nslots?idx[lane+32]:-1;
    for_each_unique_slot<true>(idx,nslots,lo,hi,[&](int,int e,uint64_t mask){
        const int row=e*1024+tile*8+g;
        u32 a[16],b[16],v[16];
        ada89::load<2048>(w,row,c,a);
        ada89::load<2048>(w,row+512,c,b);
        load_x_chunk<false>(x+(g<m?g:0)*2048+32*c,v);
        float d[4]={};
        ada89::compute(d,a,b,v);
        store_up_tile<16,true,512,false>(warp,lane,g,t,tile,m,mask,d,red,tile_out,y);
        __syncthreads();
    });
}

#define DOWN_ENTRY(NAME, TREE) \
extern "C" __global__ void __launch_bounds__(128,1) \
NAME(const u16* x,const int* idx,const float* wts,const u8* w,int m, \
     const float* cw,float* cs,float* y,float* hist,u16* scratch,u32* arrived,const u8* tree) { \
    ada89::down<TREE>(x,idx,wts,w,m,cw,cs,y,hist,scratch,arrived,tree); \
}
DOWN_ENTRY(ada89_moe_down,false)
DOWN_ENTRY(ada89_moe_down_tree,true)

#include "dense.cuh"
#include "hc.cuh"
#include "qsa.cuh"
#include "scan.cuh"
#include "prefill.cuh"
#include "iq4.cuh"
#include "gate.cuh"
#include "e4m3.cuh"
#include "attention.cuh"
#include "route.cuh"
#include "bounds.cuh"
#include "fold.cuh"
