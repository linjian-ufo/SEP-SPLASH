// Exact top-1 candidate filtering for the 248320 x 2048 split Q8_0 head.
// For each group of 32, w=h+r with signed h=w&0xf0 and 0<=r<=15.
// When d=scale_w*scale_x is nonnegative, dot(h,x)+15*sum(positive x)
// bounds dot(w,x) from above. For d<0 use sum(negative x) instead,
// so multiplying by d again gives an upper bound. Integer totals fit
// exactly in FP32. RN FMA, ordered addition and BF16 conversion are
// monotone, provided the real GEMV reduction order is unchanged.
// Magnitudes exceeding the safe range disable all pruning. Only rows
// strictly below an exactly computed candidate in every lane are removed.
// Never use these sparse logits as a distribution, or after a modifier.
#pragma once
#include "bounds.hpp"
namespace sm89_screen {
using namespace seppia::kernels;
__device__ __forceinline__ unsigned zip(unsigned a,unsigned b){
    return ((a&0xf0f0f0f0u)>>4)|(b&0xf0f0f0f0u);
}
extern "C" __global__ void ada89_vocab_pack(const uint32_t* data,const unsigned short* scale,Sketch* p){
    int t=threadIdx.x, lane=t&31,r=blockIdx.x*16+(lane>>2),b=t>>5;
    for(;b<B;b+=8){
        int g=blockIdx.x*B+b;
        int a=(r*B+b)*8+(lane&3),c=a+8*B*8;
        p->hi[g][lane]=make_uint2(zip(data[a],data[c]),zip(data[a+4],data[c+4]));
        if(lane<16) {
            unsigned short s=scale[(blockIdx.x*16+lane)*B+b];
            if((s&0x7c00u)==0x7c00u)atomicExch(&p->corrupt,1u);
            p->wt[g][lane]=s;
        }
    }
}
extern "C" __global__ void ada89_vocab_begin(const int* q,const float2* ds,int m,Bounds* z){
    int t=threadIdx.x;
    if(t<256)z->seeds[t>>5][t&31]=0;
    if(t<8)z->cutoff[t]=0;
    if(!t){z->count=0;z->bad=0;}
    __syncthreads();
    for(int k=t;k<m*64;k+=256){
        if(!(fabsf(ds[k].x)<1.0e22f))atomicExch(&z->bad,1u);
        const signed char* x=(const signed char*)(q+k*8);
        int pos=0,neg=0;
#pragma unroll
        for(int j=0;j<32;j++){pos+=max(0,int(x[j]));neg+=min(0,int(x[j]));}
        z->bias[k>>6][k&63]=make_int2(pos*15,neg*15);
    }
}
__device__ __forceinline__ unsigned ordered(float x) {
    unsigned u=__float_as_uint(x);
    return u^((int(u)<0)?0xffffffffu:0x80000000u);
}
__device__ __forceinline__ float unpack(unsigned u){
    return __uint_as_float(u^((int(u)<0)?0x80000000u:0xffffffffu));
}
__device__ __forceinline__ float upper(float a,float b,int h,int2 bias,float sum) {
    // Multiplication must be rounded before the same fused multiply-add as the reference.
    float d=__fmul_rn(a,b);
    int dot=h+(d<0.f?bias.y:bias.x);
    return __fmaf_rn(d,float(dot),sum);
}
extern "C" __global__ void __launch_bounds__(128,1) ada89_vocab_upper(const Sketch* __restrict__ w,const int* __restrict__ q,const float2* __restrict__ ds,Bounds* z,float* out,int m) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,g=lane>>2,t=lane&3;
    const int v=(g<m?g:0)*B*8+t;
    const int x=(2*t<m?2*t:0),y=(2*t+1<m?2*t+1:0);
    float4 acc{};
    constexpr auto ev=l2::Evict::first;
    const auto policy=l2::policy<ev>();
#pragma unroll 4
    for(int j=0;j<B/4;j++){
        // Preserve (chunk, warp, block), including the four-way warp fold.
        int b=16*(j>>2)+4*warp+(j&3);
        int u=blockIdx.x*B+b;
        uint2 s=l2::ld_stream_u2_256b<ev>(w->hi[u]+lane,policy);
        float a=quant_f16_to_f32(__ldg(w->wt[u]+g));
        float c=quant_f16_to_f32(__ldg(w->wt[u]+g+8));
        uint32_t b0=__ldg(q+v+b*8),b1=__ldg(q+v+b*8+4);
        float w0=__ldg(&ds[x*B+b].x),w1=__ldg(&ds[y*B+b].x);
        int2 u0=__ldg(z->bias[x]+b),u1=__ldg(z->bias[y]+b);
        constexpr unsigned h=0xf0f0f0f0u;
        uint4 op=make_uint4((s.x<<4)&h,s.x&h,(s.y<<4)&h,s.y&h);
        int4 d=::ada89::tile_dot(op,b0,b1);
        acc.x=upper(a,w0,d.x,u0,acc.x);
        acc.y=upper(a,w1,d.y,u1,acc.y);
        acc.z=upper(c,w0,d.z,u0,acc.z);
        acc.w=upper(c,w1,d.w,u1,acc.w);
    }
    __shared__ float2 buf[4][64];
    buf[warp][lane]=make_float2(acc.x,acc.y);
    buf[warp][lane+32]=make_float2(acc.z,acc.w);
    __syncthreads();
    const int col=tid>>4,row=tid&15,ix=16*blockIdx.x+row;
    const int p=row*8+col;
    float sum=0;
#pragma unroll
    for(int j=0;j<4;j++)sum+=reinterpret_cast<const float*>(buf[j])[p];
    const float ub=round_bf16(sum);
    if(col<m)out[col*V+ix]=ub;
    // A lower bound is obtained later by fully recomputing promising
    // rows. This maximum merely selects which rows to recompute first.
    unsigned val=ordered(ub);
#pragma unroll
    for(int j=8;j;j>>=1)val=max(val,__shfl_xor_sync(0xffffffffu,val,j,16));
    unsigned mask=__ballot_sync(0xffffffffu,ordered(ub)==val);
    if(col<m && row+1==__ffs((mask>>(tid&16))&0xffffu))
        atomicMax(z->seeds[col]+(blockIdx.x&31),(U64(val)<<32)|unsigned(ix));
}
extern "C" __global__ void ada89_vocab_compact(const Sketch* w,Bounds* z,float* out,int m){
    int t=threadIdx.x,r=blockIdx.x*256+t;
    bool keep=w->corrupt||z->bad;
#pragma unroll
    for(int j=0;j<8;j++)if(j<m)keep|=!z->cutoff[j] || !(out[j*V+r]<unpack(z->cutoff[j]));
    unsigned bits=__ballot_sync(0xffffffffu,keep);
    if(bits){
        unsigned first=0;
        if((t&31)==0)first=atomicAdd(&z->count,__popc(bits));
        first=__shfl_sync(0xffffffffu,first,0);
        if(keep)z->idx[first+__popc(bits&((1u<<(t&31))-1))]=r;
    }
    if(!keep)for(int j=0;j<m;j++)out[j*V+r]=__int_as_float(0xff800000);
}

// Score either all seed candidates or the compacted list of survivors.
// This has the same data layout, operation order and final BF16 rounding
// as Seppia's split Q8_0 GEMV with one K slice. Only row addresses differ.
template<bool Seed>
__device__ __forceinline__ void exact(const uint4* weights,const uint32_t* scales,
        const int* q,const float2* ds,Storage* p,float* out,int m){
    const Bounds* z=&p->work;
    const int begin=blockIdx.x*16,total=Seed?m*32:int(z->count);
    if constexpr(!Seed)if(!begin && !threadIdx.x){
        // Exactly one CTA per graph replay. A single stream owns this cache.
        p->calls+=1;
        p->kept+=total;
    }
    if(begin>=total)return;
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,rg=lane>>2,t=lane&3;
    auto row=[&](int k){
        if constexpr(Seed)return int(unsigned(z->seeds[k>>5][k&31]));
        else return k<total?z->idx[k]:0;
    };
    int phys[4];
#pragma unroll
    for(int j=0;j<4;j++)phys[j]=row(begin+4*warp+j);
    union alignas(16) Scratch {
        struct alignas(16) {
            uint32_t w[16][132];
            float d[16][17];
        } tile;
        float fold[4][8][17];
    };
    __shared__ Scratch sm;
    float4 acc{};
    constexpr auto ev=l2::Evict::first;
    const auto pol=l2::policy<ev>();
#pragma unroll 1
    for(int c=0;c<4;c++){
        uint4 a[4];
        uint32_t s[4];
#pragma unroll
        for(int j=0;j<4;j++){
            const int offset=phys[j]*4+c;
            a[j]=l2::ld_stream<ev>(weights+offset*32+lane,pol);
            s[j]=lane<8?__ldg(scales+offset*8+lane):0;
        }
#pragma unroll
        for(int j=0;j<4;j++){
            const int r=warp*4+j;
            *reinterpret_cast<uint4*>(sm.tile.w[r]+lane*4)=a[j];
            if(lane<8) {
                sm.tile.d[r][lane*2]=quant_f16_to_f32(uint16_t(s[j]));
                sm.tile.d[r][lane*2+1]=quant_f16_to_f32(uint16_t(s[j]>>16));
            }
        }
        __syncthreads();
#pragma unroll
        for(int step=0;step<4;step++){
            const int sb=warp*4+step,b=c*16+sb,i=sb*8+t;
            uint4 w=make_uint4(sm.tile.w[rg][i],sm.tile.w[rg+8][i],
                               sm.tile.w[rg][i+4],sm.tile.w[rg+8][i+4]);
            const int k=((rg<m?rg:0)*B+b)*8+t;
            int4 d=::ada89::tile_dot(w,__ldg(q+k),__ldg(q+k+4));
            const float x=sm.tile.d[rg][sb],y=sm.tile.d[rg+8][sb];
            const int mi=2*t<m?2*t:0;
            const float dx=__ldg(&ds[mi*B+b].x),dy=__ldg(&ds[(mi+1)*B+b].x);
            acc.x=__fmaf_rn(__fmul_rn(x,dx),float(d.x),acc.x);
            acc.y=__fmaf_rn(__fmul_rn(x,dy),float(d.y),acc.y);
            acc.z=__fmaf_rn(__fmul_rn(y,dx),float(d.z),acc.z);
            acc.w=__fmaf_rn(__fmul_rn(y,dy),float(d.w),acc.w);
        }
        __syncthreads();
    }
    sm.fold[warp][t*2][rg]=acc.x;
    sm.fold[warp][t*2+1][rg]=acc.y;
    sm.fold[warp][t*2][rg+8]=acc.z;
    sm.fold[warp][t*2+1][rg+8]=acc.w;
    __syncthreads();
    int mi=tid>>4,r=tid&15;
    if(mi<m && begin+r<total){
        float v=round_bf16(sm.fold[0][mi][r]+sm.fold[1][mi][r]+sm.fold[2][mi][r]+sm.fold[3][mi][r]);
        if constexpr(Seed){
            if(isfinite(v))atomicMax(&p->work.cutoff[mi],ordered(v));
        } else out[mi*V+row(begin+r)]=v;
    }
}
#define EXACT(Kernel,Seed) \
extern "C" __global__ void __launch_bounds__(128,6) Kernel(const uint4* w,const uint32_t* scales, \
        const int* q,const float2* ds,Storage* p,float* out,int m){ \
    exact<Seed>(w,scales,q,ds,p,out,m); \
}
EXACT(ada89_vocab_seed,true)
EXACT(ada89_vocab_finish,false)
#undef EXACT
} // namespace sm89_screen
