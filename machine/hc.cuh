// Q8_0 low-rank gates for 4 x 2048 hidden streams. Follow the Seppia split-K
// order exactly. The target may supply 4 extra injection rows at the end.
// Depends on dense.cuh (IMMA register contract), compiled via assemble.py.
#pragma once
namespace ada89 {
__device__ __forceinline__ void emit_quant(u16 bits,int* q,float2* ds,int b,int lane){
    const float x=bf16_bits_to_f32(bits);
    // Absolute finite values have the same ordering as unsigned integers.
    const float top=__uint_as_float(__reduce_max_sync(0xffffffffu,__float_as_uint(fabsf(x))));
    const float inv=top>0.f?127.0f/top:0.f;
    const int s=max(-127,min(127,__float2int_rn(x*inv)));
    const int sum=__reduce_add_sync(0xffffffffu,s);
    const u32 v=s&255;
    const u32 pair=v|(__shfl_xor_sync(0xffffffffu,v,1)<<8);
    const u32 quad=pair|(__shfl_xor_sync(0xffffffffu,pair,2)<<16);
    if(!(lane&3))q[b*8+(lane>>2)]=int(quad);
    if(!lane){
        const float d=top*(1.f/127.f);
        ds[b]=make_float2(d,d*float(sum));
    }
}
template<int N,int Steps,int Stride>
__device__ __forceinline__ float4 hc_dot(const Tile* __restrict__ w,const int* __restrict__ q,
                                  const float2* __restrict__ ds,int m,int start){
    int lane=threadIdx.x%32,g=lane>>2,t=lane&3;
    int v=(g<m?g:0)*N*8+t;
    int x=(2*t<m?2*t:0)*N,y=(2*t+1<m?2*t+1:0)*N;
    constexpr auto ev=l2::Evict::first;
    const auto pol=l2::policy<ev>();
    float4 a{};
#pragma unroll
    for(int i=0;i<Steps;i++){
        const int b=start+Stride*i;
        const auto& tile=w[b];
        const uint4 wt=l2::ld_stream<ev>(tile.q+lane,pol);
        const float lo=__half2float(__ldg(tile.d+g));
        const float hi=__half2float(__ldg(tile.d+g+8));
        const u32 q0=__ldg(q+8*b+v);
        const u32 q1=__ldg(q+8*b+v+4);
        const float dx=__ldg(&ds[b+x].x);
        const float dy=__ldg(&ds[b+y].x);
        const int4 c=tile_dot(wt,q0,q1);
        a.x=__fmaf_rn(lo*dx,float(c.x),a.x);
        a.y=__fmaf_rn(lo*dy,float(c.y),a.y);
        a.z=__fmaf_rn(hi*dx,float(c.z),a.z);
        a.w=__fmaf_rn(hi*dy,float(c.w),a.w);
    }
    return a;
}
__device__ __forceinline__ void hc_reduce(const Tile* __restrict__ w,const int* __restrict__ q,
        const float2* __restrict__ ds,float* __restrict__ partial,u32* __restrict__ sync,
        u16* __restrict__ out,float* __restrict__ tail,int* __restrict__ qo,float2* __restrict__ dso,
        int m) {
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
    const int r=blockIdx.x,k=blockIdx.y;
    count_call<4>();
    const bool lastrow=(r==8);
    const auto* tile=w+256*(2*r+(lastrow?0:warp/4));
    const float4 a=lastrow?hc_dot<256,4,8>(tile,q,ds,m,k*32+warp):
                           hc_dot<256,8,4>(tile,q,ds,m,k*32+warp%4);
    __shared__ float2 sm[8][64];
    __shared__ int ready;
    sm[warp][lane]=make_float2(a.x,a.y);
    sm[warp][lane+32]=make_float2(a.z,a.w);
    __syncthreads();
    const int off=(lane%16)*8+warp;
    const int step=m*32;
    const int base=r*8*step+tid;
    if(warp<m && (!lastrow||lane<4)){
        int t=lastrow?0:lane/16*4;
        float s=0;
#pragma unroll
        for(int i=0;i<4;i++){
            float v=reinterpret_cast<float*>(sm[t+i])[off];
            if(lastrow)v+=reinterpret_cast<float*>(sm[4+i])[off];
            s+=v;
        }
        __stcg(partial+base+k*step,s);
    }
    __syncthreads();
    if(tid==0){
        u32 ticket=0;
        asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                  :"=r"(ticket):"l"(sync+r):"memory");
        ready=ticket==7;
        if(ticket==7)sync[r]=0;
    }
    __syncthreads();
    if(!ready||warp>=m||(lastrow&&lane>=4))return;
    float s[4];
#pragma unroll
    for(int i=0;i<4;i++)s[i]=__ldcg(partial+base+i*step)+__ldcg(partial+base+(i+4)*step);
    const float f=round_bf16((s[0]+s[1])+(s[2]+s[3]))*.25f;
    if(lastrow){
        if(tail)tail[warp*4+lane]=2.f/(1.f+expf(-f));
    }else{
        const u16 v=f32_to_bf16_bits(f/(1.f+expf(-f)));
        if(out)out[warp*256+r*32+lane]=v;
        emit_quant(v,qo,dso,warp*8+r,lane);
    }
}
}
extern "C" __global__ void __launch_bounds__(256) ada89_hc_reduce(
        const ada89::Tile* w,const int* q,const float2* ds,float* partial,u32* sync,
        u16* out,float* tail,int* qo,float2* dso,int m){
    ada89::hc_reduce(w,q,ds,partial,sync,out,tail,qo,dso,m);
}
