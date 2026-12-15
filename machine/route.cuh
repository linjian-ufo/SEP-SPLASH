// BF16 256-way top-8 routing for the captured 4/6/8 tree shapes.
// Derived from vendor/seppia/src/kernels/dense/router.cu. Keep its
// precise FMA and reduction tree, smaller-index ties and activation.
#pragma once
#include "kernels/dense/reduce.cuh"
namespace ada89::routing {
using namespace seppia::kernels::dense::detail;
__device__ __forceinline__ unsigned ordered(float v){
    const unsigned bits=__float_as_uint(v);
    return (bits&0x80000000u)?~bits:(bits^0x80000000u);
}
// Both operations reserve the same uniform and ordinary registers.
// assemble.py must emit REDUX.MAX into each slot before use.
__device__ __forceinline__ unsigned maximum(unsigned x){
    unsigned y;
    asm volatile("redux.sync.min.u32 %0,%1,0xffffffff;" : "=r"(y) : "r"(x));
    return y;
}
// Reduce the ordered scores first, then only the eligible index bits.
__device__ __forceinline__ void warp_select89(const float* __restrict__ score,
                                    int* __restrict__ indices,float* __restrict__ weights) {
    const int lane=threadIdx.x&31;
    unsigned codes[8],suffix[8];
#pragma unroll
    for(int i=0;i<8;i++){
        const int e=i*32+lane;
        const float v=__ldcg(score+e);
        const unsigned u=isnan(v)?0u:ordered(v);
        codes[i]=u;
        suffix[i]=255-e;
    }
    unsigned chosen=0;
    float value=0.f;
#pragma unroll
    for(int k=0;k<8;k++){
        unsigned a=0,b=0;
#pragma unroll
        for(int i=0;i<8;++i)a=max(a,codes[i]);
        a=maximum(a);
#pragma unroll
        for(int i=0;i<8;++i)b=max(b,codes[i]==a?suffix[i]:0u);
        b=maximum(b);
        const unsigned e=255-(b&255);
        if(k==lane){
            const unsigned x=a;
            // Raw NaN payloads are not represented in the ordering key.
            value=x?__uint_as_float(x&0x80000000u?x^0x80000000u:~x):__ldcg(score+e);
            chosen=e;
        }
#pragma unroll
        for(int i=0;i<8;i++){
            const bool take=e==i*32+lane;
            if(take)codes[i]=suffix[i]=0;
        }
    }
    const float pivot=__shfl_sync(0xffffffffu,value,0);
    if(lane<8){
        const float p=expf(value-pivot);
        float total=p;
#pragma unroll
        for(int off=4;off>0;off>>=1)total+=__shfl_xor_sync(255u,total,off);
        indices[lane]=chosen;
        weights[lane]=p*(total>0.f?1.f/total:0.f);
    }
}

template<int M,int Rows>
__device__ __forceinline__ void projection(const uint4* x,const uint4* w,float* reduction) {
    const int tid=threadIdx.x;
    constexpr auto ev=l2::Evict::first;
    const auto policy=l2::policy<ev>();
    uint4 raw[Rows];
#pragma unroll
    for(int r=0;r<Rows;r++)raw[r]=l2::ld_stream_256b<ev>(w+r*256+tid,policy);
    float acc[M*Rows];
#pragma unroll
    for(int r=0;r<Rows;r++){
        float wf[8];
        unpack_bf16x8(raw[r],wf);
#pragma unroll
        for(int m=0;m<M;m++){
            float xf[8];
            unpack_bf16x8(__ldg(x+m*256+tid),xf);
            float a=0;
#pragma unroll
            for(int j=0;j<8;j++)a=fmaf(wf[j],xf[j],a);
            acc[r*M+m]=a;
        }
    }
    reduce_to_smem<M*Rows>(acc,reduction,tid>>5,tid&31);
}

template<int M>
__device__ __forceinline__ void compute(const uint4* x,const uint4* w,const uint4* extra,u16* output,
                        float* logits,unsigned* counter,int* idx,float* weights) {
    static_assert(M==4 || M==6 || M==8);
    count_call<14>();
    __shared__ float reduction[8*32];
    __shared__ int last;
    const int rank=blockIdx.x,tid=threadIdx.x,warp=tid>>5,first=4*rank;
    if(rank==64){
        projection<M,1>(x,extra,reduction);
        if(tid<M){
            float sum=0.f;
#pragma unroll
            for(int i=0;i<8;++i)sum+=reduction[i*32+tid];
            output[tid]=f32_to_bf16_bits(sum);
        }
        return;
    }
    projection<M,4>(x,w+first*256,reduction);
    if(!warp){
        if(tid<4*M){
            float sum=0.f;
#pragma unroll
            for(int i=0;i<8;++i)sum+=reduction[i*32+tid];
            __stcg(logits+(tid%M)*256+first+tid/M,sum);
        }
        __syncwarp();
        if(!tid){
            unsigned ticket;
            asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;"
                         : "=r"(ticket) : "l"(counter) : "memory");
            last=(ticket&63u)==63u;
        }
    }
    __syncthreads();
    if(last&&warp<M)warp_select89(logits+warp*256,idx+warp*8,weights+warp*8);
}
}
#define ADA_ROUTE(M) \
extern "C" __global__ void __launch_bounds__(256,2) \
ada89_route_##M(const uint4* x,const uint4* w,const uint4* extra,u16* output, \
                 float* logits,unsigned* cnt,int* indices,float* weights){ \
    ada89::routing::compute<M>(x,w,extra,output,logits,cnt,indices,weights); \
}
ADA_ROUTE(4)
ADA_ROUTE(6)
ADA_ROUTE(8)
#undef ADA_ROUTE

