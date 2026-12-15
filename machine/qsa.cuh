// Sparse QSA index scoring. Four heads of 128 dimensions and 4:1
// compression. All rows see the committed prefix in tree mode, never
// each other's speculative nodes. The selector uses the same score bits.
// Preserve each of the two original FP32 reduction orders.
#pragma once
#include "kernels/common/fp8x.cuh"
namespace ada89 {
constexpr float score_scale=0.08838834764831845f;
__device__ __forceinline__ int visible(const int64_t* pos,int capacity) {
    return min(capacity, int(*pos/4));
}
}
extern "C" __global__ void __launch_bounds__(128,2) ada89_qsa_small(
        const u16* __restrict__ q,const u8* __restrict__ k,int m,const int64_t* __restrict__ pos,
        int cap,float* __restrict__ scores,u32* __restrict__ done) {
    // Four lanes per key use more registers to avoid another shuffle.
    // First sum separations 16, 8 and 4 locally, then 2 and 1 within
    // the group. The reference FP32 accumulation order is unchanged.
    constexpr int G=4,R=1,T=128;
    const int t=threadIdx.x;
    if(done && !(blockIdx.x|blockIdx.y) && t<32)done[t]=0;
    ada89::count_call<5>();
    constexpr int thread_keys=T/G,F=32/G;
    static_assert(G==8 || G==16 || G==4 || G==32);
    const int row=blockIdx.x*R,first=blockIdx.y*thread_keys,end=ada89::visible(pos,cap);
    if(first>=end||row>=m)return;
    const int g=t&(G-1);
    float4 qs[R][4][F];
#pragma unroll
    for(int r=0;r<R;r++){
        int z=row+r<m?row+r:0;
#pragma unroll
        for(int h=0;h<4;h++){
#pragma unroll
            for(int i=0;i<F;i++){
                const auto v=__ldg(reinterpret_cast<const uint2*>(q)+(z*4+h)*32+i*G+g);
                qs[r][h][i]=make_float4(bf16_bits_to_f32(u16(v.x)),bf16_bits_to_f32(v.x>>16),
                                         bf16_bits_to_f32(u16(v.y)),bf16_bits_to_f32(v.y>>16));
            }
        }
    }
    for(int j=first;j<end;j+=gridDim.y*thread_keys){
        const int b=j+t/G;
        float data[F][4];
#pragma unroll
        for(int i=0;i<F;i++){
            const auto v=__ldg(reinterpret_cast<const u32*>(k)+(b<end?b:0)*32+i*G+g);
            fp8x::unpack_e4m3x4(v,data[i]);
        }
#pragma unroll
        for(int r=0;r<R;r++){
            float sum=0;
#pragma unroll
            for(int h=0;h<4;h++){
                float d[F];
#pragma unroll
                for(int i=0;i<F;i++){
                    const auto v=qs[r][h][i];
                    d[i]=fmaf(v.x,data[i][0],fmaf(v.y,data[i][1],fmaf(v.z,data[i][2],v.w*data[i][3])));
                }
#pragma unroll
                for(int off=F/2;off>0;off/=2){
#pragma unroll
                    for(int i=0;i<off;++i)d[i]+=d[i+off];
                }
                float dot=d[0];
#pragma unroll
                for(int off=G/2;off>0;off/=2)dot+=__shfl_xor_sync(0xffffffffu,dot,off);
                sum+=fmaxf(dot,0.f);
            }
            if(!g&&b<end&&row+r<m)scores[(row+r)*cap+b]=fmaxf(sum*ada89::score_scale,0.f)+0.f;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128,3) ada89_qsa_tensor(
        const u16* __restrict__ q,const u8* __restrict__ k,int m,const int64_t* __restrict__ pos,
        int cap,float* __restrict__ scores,u32* __restrict__ done) {
    // 7..8 rows. Map two heads to the two halves of a tensor tile.
    // Reuse the 4 query heads in registers for all blocks in the stride.
    const int tid=threadIdx.x,warp=tid>>5,lane=tid&31,row=lane>>2,t=lane&3;
    if(done&&!blockIdx.x&&tid<32)done[tid]=0;
    ada89::count_call<5>();
    const int end=ada89::visible(pos,cap),first=blockIdx.x*32+warp*8;
    if(first>=end)return;
    const u16* qr=q+(row<m?row:0)*4*128+2*t;
    u32 qs[2][8][4];
#pragma unroll
    for(int h=0;h<2;h++){
#pragma unroll
        for(int j=0;j<8;j++){
            const auto* p=qr+2*h*128+j*16;
            qs[h][j][0]=__ldg(reinterpret_cast<const u32*>(p));
            qs[h][j][1]=__ldg(reinterpret_cast<const u32*>(p+128));
            qs[h][j][2]=__ldg(reinterpret_cast<const u32*>(p+8));
            qs[h][j][3]=__ldg(reinterpret_cast<const u32*>(p+136));
        }
    }
    for(int b=first;b<end;b+=gridDim.x*32){
        float a[2][4]{};
        const int z=b+row;
        const u16* base=reinterpret_cast<const u16*>(k)+(z<end?z:0)*64+t;
#pragma unroll
        for(int j=0;j<8;j++){
            const auto lo=fp8x::e4m3x2_to_bf16x2(__ldg(base+j*8));
            const auto hi=fp8x::e4m3x2_to_bf16x2(__ldg(base+j*8+4));
#pragma unroll
            // Reserve the F32 accumulator and two tuple operands. The
            // assembler emits BF16 HMMA here before the image is usable.
            for(int h=0;h<2;h++)mma_m16n8k16_f16(a[h],qs[h][j],lo,hi);
        }
#pragma unroll
        for(int l=0;l<2;l++){
            const float sum=fmaxf(a[0][l],0.f)+fmaxf(a[0][l+2],0.f)+fmaxf(a[1][l],0.f)+fmaxf(a[1][l+2],0.f);
            if(row<m&&b+t*2+l<end)scores[row*cap+b+t*2+l]=fmaxf(sum*ada89::score_scale,0.f)+0.f;
        }
    }
}
