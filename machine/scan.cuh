// Sparse-index prefill on SM89. Keep one 16 x 128 group of keys in
// each warp's registers for all four query heads. Double-buffer the
// queries. Only committed causal keys receive FP32 scores. The assembler
// writes BF16 HMMA instructions into the assigned F16 register slots.
#pragma once
namespace ada89 {
using u16=uint16_t;
using u8=uint8_t;
using u32=uint32_t;
template<int Q,int NW>
__device__ __forceinline__ void stage_heads(u16* dest,const u16* q,int h,int m,int row){
#pragma unroll
    for(int j=0;j<Q*16/(NW*32);j++){
        const int i=threadIdx.x+j*NW*32,r=i/16,c=i&15;
        const int t=row+r;
        cp_async16(dest+swizzle_chunk<16>(r,c),q+(t<m?t:0)*512+h*128+c*8,t<m?16:0);
    }
    cp_async_commit();
}
}
extern "C" __global__ void __launch_bounds__(128,2) ada89_qsa_scan(const u16* __restrict__ q,
                const u8* __restrict__ k,int m,int start,int cap,float* __restrict__ scores){
    constexpr int Q=32,NW=4,R=64;
    ada89::count_call<10>();
    __shared__ __align__(128) u16 qmem[2][Q*128];
    __shared__ __align__(128) u16 kmem[R*64];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane/4,t=lane%4;
    int row=blockIdx.y*Q,col=blockIdx.x*R;
    if(col>=min(cap,(start+min(m,row+Q))/4))return;
#pragma unroll
    for(int i=0;i<4;i++){
        int j=tid+i*(NW*32),r=j>>3,c=j&7;
        const int ix=col+r;
        cp_async16(kmem+swizzle_chunk<8>(r,c),k+(ix<cap?ix:0)*128+c*16,ix<cap?16:0);
    }
    cp_async_commit();
    ada89::stage_heads<Q,NW>(qmem[0],q,0,m,row);
    cp_async_wait<1>();
    __syncthreads();
    u32 b[8][4];
#pragma unroll
    for(int d=0;d<8;d++){
#pragma unroll
        for(int r=0;r<2;r++){
            const int y=warp*16+g+8*r;
            const u16* v=kmem+swizzle_chunk<8>(y,d)+t;
            b[d][r*2]=fp8x::e4m3x2_to_bf16x2(v[0]);
            b[d][r*2+1]=fp8x::e4m3x2_to_bf16x2(v[4]);
        }
    }
    cp_async_wait<0>();
    __syncthreads();
    float total[Q/16][2][4]{};
#pragma unroll 1
    for(int h=0;h<4;h++){
        int current=h&1;
        if(h!=3)ada89::stage_heads<Q,NW>(qmem[current^1],q,h+1,m,row);
        float acc[Q/16][2][4]{};
#pragma unroll
        for(int d=0;d<8;d++){
#pragma unroll
            for(int j=0;j<Q/16;j++){
                u32 a[4];
                ldmatrix_x4(a,qmem[current]+swizzle_chunk<16>(j*16+(lane&15),d*2+(lane>>4)));
                mma_m16n8k16_f16(acc[j][0],a,b[d][0],b[d][1]);
                mma_m16n8k16_f16(acc[j][1],a,b[d][2],b[d][3]);
            }
        }
#pragma unroll
        for(int j=0;j<Q/16;j++){
#pragma unroll
            for(int l=0;l<2;l++){
#pragma unroll
                for(int e=0;e<4;e++)total[j][l][e]+=fmaxf(0.f,acc[j][l][e]);
            }
        }
        if(h!=3){cp_async_wait<0>();__syncthreads();}
    }
#pragma unroll
    for(int j=0;j<Q/8;j++){
        const int mi=row+j*8+g;
        const int n=mi<m?min(cap,(start+mi+1)/4):0;
#pragma unroll
        for(int l=0;l<2;l++){
            int ix=col+warp*16+l*8+t*2;
            int u=(j&1)*2;
            const float* pair=total[j>>1][l]+u;
            if(ix<n)scores[mi*cap+ix]=fmaxf(pair[0]*ada89::score_scale,0.f)+0.f;
            if(ix+1<n)scores[mi*cap+ix+1]=fmaxf(pair[1]*ada89::score_scale,0.f)+0.f;
        }
    }
}

